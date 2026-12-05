"""Read-only demonstrator: strict schema validation and frozen-model inference."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.netsec.data import sha256_file

ROOT=Path(__file__).resolve().parents[2]
MAX_BYTES=20*1024*1024
MAX_ROWS=10000
MODEL_LABELS={'rf':'Random Forest','xgb':'XGBoost'}


class DemoError(ValueError):
    pass


class SchemaError(DemoError):
    pass


class ArtifactError(DemoError):
    pass


def checked_path(relative,digest,root=ROOT):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ArtifactError('Gerekli uygulama dosyası bulunamadı. Kurulum yönergesini kontrol edin.')
    if sha256_file(path)!=digest:
        raise ArtifactError('Kayıtlı dosyanın doğrulaması başarısız. Özgün dosyaları geri yükleyin.')
    return path


def manifest():
    path=ROOT/'app/artifacts.json'
    if not path.exists():raise ArtifactError('Uygulama varlıkları hazır değil. Önce kurulum adımlarını tamamlayın.')
    m=json.loads(path.read_text());features=m['schema']['features']
    if len(features)!=115 or len(set(features))!=115 or set(features)&set(m['schema']['excluded_metadata']):
        raise ArtifactError('Kayıtlı özellik şeması geçersiz.')
    return m


def verified_json(relative,m=None):
    m=manifest() if m is None else m
    return json.loads(checked_path(relative,m['inputs'][relative]).read_text())


def verified_table(relative,m=None):
    m=manifest() if m is None else m
    return pd.read_csv(checked_path(relative,m['inputs'][relative]))


def verify_inputs(m=None):
    m=manifest() if m is None else m
    for rel,digest in m['inputs'].items():checked_path(rel,digest)
    return len(m['inputs'])


def model_metadata(key,m=None):
    m=manifest() if m is None else m
    if key not in m['models']:raise ArtifactError('Bu model uygulamada kayıtlı değil.')
    info=m['models'][key];r=verified_json(info['metadata'],m)
    if (r['run_id']!=info['run_id'] or r['status']!='completed' or r['model']!=key
        or r['features']!=m['schema']['features'] or r['schema_sha256']!=m['schema']['sha256']
        or r['protocol']!='E2' or r['fold']!=1 or r['seed']!=42 or r['test_devices']!=[1]
        or r['training_devices']!=list(range(2,10)) or r['model_sha256']!=info['sha256']):
        raise ArtifactError('Model kaydı, şema veya eğitim kaynağı ile eşleşmiyor.')
    return r


@dataclass
class ParsedCSV:
    frame: pd.DataFrame
    reordered: bool
    input_sha256: str


def validate_frame(frame,features):
    if len(frame.columns)!=len(set(frame.columns)):raise SchemaError('CSV başlığında tekrarlanan sütun var.')
    missing=[f for f in features if f not in frame.columns]
    extra=[str(f) for f in frame.columns if f not in features]
    if missing or extra:
        notes=[]
        if missing:notes.append('Eksik sütunlar: '+', '.join(missing[:5])+(' …' if len(missing)>5 else ''))
        if extra:notes.append('Beklenmeyen sütunlar: '+', '.join(extra[:5])+(' …' if len(extra)>5 else ''))
        raise SchemaError('115 özgün özellik sütunu gerekli. '+ ' | '.join(notes))
    if not 1<=len(frame)<=MAX_ROWS:raise SchemaError(f'Dosya 1–{MAX_ROWS:,} veri satırı içermeli.')
    ordered=frame.loc[:,features].copy()
    try:
        for col in features:
            if pd.api.types.is_bool_dtype(ordered[col]):raise ValueError('boolean')
            ordered[col]=pd.to_numeric(ordered[col],errors='raise')
        values=ordered.to_numpy(dtype=np.float64)
    except (ValueError,TypeError,OverflowError) as exc:
        raise SchemaError('Özellikler sayısal olmalı. Metin, formül veya doğru/yanlış değeri kabul edilmez.') from exc
    if not np.isfinite(values).all():raise SchemaError('Boş, NaN veya sonsuz değer var. Bu kayıtlar otomatik doldurulmaz.')
    with np.errstate(over='ignore',invalid='ignore'):
        if not np.isfinite(values.astype(np.float32)).all():
            raise SchemaError('Bazı sayılar modelin desteklediği sayı aralığını aşıyor.')
    return pd.DataFrame(values,columns=features)


def parse_csv(data,features):
    if not isinstance(data,bytes) or not data:raise SchemaError('CSV dosyası boş.')
    if len(data)>MAX_BYTES:raise SchemaError('Dosya sınırı 20 MB.')
    try:text=data.decode('utf-8-sig')
    except UnicodeDecodeError as exc:raise SchemaError('CSV, UTF-8 kodlamasında olmalı.') from exc
    try:
        reader=csv.reader(io.StringIO(text),strict=True);header=next(reader,None)
        if not header:raise SchemaError('CSV başlığı bulunamadı.')
        if len(header)!=len(set(header)):raise SchemaError('CSV başlığında tekrarlanan sütun var.')
        # Reject unknown/provenance fields before reading the observation body.
        if set(header)!=set(features):validate_frame(pd.DataFrame(columns=header),features)
        rows=[]
        for line,row in enumerate(reader,start=2):
            if len(row)!=len(header):raise SchemaError(f'{line}. satırdaki değer sayısı başlıkla eşleşmiyor.')
            rows.append(row)
            if len(rows)>MAX_ROWS:raise SchemaError(f'En fazla {MAX_ROWS:,} satır yüklenebilir.')
    except csv.Error as exc:raise SchemaError('CSV yapısı okunamadı; virgülle ayrılmış geçerli bir CSV kullanın.') from exc
    frame=validate_frame(pd.DataFrame(rows,columns=header),features)
    return ParsedCSV(frame,header!=features,hashlib.sha256(data).hexdigest())


def predict_frame(frame,key,m=None,input_sha256=None):
    m=manifest() if m is None else m;r=model_metadata(key,m);info=m['models'][key]
    frame=validate_frame(frame,m['schema']['features'])
    for package,version in m['inference_packages'].items():
        try:
            installed_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            if package != 'xgboost':
                raise
            installed_version = importlib.metadata.version('xgboost-cpu')
        if installed_version != version:
            raise ArtifactError('Model paket sürümleri uyuşmuyor. Uygulamanın ayrı kurulumunu kullanın.')
    path=checked_path(info['artifact'],info['sha256']);model=joblib.load(path)
    if model.n_features_in_!=115 or list(model.classes_)!=[0,1]:raise ArtifactError('Kayıtlı modelin giriş/çıktı şeması geçersiz.')
    values=frame.to_numpy(dtype=np.float64);p=np.empty(len(values),dtype=float)
    for start in range(0,len(values),1000):p[start:start+1000]=model.predict_proba(values[start:start+1000])[:,1]
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ArtifactError('Model geçerli bir olasılık çıktısı üretemedi.')
    out=pd.DataFrame({'row_number':np.arange(1,len(frame)+1),'prediction':(p>=.5).astype('int8'),
                      'predicted_class':np.where(p>=.5,'botnet','benign'),'probability_botnet':p})
    out['run_id']=r['run_id'];out['model_sha256']=info['sha256'];out['schema_sha256']=m['schema']['sha256']
    out['threshold']=.5
    receipt={'run_id':r['run_id'],'model':key,'model_sha256':info['sha256'],'schema_sha256':m['schema']['sha256'],
             'threshold':.5,'threshold_comparison':'>=','input_sha256':input_sha256,'rows':len(out),
             'training_devices':r['training_devices'],'held_out_device':1,'seed':42,
             'interpretation':'Research predictions from an archived fold-1 model; probabilities are not calibrated security confidence.'}
    return out,receipt


def example_bytes(m=None):
    m=manifest() if m is None else m
    rel='app/assets/example.csv'
    return checked_path(rel,m['inputs'][rel]).read_bytes()


def device_table(m=None):
    m=manifest() if m is None else m;a=verified_json('data/manifests/e0-audit.json',m)
    return pd.DataFrame([{'device_id':d['device_id'],'device':m['devices'][str(d['device_id'])],
                         'raw_rows':d['finite_rows'],'eligible_rows':d['eligible_rows'],'benchmark_rows':d['benchmark_rows'],
                         'benign':d['class_counts']['0'],'botnet':d['class_counts']['1']} for d in a['devices']])
