"""DEC-006: bounded, seven-fit exploratory source-only selector pilot."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml

from src.netsec.data import sha256_file, write_json
from src.netsec.evaluation import binary_metrics
from src.netsec.models import make_model, parameter_metadata
from src.netsec.stable_features import estimate, subsets
from scripts.run_reliability import ROOT, benchmark, verify

MAN = ROOT/'data/manifests/selector-pilot'
CFG = ROOT/'configs/selector_pilot.yaml'
TABLE = ROOT/'results/tables/selector-pilot'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def identity():
    return {'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'git_dirty': bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
            'python': sys.version, 'platform': platform.platform(),
            'packages': {p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','scipy','joblib','pyarrow']}}


def peak():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))


def config():
    c=yaml.safe_load(CFG.read_text())
    if (c['training_devices']!=list(range(3,10)) or c['validation_device']!=2 or c['excluded_outer_device']!=1
        or c['seed']!=42 or c['subset_size']!=20 or c['lambdas']!=[0,.5,1] or c['threshold']!=.5
        or c['source_per_device_class']!=1000 or c['mi_neighbors']!=3 or c['wall_seconds']!=1200
        or c['methods']!=['all115','utility_l0','utility_l05','utility_l1','pooled_mi','stability_only','random20']):
        raise ValueError('Outside accepted DEC-006 pilot')
    return c


def freeze():
    path=MAN/'source-snapshot.json'
    if path.exists(): raise FileExistsError('Preserve previous pilot invocation')
    rel=json.loads((ROOT/'data/manifests/reliability/source-snapshot.json').read_text())
    v=json.loads((ROOT/'data/manifests/reliability/validation.json').read_text())
    if v['status']!='passed':raise ValueError('Reliability validation required')
    protected={**rel['protected_sha256'], **v['run_metadata_sha256'], **v['output_sha256']}
    for name in v['run_metadata_sha256']:
        r=json.loads((ROOT/name).read_text())
        if r['task']=='curve':
            protected[r['model_artifact']]=r['model_sha256']
            for role in ['training','validation']:protected[r[role]['path']]=r[role]['sha256']
        else:
            for m in r['models']:protected[m['training']['path']]=m['training']['sha256']
            for key in ['observations','bundle']:protected[r['geometry'][key]]=r['geometry'][key+'_sha256']
    paths=['EXPERIMENT_PROTOCOL_V1.md','PROJECT_CHARTER.md','configs/models.yaml',
           'data/manifests/reliability/validation.json','data/manifests/reliability/completion.json',
           'reports/weekly/assignment-03/Assignment3_Integrated_Draft.docx',
           'reports/weekly/assignment-03/source/Assignment2_Reference.docx',
           '07 Management/DEC-006 Selector Feasibility Pilot.md','configs/selector_pilot.yaml',
           'src/netsec/stable_features.py','scripts/run_selector_pilot.py','scripts/summarize_selector_pilot.py',
           'tests/test_stable_features.py']
    protected.update({p:sha256_file(ROOT/p) for p in paths})
    verify(protected)
    record={'created_utc':stamp(),'phase':'optional','analysis_status':'exploratory','decision':'DEC-006',
            'config_sha256':sha256_file(CFG),'protected_sha256':protected,**identity()}
    write_json(path,record)
    return record


def split(meta,c):
    train=np.flatnonzero(meta.device_id.isin(c['training_devices']).to_numpy())
    val=np.flatnonzero((meta.device_id==c['validation_device']).to_numpy())
    if set(train)&set(val) or set(meta.iloc[train].device_id)!=set(c['training_devices']):
        raise ValueError('Source/validation split failed')
    if c['excluded_outer_device'] in set(meta.iloc[np.r_[train,val]].device_id):raise ValueError('Outer device leaked')
    for idx in [train,val]:
        if set(meta.iloc[idx].binary_label)!={0,1}:raise ValueError('Both classes required')
    return train,val


def prepare(c):
    path=MAN/'selection.json'
    if path.exists():raise FileExistsError('Preserve old selector estimates')
    began=time.perf_counter();x,meta,features=benchmark();train,val=split(meta,c)
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        positions,scores=estimate(x,meta,c['training_devices'],c['source_per_device_class'],c['seed'],c['mi_neighbors'])
    seconds=time.perf_counter()-t
    chosen=subsets(scores,c['subset_size'],c['seed']);scores.insert(1,'feature',features)
    TABLE.mkdir(parents=True,exist_ok=True);table=TABLE/'feature_scores.csv';scores.to_csv(table,index=False)
    sample=ROOT/'data/processed/selector-pilot/source-sample.parquet';sample.parent.mkdir(parents=True,exist_ok=True)
    meta.iloc[positions][['row_id','device_id','binary_label']].to_parquet(sample,index=False)
    population=ROOT/'data/processed/selector-pilot/split.parquet'
    f=meta.iloc[np.r_[train,val]][['row_id','device_id','binary_label']].copy()
    f['role']=np.r_[np.full(len(train),'training'),np.full(len(val),'validation')];f.to_parquet(population,index=False)
    groups=meta.iloc[positions].groupby(['device_id','binary_label']).size()
    write_json(path,{'status':'completed','phase':'optional','analysis_status':'exploratory','decision':'DEC-006',
                    'config_sha256':sha256_file(CFG),'features':features,'training_rows':len(train),'validation_rows':len(val),
                    'training_devices':c['training_devices'],'validation_device':2,'excluded_outer_device':1,
                    'selector_rows':len(positions),'selector_group_counts':{f'{d}:{y}':int(n) for (d,y),n in groups.items()},
                    'selection_seconds':seconds,'prepare_seconds':time.perf_counter()-began,
                    'source_sample':str(sample.relative_to(ROOT)),'source_sample_sha256':sha256_file(sample),
                    'split':str(population.relative_to(ROOT)),'split_sha256':sha256_file(population),
                    'scores':str(table.relative_to(ROOT)),'scores_sha256':sha256_file(table),
                    'subsets':{name:{'indices':idx.tolist(),'features':[features[i] for i in idx]} for name,idx in chosen.items()},
                    'warnings':[str(w.message) for w in caught], 'peak_process_rss_bytes':peak(),**identity()})
    print(f'Selection complete: {len(positions)} source rows, {seconds:.1f}s',flush=True)


def score(model,x,positions,meta,path,c):
    p=np.empty(len(positions));seconds=0.
    for offset in range(0,len(positions),c['batch_rows']):
        idx=positions[offset:offset+c['batch_rows']];batch=x[idx]
        t=time.perf_counter();p[offset:offset+len(idx)]=model.predict_proba(batch)[:,list(model.classes_).index(1)]
        seconds+=time.perf_counter()-t
    frame=meta.iloc[positions][['row_id','device_id','binary_label']].copy()
    frame['probability_botnet']=p;frame['prediction']=(p>=c['threshold']).astype('int8')
    path.parent.mkdir(parents=True,exist_ok=True);frame.to_parquet(path,index=False)
    return {'path':str(path.relative_to(ROOT)),'sha256':sha256_file(path),'metrics':binary_metrics(frame.binary_label,p),
            'prediction_seconds':seconds,'seconds_per_10000':seconds/len(positions)*10000,
            'timing_definition':'sum predict_proba calls, batch 50000, excludes feature slicing and I/O; single run'}


def worker(method,c):
    if method not in c['methods']:raise ValueError('Unapproved method')
    rid=f'SEL-PILOT-d1-v2-{method}-s42';out=ROOT/f'results/run_metadata/{rid}.json'
    if out.exists():raise FileExistsError('Preserve previous model attempt')
    began=time.perf_counter()
    r={'run_id':rid,'status':'running','phase':'optional','analysis_status':'exploratory','decision':'DEC-006',
       'method':method,'started_utc':stamp(),'seed':42,'threshold':.5,'config_sha256':sha256_file(CFG),
       'selection_sha256':sha256_file(MAN/'selection.json'),'source_snapshot_sha256':sha256_file(MAN/'source-snapshot.json'),
       'physical_ram_bytes':psutil.virtual_memory().total,**identity()}
    write_json(out,r)
    try:
        s=json.loads((MAN/'selection.json').read_text());verify({s['scores']:s['scores_sha256'],s['split']:s['split_sha256']})
        x,meta,features=benchmark();train,val=split(meta,c);idx=s['subsets'][method]['indices']
        expected=115 if method=='all115' else 20
        if len(idx)!=expected or idx!=sorted(set(idx)) or [features[i] for i in idx]!=s['subsets'][method]['features']:
            raise ValueError('Wrong selected features')
        x=x[:,idx].copy();model=make_model('rf',42)
        r.update({'features':s['subsets'][method]['features'],'feature_indices':idx,'predictor_count':len(idx),
                  'training_devices':c['training_devices'],'validation_device':2,'excluded_outer_device':1,
                  'training_rows':len(train),'validation_rows':len(val),'excluded_metadata':list(meta.columns),
                  'split':s['split'],'split_sha256':s['split_sha256'],'model_parameters':parameter_metadata(model)})
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(x[train],meta.iloc[train].binary_label.to_numpy())
        r['fit_seconds']=time.perf_counter()-t;r['warnings']=[str(w.message) for w in caught]
        for role,pos in [('training',train),('validation',val)]:
            r[role]=score(model,x,pos,meta,ROOT/f'results/predictions/{rid}-{role}.parquet',c)
        path=ROOT/f'models/selector-pilot/{rid}.joblib';path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(model,path,compress=3)
        r.update({'model_artifact':str(path.relative_to(ROOT)),'model_sha256':sha256_file(path),
                  'model_bytes':path.stat().st_size,'status':'completed'})
    except BaseException as exc:
        r.update({'status':'failed','error':f'{type(exc).__name__}: {exc}'});raise
    finally:
        r.update({'finished_utc':stamp(),'total_seconds':time.perf_counter()-began,'peak_process_rss_bytes':peak()});write_json(out,r)
    print(f'{rid}: completed in {r["total_seconds"]:.1f}s',flush=True)


def bounded(args,deadline,c):
    process=subprocess.Popen(args,cwd=ROOT,start_new_session=True)
    try:
        while process.poll() is None:
            if time.perf_counter()>=deadline:raise TimeoutError('20-minute complete invocation exhausted')
            try:
                p=psutil.Process(process.pid);rss=p.memory_info().rss
                rss+=sum(q.memory_info().rss for q in p.children(recursive=True) if q.is_running())
            except psutil.NoSuchProcess:rss=0
            if rss>=c['peak_rss_fraction_stop']*psutil.virtual_memory().total:raise MemoryError('80% physical RAM stop')
            time.sleep(.2)
        if process.returncode:raise subprocess.CalledProcessError(process.returncode,args)
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        raise


def driver(c):
    began=time.perf_counter();deadline=began+c['wall_seconds'];runs=[];stage='freeze'
    try:
        frozen=freeze()
        stage='prepare';bounded([sys.executable,'-m','scripts.run_selector_pilot','prepare'],deadline,c)
        for method in c['methods']:
            stage=method;bounded([sys.executable,'-m','scripts.run_selector_pilot','worker','--method',method],deadline,c)
            path=ROOT/f'results/run_metadata/SEL-PILOT-d1-v2-{method}-s42.json';r=json.loads(path.read_text())
            if r['status']!='completed' or r['peak_process_rss_bytes']>=c['peak_rss_fraction_stop']*r['physical_ram_bytes']:
                raise ValueError('Incomplete/resource-invalid fit')
            runs.append({'run_id':r['run_id'],'metadata_sha256':sha256_file(path)})
        stage='protected-verification';verify(frozen['protected_sha256'])
        if time.perf_counter()>deadline:raise TimeoutError('Invocation exceeded total budget')
        write_json(MAN/'completion.json',{'status':'completed','phase':'optional','analysis_status':'exploratory',
                   'decision':'DEC-006','config_sha256':sha256_file(CFG),'selection_sha256':sha256_file(MAN/'selection.json'),
                   'new_classifier_fits':len(runs),'runs':runs,'total_seconds':time.perf_counter()-began,
                   'protected_originals_unchanged':True,'outer_device_evaluated':False,'performance_dependent_stop':False})
        print(f'Seven-fit pilot complete: {time.perf_counter()-began:.1f}s',flush=True)
    except BaseException as exc:
        write_json(MAN/'failure.json',{'status':'failed','stage':stage,'error':str(exc),'completed_runs':runs,
                                     'utc':stamp(),'total_seconds':time.perf_counter()-began})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run','prepare','worker']);p.add_argument('--method')
    a=p.parse_args();c=config()
    if a.stage=='run':driver(c)
    elif a.stage=='prepare':prepare(c)
    else:worker(a.method,c)
