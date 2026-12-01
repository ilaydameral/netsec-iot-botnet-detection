"""DEC-007: six fixed RF fits after a source-only, single-column repair."""
import argparse
import inspect
import json
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.ensemble import RandomForestClassifier

from scripts.run_reliability import ROOT,benchmark,verify
from scripts.run_selector_pilot import identity,peak,stamp,split,score,bounded
from src.netsec.consistency_guard import additions,partition
from src.netsec.data import sha256_file,write_json
from src.netsec.models import make_model,parameter_metadata
from src.netsec.stable_features import top_indices

MAN=ROOT/'data/manifests/selector-guard'
TABLE=ROOT/'results/tables/selector-guard'
CFG=ROOT/'configs/selector_guard.yaml'
PRIOR=ROOT/'data/manifests/selector-pilot'


def config():
    c=yaml.safe_load(CFG.read_text())
    expected={'training_devices':list(range(3,10)),'validation_device':2,'excluded_outer_device':1,
              'base_method':'utility_l1','base_size':20,'subset_size':21,'consistency_dtype':'float32',
              'seed':42,'threshold':.5,'wall_seconds':1200,
              'methods':['guard21','score21','random_add21','utility21','pooled_mi21','random21']}
    if any(c[k]!=v for k,v in expected.items()):raise ValueError('Outside accepted DEC-007 scope')
    return c


def freeze():
    path=MAN/'source-snapshot.json'
    if path.exists():raise FileExistsError('Preserve previous guard attempt')
    old=json.loads((PRIOR/'source-snapshot.json').read_text());v=json.loads((PRIOR/'validation.json').read_text())
    if v['status']!='passed':raise ValueError('Verified previous pilot required')
    protected={**old['protected_sha256'],**v['run_metadata_sha256'],**v['output_sha256']}
    for rel in v['run_metadata_sha256']:
        r=json.loads((ROOT/rel).read_text());protected[r['model_artifact']]=r['model_sha256']
        for role in ['training','validation']:protected[r[role]['path']]=r[role]['sha256']
    s=json.loads((PRIOR/'selection.json').read_text())
    for key in ['source_sample','split','scores']:protected[s[key]]=s[key+'_sha256']
    paths=['data/manifests/selector-pilot/'+p for p in ['source-snapshot.json','selection.json','completion.json','validation.json','software-verification.json']]
    paths+=['configs/selector_guard.yaml','src/netsec/consistency_guard.py','scripts/run_selector_guard.py',
            'scripts/summarize_selector_guard.py','tests/test_consistency_guard.py',
            '07 Management/DEC-007 Source Consistency Guard Pilot.md']
    protected.update({p:sha256_file(ROOT/p) for p in paths});verify(protected)
    frozen={'created_utc':stamp(),'decision':'DEC-007','phase':'optional','analysis_status':'exploratory',
            'config_sha256':sha256_file(CFG),'protected_sha256':protected,**identity()}
    write_json(path,frozen);return frozen


def candidate_sets(source_x,source_y,scores,old,c):
    base=old['subsets'][c['base_method']]['indices']
    guard,scan,before,after=additions(source_x,source_y,base,(scores.utility-scores.stability).to_numpy())
    remaining=np.setdiff1d(np.arange(len(scores)),base)
    random_extra=int(np.random.default_rng(c['seed']).choice(remaining))
    sets={'guard21':guard,'score21':top_indices(scores.utility-scores.stability,21),
          'random_add21':np.sort(np.r_[base,random_extra]),'utility21':top_indices(scores.utility,21),
          'pooled_mi21':top_indices(scores.pooled_mi,21),
          'random21':np.sort(np.random.default_rng(c['seed']).choice(len(scores),size=21,replace=False))}
    return sets,scan,before,after


def prepare(c):
    if (MAN/'selection.json').exists():raise FileExistsError('Preserve old selection')
    began=time.perf_counter();x,meta,features=benchmark();train,val=split(meta,c)
    old=json.loads((PRIOR/'selection.json').read_text());verify({old['scores']:old['scores_sha256'],old['split']:old['split_sha256']})
    scores=pd.read_csv(ROOT/old['scores'])
    if scores.feature.tolist()!=features:raise ValueError('Changed source feature order')
    oldsplit=pd.read_parquet(ROOT/old['split'])
    if oldsplit[oldsplit.role=='training'].row_id.tolist()!=meta.iloc[train].row_id.tolist():raise ValueError('Changed source population')
    if oldsplit[oldsplit.role=='validation'].row_id.tolist()!=meta.iloc[val].row_id.tolist():raise ValueError('Changed validation population')
    fit_code=inspect.getsource(RandomForestClassifier.fit);predict_code=inspect.getsource(RandomForestClassifier._validate_X_predict)
    if 'dtype=np.float32' not in fit_code or 'dtype=np.float32' not in predict_code:raise ValueError('Actual RF precision assumption changed')
    t=time.perf_counter();sets,scan,before,after=candidate_sets(x[train],meta.iloc[train].binary_label.to_numpy(),scores,old,c)
    selection_seconds=time.perf_counter()-t
    TABLE.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(scan);frame.insert(1,'feature',[features[i] for i in frame.feature_index]);frame.to_csv(TABLE/'candidate_additions.csv',index=False)
    audits=[]
    for stage,mapping in [('prior',old['subsets']),('new',{k:{'indices':v.tolist()} for k,v in sets.items()})]:
        for name,b in mapping.items():
            for dtype in ['float64','float32']:
                _,_,a=partition(x[train][:,b['indices']],meta.iloc[train].binary_label.to_numpy(),dtype)
                audits.append({'stage':stage,'method':name,'dtype':dtype,'features':len(b['indices']),**a})
    pd.DataFrame(audits).to_csv(TABLE/'source_collision_audit.csv',index=False)
    for name,idx in sets.items():
        if len(idx)!=21 or idx.tolist()!=sorted(set(idx.tolist())):raise ValueError('Wrong 21-input subset')
    write_json(MAN/'selection.json',{'status':'completed','decision':'DEC-007','phase':'optional','analysis_status':'exploratory',
               'config_sha256':sha256_file(CFG),'previous_selection_sha256':sha256_file(PRIOR/'selection.json'),
               'training_rows':len(train),'validation_rows':len(val),'training_devices':list(range(3,10)),
               'validation_device':2,'excluded_outer_device':1,'features':features,'consistency_dtype':'float32',
               'base_indices':old['subsets'][c['base_method']]['indices'],'base_collisions':before,'guard_collisions':after,
               'selection_seconds':selection_seconds,'prepare_seconds':time.perf_counter()-began,
               'candidate_table':'results/tables/selector-guard/candidate_additions.csv',
               'candidate_table_sha256':sha256_file(TABLE/'candidate_additions.csv'),
               'collision_audit':'results/tables/selector-guard/source_collision_audit.csv',
               'collision_audit_sha256':sha256_file(TABLE/'source_collision_audit.csv'),
               'split':old['split'],'split_sha256':old['split_sha256'],
               'subsets':{k:{'indices':v.tolist(),'features':[features[j] for j in v]} for k,v in sets.items()},
               'estimator_precision_evidence':{'fit_explicit_float32':True,'predict_explicit_float32':True},
               'peak_process_rss_bytes':peak(),**identity()})
    print(f'Guard selection complete: {len(scan)} candidates; {selection_seconds:.2f}s',flush=True)


def worker(method,c):
    if method not in c['methods']:raise ValueError('Unapproved cell')
    rid=f'GUARD-d1-v2-{method}-s42';path=ROOT/f'results/run_metadata/{rid}.json'
    if path.exists():raise FileExistsError('Preserve old attempt')
    began=time.perf_counter();r={'run_id':rid,'status':'running','decision':'DEC-007','phase':'optional','analysis_status':'exploratory',
           'method':method,'seed':42,'threshold':.5,'started_utc':stamp(),'config_sha256':sha256_file(CFG),
           'selection_sha256':sha256_file(MAN/'selection.json'),'source_snapshot_sha256':sha256_file(MAN/'source-snapshot.json'),
           'physical_ram_bytes':psutil.virtual_memory().total,**identity()};write_json(path,r)
    try:
        s=json.loads((MAN/'selection.json').read_text());verify({s['candidate_table']:s['candidate_table_sha256'],s['split']:s['split_sha256']})
        x,meta,features=benchmark();train,val=split(meta,c);idx=s['subsets'][method]['indices']
        if len(idx)!=21 or idx!=sorted(set(idx)) or [features[j] for j in idx]!=s['subsets'][method]['features']:
            raise ValueError('Incorrect inputs')
        x=x[:,idx].copy();model=make_model('rf',42)
        r.update({'features':s['subsets'][method]['features'],'feature_indices':idx,'predictor_count':21,
                  'training_devices':c['training_devices'],'validation_device':2,'excluded_outer_device':1,
                  'training_rows':len(train),'validation_rows':len(val),'split':s['split'],'split_sha256':s['split_sha256'],
                  'excluded_metadata':list(meta.columns),'model_parameters':parameter_metadata(model)})
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(x[train],meta.iloc[train].binary_label.to_numpy())
        r['fit_seconds']=time.perf_counter()-t;r['warnings']=[str(w.message) for w in caught]
        for role,pos in [('training',train),('validation',val)]:
            r[role]=score(model,x,pos,meta,ROOT/f'results/predictions/{rid}-{role}.parquet',c)
        artifact=ROOT/f'models/selector-guard/{rid}.joblib';artifact.parent.mkdir(parents=True,exist_ok=True);joblib.dump(model,artifact,compress=3)
        r.update({'model_artifact':str(artifact.relative_to(ROOT)),'model_sha256':sha256_file(artifact),
                  'model_bytes':artifact.stat().st_size,'status':'completed'})
    except BaseException as exc:r.update({'status':'failed','error':f'{type(exc).__name__}: {exc}'});raise
    finally:
        r.update({'finished_utc':stamp(),'total_seconds':time.perf_counter()-began,'peak_process_rss_bytes':peak()});write_json(path,r)
    print(f'{rid}: completed in {r["total_seconds"]:.2f}s',flush=True)


def driver(c):
    began=time.perf_counter();deadline=began+c['wall_seconds'];runs=[];stage='freeze'
    try:
        frozen=freeze();stage='prepare'
        bounded([sys.executable,'-m','scripts.run_selector_guard','prepare'],deadline,c)
        s=json.loads((MAN/'selection.json').read_text())
        if s['peak_process_rss_bytes']>=c['peak_rss_fraction_stop']*psutil.virtual_memory().total:raise MemoryError('Preparation peak RAM gate')
        for method in c['methods']:
            stage=method;bounded([sys.executable,'-m','scripts.run_selector_guard','worker','--method',method],deadline,c)
            path=ROOT/f'results/run_metadata/GUARD-d1-v2-{method}-s42.json';r=json.loads(path.read_text())
            if r['status']!='completed' or r['peak_process_rss_bytes']>=c['peak_rss_fraction_stop']*r['physical_ram_bytes']:
                raise ValueError('Incomplete/resource-invalid record')
            runs.append({'run_id':r['run_id'],'metadata_sha256':sha256_file(path)})
        stage='protected-verification';verify(frozen['protected_sha256'])
        if time.perf_counter()>deadline:raise TimeoutError('Complete invocation exceeded 1200 seconds')
        write_json(MAN/'completion.json',{'status':'completed','decision':'DEC-007','phase':'optional','analysis_status':'exploratory',
                   'config_sha256':sha256_file(CFG),'selection_sha256':sha256_file(MAN/'selection.json'),
                   'new_classifier_fits':len(runs),'runs':runs,'total_seconds':time.perf_counter()-began,
                   'protected_originals_unchanged':True,'outer_device_evaluated':False,'performance_dependent_stop':False})
        print(f'Six-fit guard pilot complete: {time.perf_counter()-began:.2f}s',flush=True)
    except BaseException as exc:
        write_json(MAN/'failure.json',{'status':'failed','stage':stage,'error':str(exc),'completed_runs':runs,
                                     'utc':stamp(),'total_seconds':time.perf_counter()-began});raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run','prepare','worker']);p.add_argument('--method')
    a=p.parse_args();c=config()
    if a.stage=='run':driver(c)
    elif a.stage=='prepare':prepare(c)
    else:worker(a.method,c)
