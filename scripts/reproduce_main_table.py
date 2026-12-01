"""Reconstruct the main table from predictions in a separate environment, no refits."""
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from src.netsec.data import sha256_file,write_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    began=time.perf_counter()
    if Path(sys.prefix).resolve()==(ROOT/'.venv').resolve():raise RuntimeError('Run in a newly created separate environment, not the scientific .venv')
    complete=json.loads((ROOT/'results/run_metadata/initial-core-completion.json').read_text())
    if complete['status']!='completed':raise ValueError('Complete source required')
    meta=pd.read_parquet(ROOT/'data/manifests/benchmark.parquet');lookup=meta.set_index('row_id')
    split=pd.read_parquet(ROOT/'data/manifests/e1-split.parquet')
    test_ids=set(split[split.e1_partition=='test'].row_id);inputs={};rows=[];checks=0
    audit_sha=sha256_file(ROOT/'data/manifests/e0-audit.json')
    for name in ['dummy','lr','dt','rf','xgb']:
        for protocol,folds in [('E1',[1]),('E2',range(1,10))]:
            for fold in folds:
                rid=f'CONFIRMATORY-{protocol}{"-d"+str(fold) if protocol=="E2" else ""}-{name}-s42'
                rel=f'results/run_metadata/{rid}.json';r=json.loads((ROOT/rel).read_text());inputs[rel]=sha256_file(ROOT/rel)
                if r['status']!='completed' or r['e0_audit_sha256']!=audit_sha:raise ValueError('Invalid source record')
                pred=ROOT/r['predictions']
                if sha256_file(pred)!=r['predictions_sha256']:raise ValueError('Changed predictions')
                inputs[r['predictions']]=r['predictions_sha256'];f=pd.read_parquet(pred)
                ids=set(f.row_id);expected=test_ids if protocol=='E1' else set(meta[meta.device_id==fold].row_id)
                if not f.row_id.is_unique or ids!=expected:raise ValueError('Split identity mismatch')
                truth=lookup.loc[f.row_id]
                if not np.array_equal(f.binary_label,truth.binary_label) or not np.array_equal(f.device_id,truth.device_id):raise ValueError('Ground truth mismatch')
                if not np.array_equal(f.prediction,(f.probability_botnet>=.5).astype('int8')):raise ValueError('Threshold mismatch')
                for d,g in f.groupby('device_id'):
                    y=g.binary_label.to_numpy();p=g.probability_botnet.to_numpy()
                    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid probability')
                    z=p>=.5;tn=int(((y==0)&~z).sum());fp=int(((y==0)&z).sum());fn=int(((y==1)&~z).sum());tp=int(((y==1)&z).sum())
                    f1=(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))/2
                    fpr=fp/(tn+fp);recall=tp/(tp+fn);bacc=(1-fpr+recall)/2
                    original=next(t for t in r['device_metrics'] if t['device_id']==d)
                    for k,value in [('macro_f1',f1),('fpr',fpr),('botnet_recall',recall),('balanced_accuracy',bacc)]:
                        if not np.isclose(original[k],value,rtol=0,atol=1e-12):raise ValueError('Recomputed metric mismatch')
                    checks+=1;rows.append({'model':name,'protocol':protocol,'device_id':int(d),'macro_f1':f1,'fpr':fpr,'botnet_recall':recall,'balanced_accuracy':bacc})
    d=pd.DataFrame(rows);summary=[]
    for name in ['dummy','lr','dt','rf','xgb']:
        for protocol in ['E1','E2']:
            t=d[(d.model==name)&(d.protocol==protocol)].sort_values('device_id')
            if t.device_id.tolist()!=list(range(1,10)):raise ValueError('Device pairing mismatch')
            summary.append({'model':name,'protocol':protocol,'device_n':9,'median_macro_f1':float(t.macro_f1.median()),
                            'mean_macro_f1':float(t.macro_f1.mean()),'std_macro_f1_ddof1':float(t.macro_f1.std(ddof=1)),
                            'min_macro_f1':float(t.macro_f1.min()),'max_macro_f1':float(t.macro_f1.max()),
                            'median_fpr':float(t.fpr.median()),'median_botnet_recall':float(t.botnet_recall.median()),
                            'median_balanced_accuracy':float(t.balanced_accuracy.median())})
    actual=pd.DataFrame(summary);reference=ROOT/'results/tables/protocol_summary_seed42.csv';expected=pd.read_csv(reference)
    if list(actual)!=list(expected) or not actual[['model','protocol']].equals(expected[['model','protocol']]):raise ValueError('Summary layout/order differs')
    numbers=list(actual.columns[2:]);max_error=float(np.max(np.abs(actual[numbers].to_numpy()-expected[numbers].to_numpy())))
    if max_error>1e-12:raise ValueError('Main table did not reproduce')
    out=ROOT/'results/tables/reproduction/protocol_summary_seed42.csv';out.parent.mkdir(parents=True,exist_ok=True);actual.to_csv(out,index=False)
    for rel,digest in inputs.items():
        if sha256_file(ROOT/rel)!=digest:raise ValueError('Input changed during reproduction')
    write_json(ROOT/'results/run_metadata/clean-analysis-reproduction.json',{
        'status':'passed','verified_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Main-table analysis reproduced from saved initial predictions in a fresh separate environment; not fresh acquisition, E0 or model retraining.',
        'python':sys.version,'environment':sys.prefix,'scientific_environment_untouched':True,
        'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','scipy','pyarrow','joblib','xgboost']},
        'records':50,'device_metric_objects':checks,'summary_rows':len(actual),'maximum_absolute_error':max_error,
        'reference_sha256':sha256_file(reference),'output':str(out.relative_to(ROOT)),'output_sha256':sha256_file(out),
        'input_sha256':inputs,'script_sha256':sha256_file(Path(__file__)),'total_seconds':time.perf_counter()-began})
    print(f'Reproduced {len(actual)} table rows / {checks} device metric objects from 50 runs; max error {max_error:.3g}.')


if __name__=='__main__':main()
