"""Package a tiny attributed example and references to unchanged research artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.netsec.data import DEVICES,sha256_file,write_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    audit=json.loads((ROOT/'data/manifests/e0-audit.json').read_text())
    feature_path=ROOT/'data/processed/benchmark-device-01.parquet'
    if sha256_file(feature_path)!=audit['benchmark_feature_files'][str(feature_path.relative_to(ROOT))]:raise ValueError('Example source changed')
    meta=pd.read_parquet(ROOT/'data/manifests/benchmark.parquet');meta=meta[meta.device_id==1].reset_index(drop=True)
    features=pd.read_parquet(feature_path)
    if features.row_id.tolist()!=meta.row_id.tolist():raise ValueError('Example alignment failed')
    ids=np.sort(np.r_[np.flatnonzero((meta.binary_label==0).to_numpy())[:16],np.flatnonzero((meta.binary_label==1).to_numpy())[:16]])
    out=ROOT/'app/assets';out.mkdir(parents=True,exist_ok=True)
    features.iloc[ids][audit['features']].to_csv(out/'example.csv',index=False,float_format='%.17g')
    write_json(out/'example_provenance.json',{'dataset':'N-BaIoT','license':'CC BY 4.0',
              'source_url':'https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot',
              'citation':'Y. Meidan et al., N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders, IEEE Pervasive Computing 17(3), 2018, 12–22. DOI 10.1109/MPRV.2018.03367731.',
              'source_feature_file':str(feature_path.relative_to(ROOT)),'source_sha256':sha256_file(feature_path),
              'selection':'First 16 benign and first 16 botnet benchmark records of held-out device 1, preserved source order; demonstration, not a new benchmark.',
              'records':meta.iloc[ids][['row_id','device_id','source_class','binary_label']].to_dict(orient='records')})
    paths=['data/manifests/e0-audit.json','results/tables/selected_models_seed42.json',
           'results/tables/protocol_summary_seed42.csv','results/tables/device_metrics_seed42.csv',
           'results/tables/paired_statistics_seed42.json','results/tables/ranking_seed42.json',
           'results/tables/selected_model_seed_summary.csv',
           'results/tables/e2s/model_summary.csv','results/tables/e2s/device_comparison.csv',
           'results/tables/selector-guard/comparison.csv','results/tables/selector-pilot/comparison.csv',
           'results/figures/device_macro_f1_seed42.png','results/figures/median_gap_ci_seed42.png',
           'results/figures/paired_gap_heatmap_seed42.png','results/figures/e2s/false_positive_rates.png',
           'results/figures/rf_lodo_confusion_seed42.png','results/figures/xgb_lodo_confusion_seed42.png',
           'app/assets/example.csv','app/assets/example_provenance.json']
    models={};packages=None
    for key in ['rf','xgb']:
        rel=f'results/run_metadata/CONFIRMATORY-E2-d1-{key}-s42.json';r=json.loads((ROOT/rel).read_text())
        if sha256_file(ROOT/r['model_artifact'])!=r['model_sha256']:raise ValueError('Saved model changed')
        paths.extend([rel,r['model_artifact']])
        models[key]={'run_id':r['run_id'],'metadata':rel,'artifact':r['model_artifact'],'sha256':r['model_sha256']}
        used={p:r['packages'][p] for p in ['numpy','pandas','scikit-learn','scipy','joblib','xgboost']}
        if packages is not None and packages!=used:raise ValueError('Models have different package versions')
        packages=used
    write_json(ROOT/'app/artifacts.json',{'format_version':1,'purpose':'Frozen local research demonstrator; no live IDS or training.',
              'schema':{'features':audit['features'],'sha256':audit['schema_sha256'],
                        'excluded_metadata':['device_id','row_id','binary_label','source_file','source_class','attack_type','botnet_family','feature_hash']},
              'devices':{str(i+1):name for i,name in enumerate(DEVICES)},'models':models,'inference_packages':packages,
              'inputs':{p:sha256_file(ROOT/p) for p in paths}})
    print('Prepared 32 attributed held-out examples and two frozen model references; no training.')


if __name__=='__main__':main()
