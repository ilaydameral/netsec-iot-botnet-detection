"""Independent validation and descriptive reporting of optional E2-S only."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from src.netsec.data import sha256_file, write_json
from src.netsec.sensitivity import compare_shared

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'results/runtime_cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def check_metrics(f, m):
    y=f.binary_label.to_numpy();pred=f.prediction.to_numpy();p=f.probability_botnet.to_numpy(dtype=float)
    if not np.isfinite(p).all() or not np.array_equal(pred,(p>=.5).astype(int)):
        raise ValueError('Invalid saved predictions/threshold')
    tn=int(((y==0)&(pred==0)).sum());fp=int(((y==0)&(pred==1)).sum())
    fn=int(((y==1)&(pred==0)).sum());tp=int(((y==1)&(pred==1)).sum())
    precision,recall,_=precision_recall_curve(y,p)
    values={'macro_f1':(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))/2,
            'balanced_accuracy':(tn/(tn+fp)+tp/(tp+fn))/2,'fpr':fp/(tn+fp),'botnet_recall':tp/(tp+fn),
            'roc_auc':roc_auc_score(y,p),'pr_auc':-np.trapezoid(precision,recall)}
    for k,v in values.items():
        if not np.isclose(m[k],v,rtol=0,atol=1e-12):raise ValueError(f'Independent metric mismatch: {k}')
    for k,v in {'tn':tn,'fp':fp,'fn':fn,'tp':tp,'n':len(y),'benign_n':tn+fp,'botnet_n':tp+fn}.items():
        if m[k]!=v:raise ValueError(f'Independent count mismatch: {k}')
    if tp+fp:
        if not np.isclose(m['precision'],tp/(tp+fp),rtol=0,atol=1e-12):raise ValueError('Precision mismatch')
    elif m['precision'] is not None:raise ValueError('Undefined precision changed')


def main():
    completion_path=ROOT/'data/manifests/e2s/completion.json'
    completion=json.loads(completion_path.read_text())
    if completion['status']!='completed' or completion['evaluations']!=45:raise ValueError('Complete all optional tests first')
    frozen=json.loads((ROOT/'data/manifests/e2s/source-snapshot.json').read_text())
    audit=json.loads((ROOT/'data/manifests/e0-audit.json').read_text())
    for rel,h in {**frozen['core_sha256'],**frozen['model_prediction_sha256'],**frozen['raw_sha256'],
                  **audit['checksums'],**audit['benchmark_feature_files']}.items():
        if sha256_file(ROOT/rel)!=h:raise ValueError(f'Protected input changed: {rel}')
    rows=[];sources={};shared=0;maximum=0.0
    for info in completion['runs']:
        rid=info['run_id'];path=ROOT/f'results/run_metadata/{rid}.json'
        if sha256_file(path)!=info['metadata_sha256']:raise ValueError('Changed extension run metadata')
        r=json.loads(path.read_text());pop=r['population'];meta_path=ROOT/pop['eligible_path']
        if r['status']!='completed' or r['training_repeated']:raise ValueError('Not a frozen completed evaluation')
        if sha256_file(meta_path)!=pop['eligible_sha256'] or sha256_file(ROOT/r['model_artifact'])!=r['model_sha256']:
            raise ValueError('Population/model changed')
        pred_path=ROOT/r['predictions']
        if sha256_file(pred_path)!=r['predictions_sha256']:raise ValueError('Predictions changed')
        meta=pd.read_parquet(meta_path)
        f=pd.read_parquet(pred_path)
        if not f.row_id.is_unique or f.row_id.tolist()!=meta.row_id.tolist() or not np.array_equal(f.binary_label,meta.binary_label):
            raise ValueError('Full population coverage/ground truth mismatch')
        d=r['device_id'];expected=next(x['eligible_rows'] for x in audit['devices'] if x['device_id']==d)
        if len(f)!=expected or set(f.device_id)!={d} or d in r['training_devices']:
            raise ValueError('Wrong held-out population')
        check_metrics(f,r['metrics'])
        base=json.loads((ROOT/f"results/run_metadata/{r['baseline_run']}.json").read_text())
        control=pd.read_parquet(ROOT/base['predictions'])
        same=compare_shared(meta,f.probability_botnet.to_numpy(dtype=float),control)
        shared+=same['controlled_rows_recovered'];maximum=max(maximum,same['max_probability_abs_difference'])
        m=r['metrics'];b=r['controlled_metrics']
        row={'run_id':rid,'model':r['model'],'device_id':d,'controlled_n':b['n'],'full_n':m['n'],
             'controlled_attack_fraction':b['botnet_n']/b['n'],'full_attack_fraction':m['botnet_n']/m['n']}
        for k in ['macro_f1','fpr','botnet_recall','precision','balanced_accuracy','roc_auc','pr_auc','tn','fp','fn','tp','benign_n','botnet_n']:
            row['controlled_'+k]=b[k];row['full_'+k]=m[k]
        row.update({'full_minus_controlled_macro_f1':m['macro_f1']-b['macro_f1'],
                    'full_minus_controlled_fpr':m['fpr']-b['fpr'],
                    'train_test_shared_vectors':r['feature_overlap']['overlap_unique_vectors'],
                    'full_test_rows_on_shared_vectors':r['feature_overlap']['test_rows_with_overlap'],
                    'total_seconds':r['total_seconds'],'scoring_seconds':r['scoring_seconds'],
                    'peak_process_rss_bytes':r['peak_process_rss_bytes']})
        rows.append(row);sources[str(path.relative_to(ROOT))]=sha256_file(path)
        print(f'Validated {rid}: {len(f)} full rows',flush=True)
    df=pd.DataFrame(rows)
    summaries=[]
    expected_total=sum(x['eligible_rows'] for x in audit['devices'])
    for name,g in df.groupby('model',sort=False):
        if sorted(g.device_id)!=list(range(1,10)) or g.full_n.sum()!=expected_total:
            raise ValueError('Incomplete model/device matrix')
        summaries.append({'model':name,'devices':9,'full_total_rows':int(g.full_n.sum()),
                          'controlled_median_macro_f1':float(g.controlled_macro_f1.median()),
                          'full_median_macro_f1':float(g.full_macro_f1.median()),
                          'median_paired_full_minus_controlled':float(g.full_minus_controlled_macro_f1.median()),
                          'controlled_worst_macro_f1':float(g.controlled_macro_f1.min()),
                          'full_worst_macro_f1':float(g.full_macro_f1.min()),
                          'controlled_median_fpr':float(g.controlled_fpr.median()),
                          'full_median_fpr':float(g.full_fpr.median()),
                          'controlled_max_fpr':float(g.controlled_fpr.max()),'full_max_fpr':float(g.full_fpr.max())})
    table_dir=ROOT/'results/tables/e2s';fig_dir=ROOT/'results/figures/e2s'
    table_dir.mkdir(parents=True,exist_ok=True);fig_dir.mkdir(parents=True,exist_ok=True)
    df.to_csv(table_dir/'device_comparison.csv',index=False)
    summary=pd.DataFrame(summaries);summary.to_csv(table_dir/'model_summary.csv',index=False)
    df[df.model=='dummy'][['device_id','controlled_n','full_n','controlled_benign_n','full_benign_n',
        'controlled_botnet_n','full_botnet_n','controlled_attack_fraction','full_attack_fraction',
        'train_test_shared_vectors','full_test_rows_on_shared_vectors']].to_csv(table_dir/'population_and_overlap.csv',index=False)
    names=['lr','dt','rf','xgb'];labels=['Logistic regression','Decision tree','Random forest','XGBoost']
    fig,axes=plt.subplots(2,2,figsize=(8,6),sharey=True)
    for ax,name,label in zip(axes.flat,names,labels):
        g=df[df.model==name].sort_values('device_id')
        ax.plot(g.device_id,g.controlled_macro_f1,'o-',label='Controlled test',color='#0072B2',ms=3)
        ax.plot(g.device_id,g.full_macro_f1,'o-',label='Full eligible test',color='#D55E00',ms=3)
        ax.set(title=label,xlabel='Held-out physical device',xticks=range(1,10),ylim=(0,1.02));ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    axes[0,0].set_ylabel('Macro-F1');axes[1,0].set_ylabel('Macro-F1');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(fig_dir/f'full_vs_controlled_f1.{ext}',dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True,sharey=True)
    for ax,name in zip(axes,['rf','xgb']):
        g=df[df.model==name].sort_values('device_id')
        ax.bar(g.device_id-.18,100*g.controlled_fpr,width=.36,label='Controlled test',color='#0072B2')
        ax.bar(g.device_id+.18,100*g.full_fpr,width=.36,label='Full eligible test',color='#D55E00')
        ax.set(title=name.upper(),ylabel='False-positive rate (%)',ylim=(0,None));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.25)
    axes[1].set(xlabel='Held-out physical device',xticks=range(1,10));fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(fig_dir/f'false_positive_rates.{ext}',dpi=300)
    plt.close(fig)
    validation={'status':'passed','validated_utc':datetime.now(timezone.utc).isoformat(),'phase':'optional','analysis_status':'exploratory',
                'evaluations':45,'unique_eligible_observations':expected_total,'scored_observations_across_five_models':int(df.full_n.sum()),
                'new_training_fits':0,'controlled_rows_recovered_across_models':shared,
                'max_shared_probability_abs_difference':maximum,'shared_predicted_label_mismatches':0,
                'metrics_independently_rederived':45,'all_core_and_raw_hashes_unchanged':True,
                'run_metadata_sha256':sources,'completion_sha256':sha256_file(completion_path),
                'output_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in list(table_dir.glob('*.csv'))+list(fig_dir.glob('*'))},
                'script_sha256':sha256_file(Path(__file__)),
                'interpretation':'Nested test populations on the same nine devices; changed laboratory class proportions and exact-vector overlap. No new H1-H3 tests or causal/field-prevalence claim.'}
    write_json(ROOT/'data/manifests/e2s/validation.json',validation)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
