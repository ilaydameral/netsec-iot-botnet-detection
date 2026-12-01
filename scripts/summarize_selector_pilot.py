"""Validate all DEC-006 artifacts before producing a separate exploratory report."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from scripts.run_selector_pilot import ROOT, MAN, CFG, TABLE, config, split, stamp
from scripts.run_reliability import benchmark, verify
from scripts.summarize_reliability import independent
from src.netsec.data import sha256_file, write_json
from src.netsec.models import make_model, parameter_metadata
from src.netsec.stable_features import estimate, subsets


def main():
    started=time.perf_counter();c=config()
    complete=json.loads((MAN/'completion.json').read_text());frozen=json.loads((MAN/'source-snapshot.json').read_text())
    if complete['status']!='completed' or complete['new_classifier_fits']!=7 or len(complete['runs'])!=7:
        raise ValueError('Seven complete fits required')
    verify(frozen['protected_sha256']);verify({'configs/selector_pilot.yaml':complete['config_sha256'],
                                            'data/manifests/selector-pilot/selection.json':complete['selection_sha256']})
    s=json.loads((MAN/'selection.json').read_text())
    verify({s[k]:s[k+'_sha256'] for k in ['source_sample','split','scores']})
    x,meta,features=benchmark();train,val=split(meta,c)
    sample=pd.read_parquet(ROOT/s['source_sample']);saved_split=pd.read_parquet(ROOT/s['split'])
    positions,scores=estimate(x,meta,c['training_devices'],c['source_per_device_class'],c['seed'],c['mi_neighbors'])
    if sample.row_id.tolist()!=meta.iloc[positions].row_id.tolist():raise ValueError('Selector sample not reproducible')
    pd.testing.assert_frame_equal(sample.reset_index(drop=True),meta.iloc[positions][list(sample.columns)].reset_index(drop=True))
    if set(sample.device_id)!=set(range(3,10)) or not sample.groupby(['device_id','binary_label']).size().eq(1000).all():
        raise ValueError('Incorrect selector sources/counts')
    original_scores=pd.read_csv(ROOT/s['scores'])
    if original_scores.feature.tolist()!=features:raise ValueError('Score schema differs')
    np.testing.assert_allclose(original_scores[scores.columns],scores,rtol=0,atol=1e-14)
    expected_sets=subsets(scores,c['subset_size'],c['seed'])
    if list(s['subsets'])!=c['methods']:raise ValueError('Changed comparison matrix')
    for role,pos in [('training',train),('validation',val)]:
        part=saved_split[saved_split.role==role]
        pd.testing.assert_frame_equal(part[['row_id','device_id','binary_label']].reset_index(drop=True),
                                      meta.iloc[pos][['row_id','device_id','binary_label']].reset_index(drop=True))
    if not saved_split.row_id.is_unique or 1 in set(saved_split.device_id):raise ValueError('Duplicate/leaked split IDs')
    if len(saved_split)!=len(train)+len(val):raise ValueError('Split coverage differs')
    rows=[];sources={};max_error=0.;metrics=0
    for method,entry in zip(c['methods'],complete['runs']):
        rel=f"results/run_metadata/{entry['run_id']}.json";verify({rel:entry['metadata_sha256']});sources[rel]=sha256_file(ROOT/rel)
        r=json.loads((ROOT/rel).read_text());idx=expected_sets[method]
        if (r['status']!='completed' or r['method']!=method or r['config_sha256']!=sha256_file(CFG)
            or r['selection_sha256']!=sha256_file(MAN/'selection.json') or r['training_devices']!=list(range(3,10))
            or r['validation_device']!=2 or r['excluded_outer_device']!=1 or r['seed']!=42 or r['threshold']!=.5):
            raise ValueError('Changed/incomplete pilot run')
        if r['feature_indices']!=idx.tolist() or r['features']!=[features[i] for i in idx]:raise ValueError('Incorrect selected subset')
        if len(idx)!=(115 if method=='all115' else 20):raise ValueError('Feature count differs')
        if r['model_parameters']!=parameter_metadata(make_model('rf',42)):raise ValueError('RF configuration differs')
        verify({r['model_artifact']:r['model_sha256']});model=joblib.load(ROOT/r['model_artifact'])
        if model.n_features_in_!=len(idx) or model.get_params()!=make_model('rf',42).get_params():raise ValueError('Saved estimator differs')
        row={'method':method,'run_id':r['run_id'],'features':len(idx),'fit_seconds':r['fit_seconds'],
             'model_bytes':r['model_bytes'],'peak_process_rss_bytes':r['peak_process_rss_bytes']}
        for role,pos in [('training',train),('validation',val)]:
            info=r[role];verify({info['path']:info['sha256']});f=pd.read_parquet(ROOT/info['path'])
            pd.testing.assert_frame_equal(f[['row_id','device_id','binary_label']].reset_index(drop=True),
                                          meta.iloc[pos][['row_id','device_id','binary_label']].reset_index(drop=True))
            if not np.array_equal(f.prediction,(f.probability_botnet>=.5).astype('int8')):raise ValueError('Threshold labels differ')
            independent(f.binary_label.to_numpy(),f.probability_botnet.to_numpy(),info['metrics']);metrics+=1
            take=np.linspace(0,len(pos)-1,min(128,len(pos)),dtype=int)
            replay=model.predict_proba(x[pos[take]][:,idx])[:,list(model.classes_).index(1)]
            error=float(np.max(np.abs(replay-f.probability_botnet.to_numpy()[take])));max_error=max(max_error,error)
            if error>1e-12:raise ValueError('Saved estimator replay failed')
            if not np.array_equal(replay>=.5,f.prediction.to_numpy()[take]):raise ValueError('Replayed class labels differ')
            for key in ['macro_f1','fpr','botnet_recall','fp','fn','tn','tp','benign_n','botnet_n']:
                row[f'{role}_{key}']=info['metrics'][key]
            row[f'{role}_seconds_per_10000']=info['seconds_per_10000']
        rows.append(row)
    table=TABLE/'comparison.csv';pd.DataFrame(rows).to_csv(table,index=False)
    overlap=[]
    for i,a in enumerate(c['methods']):
        for b in c['methods'][i+1:]:
            sa=set(expected_sets[a]);sb=set(expected_sets[b])
            overlap.append({'method_a':a,'method_b':b,'common_features':len(sa&sb),'jaccard':len(sa&sb)/len(sa|sb),
                            'identical_set':sa==sb})
    pd.DataFrame(overlap).to_csv(TABLE/'feature_overlap.csv',index=False)
    report=ROOT/'reports/weekly/assignment-03/Selector_Feasibility_Pilot.md'
    lines=['# Source-only feature-selection feasibility pilot — exploratory draft','',
           '## Scope and access boundary','',
           'Under DEC-006, seven new RF classifiers were fitted on the unchanged controlled benchmark from devices 3–9. '
           'Device 2 provided validation only; device 1 contributed no selection, fitting or evaluation rows. '
           'This is a post-result feasibility pilot, not an independent confirmation or a replacement for E1/E2. '
           f'The classifier training population contained {len(train):,} rows and validation {len(val):,} rows. '
           f'Feature selection used {len(sample):,} source rows: 1,000 per device/binary class.','',
           '## Fixed selector and baselines','',
           'Per-device continuous mutual information was converted to average-tie percentile ranks, then its median across source devices defined utility. '
           'Stability penalty was the maximum pairwise benign-source KS distance per feature. '
           'The three compact candidates ranked utility minus λ times stability (λ = 0, 0.5, 1). '
           'Pooled MI, stability-only and seed-42 random subsets also retained 20 original features. '
           'All-feature RF retained 115. Every estimator used the original 300-tree RF settings and the fixed ≥0.5 decision threshold. '
           'Features were passed in original column order; no scaling, synthetic examples or new engineered features were introduced. '
           'The RF sqrt setting implies different candidate-feature counts per tree split for 20 versus 115 inputs.','',
           '## Training and device-2 validation','',
           '| Method | Inputs | Train macro-F1 | Validation macro-F1 | Validation FP / FN | FPR (%) | Attack recall (%) | Fit (s) | Model (MiB) | Score s/10k |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['features']} | {r['training_macro_f1']:.8f} | {r['validation_macro_f1']:.8f} | {r['validation_fp']} / {r['validation_fn']} | {100*r['validation_fpr']:.6f} | {100*r['validation_botnet_recall']:.6f} | {r['fit_seconds']:.2f} | {r['model_bytes']/2**20:.3f} | {r['validation_seconds_per_10000']:.4f} |")
    lines+=['',f"Comment: validation comprises {rows[0]['validation_benign_n']:,} benign and {rows[0]['validation_botnet_n']:,} attack rows, identical across all methods. "
            'Confusion counts preserve the resolution hidden by rounded near-ceiling F1. One device cannot estimate worst-device behavior. '
            'Timing is a single local run of batched predict_proba calls, excluding feature slicing and I/O; this is not a controlled speed benchmark or measured feature-extraction saving.','',
            '## Selected-feature overlap','',
            '| Pair of compact methods | Shared inputs (of 20) | Identical subset |','|---|---:|---|']
    for r in overlap:
        if r['method_a']!='all115' and r['method_b']!='all115':
            lines.append(f"| {r['method_a']} / {r['method_b']} | {r['common_features']} | {'yes' if r['identical_set'] else 'no'} |")
    lines+=['','Comment: overlapping subsets limit the effective distinction between ablations. '
            'Identical subsets would be reported without replacement or a new search. '
            'The complete 115-feature utility/KS/MI table and every selected input are saved, allowing inspection beyond performance summaries.','',
            '## Verification and interpretation boundary','',
            f'All seven fits completed in {complete["total_seconds"]:.1f} seconds of the 1,200-second invocation budget. '
            f'The selector sample and every score were recomputed, {metrics} training/validation metric objects were independently derived from saved predictions, '
            f'and saved estimators were replayed on up to 128 rows per role (maximum probability difference {max_error:.3g}). '
            'Source/validation separation, feature allowlists/counts, actual saved RF settings and original protected artifacts were checked. '
            'The technical feasibility gate passes independently of model performance.','',
            'A low validation FPR alone does not establish superiority, absence of overfitting, novelty or publication readiness. '
            'Existing N-BaIoT outcomes were already available during candidate design. A full method would require separately accepted nested device-group selection, '
            'matched controls including pooled SHAP, multiple seeds, broader closest-work review and compatible untouched confirmation. '
            'No such full study or new outer-device evaluation is activated by this pilot.','',
            'Evidence: `data/manifests/selector-pilot/selection.json`, `completion.json`, `validation.json`; '
            '`results/tables/selector-pilot/comparison.csv`, `feature_scores.csv`, `feature_overlap.csv`; '
            '`results/run_metadata/SEL-PILOT-d1-v2-*-s42.json`. Decision: [[DEC-006 Selector Feasibility Pilot]]. '
            'Literature boundaries remain in [[EXT-003 Source-only Stable Features Candidate]].']
    report.write_text('\n'.join(lines)+'\n')
    verify(frozen['protected_sha256'])
    outputs=[table,TABLE/'feature_scores.csv',TABLE/'feature_overlap.csv',report]
    write_json(MAN/'validation.json',{'status':'passed','validated_utc':stamp(),'phase':'optional','analysis_status':'exploratory',
               'decision':'DEC-006','fits':7,'metric_objects':metrics,'selector_scores_reproduced':True,
               'selector_sample_rows':len(sample),'training_rows':len(train),'validation_rows':len(val),
               'saved_model_replay_rows_per_role':128,'model_replay_max_abs_error':max_error,
               'protected_originals_unchanged':True,'outer_device_evaluated':False,
               'run_metadata_sha256':sources,'output_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in outputs},
               'validation_seconds':time.perf_counter()-started,'script_sha256':sha256_file(ROOT/'scripts/summarize_selector_pilot.py')})
    print(pd.DataFrame(rows)[['method','features','validation_macro_f1','validation_fp','validation_fn','validation_fpr','validation_botnet_recall']].to_string(index=False))
    print(f'Validation passed: 7 fits, {metrics} metric objects, max replay error {max_error:.3g}',flush=True)


if __name__=='__main__':main()
