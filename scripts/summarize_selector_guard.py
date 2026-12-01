"""Independently verify the six-fit repair pilot and produce a separate draft."""
import json
import time
import joblib
import numpy as np
import pandas as pd

from scripts.run_selector_guard import ROOT,MAN,TABLE,CFG,PRIOR,config,candidate_sets
from scripts.run_selector_pilot import split,stamp
from scripts.run_reliability import benchmark,verify
from scripts.summarize_reliability import independent
from src.netsec.data import sha256_file,write_json
from src.netsec.models import make_model,parameter_metadata


def independent_collisions(values,y,dtype):
    frame=pd.DataFrame(np.array(values,dtype=dtype,copy=True));frame[frame==0]=0
    if not np.isfinite(frame.to_numpy()).all():raise ValueError('Nonfinite model representation')
    h=pd.util.hash_pandas_object(frame,index=False)
    grouped=pd.DataFrame({'h':h.to_numpy(),'y':np.asarray(y)}).groupby('h').y.agg(['size','sum'])
    mixed=grouped[(grouped['sum']>0)&(grouped['sum']<grouped['size'])]
    for digest in mixed.index:
        a=frame.loc[h==digest].to_numpy()
        if not np.equal(a,a[0]).all():raise ValueError('Independent hash grouping is not exact')
    distinct=len(frame.drop_duplicates())
    if distinct!=len(grouped):raise ValueError('Independent hash collision')
    counts={'distinct_vectors':distinct,'mixed_vectors':len(mixed),'mixed_rows':int(mixed['size'].sum()),
            'mixed_benign':int((mixed['size']-mixed['sum']).sum()),'mixed_attack':int(mixed['sum'].sum()),
            'minimum_errors':int(np.minimum(grouped['sum'],grouped['size']-grouped['sum']).sum())}
    return counts,h.isin(mixed.index).to_numpy()


def main():
    began=time.perf_counter();c=config();frozen=json.loads((MAN/'source-snapshot.json').read_text())
    complete=json.loads((MAN/'completion.json').read_text());s=json.loads((MAN/'selection.json').read_text())
    if complete['status']!='completed' or len(complete['runs'])!=6 or complete['new_classifier_fits']!=6:
        raise ValueError('Six complete cells required')
    verify(frozen['protected_sha256']);verify({str(CFG.relative_to(ROOT)):complete['config_sha256'],
            str((MAN/'selection.json').relative_to(ROOT)):complete['selection_sha256'],
            s['candidate_table']:s['candidate_table_sha256'],s['collision_audit']:s['collision_audit_sha256'],s['split']:s['split_sha256']})
    x,meta,features=benchmark();train,val=split(meta,c);xt=x[train];yt=meta.iloc[train].binary_label.to_numpy()
    old=json.loads((PRIOR/'selection.json').read_text());scores=pd.read_csv(ROOT/old['scores'])
    expected,scan,before,after=candidate_sets(xt,yt,scores,old,c)
    candidates=pd.read_csv(ROOT/s['candidate_table'])
    np.testing.assert_allclose(candidates[['feature_index','score','minimum_errors_after_add']],
                               pd.DataFrame(scan)[['feature_index','score','minimum_errors_after_add']],rtol=0,atol=1e-14)
    base=s['base_indices'];base_summary,mixed_mask=independent_collisions(xt[:,base],yt,'float32')
    if base_summary!=s['base_collisions']:raise ValueError('Base collision count differs')
    # Since all proposed additions refine this same exact mixed group, check their
    # class counts independently using pandas value groups rather than void rows.
    for r in candidates.itertuples():
        frame=pd.DataFrame({'value':xt[mixed_mask,r.feature_index].astype('float32'),'y':yt[mixed_mask]})
        groups=frame.groupby('value').y.agg(['size','sum'])
        count=int(np.minimum(groups['sum'],groups['size']-groups['sum']).sum())
        if count!=r.minimum_errors_after_add:raise ValueError('Independent candidate refinement differs')
    eligible=candidates[candidates.minimum_errors_after_add==0].sort_values(['score','feature_index'],ascending=[False,True])
    chosen=list(set(s['subsets']['guard21']['indices'])-set(base))
    if len(chosen)!=1 or chosen[0]!=int(eligible.iloc[0].feature_index):raise ValueError('Guard tie/order differs')
    if s['guard_collisions']['minimum_errors']!=0:raise ValueError('Guard did not repair source')
    mapping={('prior',n):v['indices'] for n,v in old['subsets'].items()}
    mapping.update({('new',n):v.tolist() for n,v in expected.items()})
    audit=pd.read_csv(ROOT/s['collision_audit']);collision_checks=0
    for row in audit.to_dict(orient='records'):
        values=xt[:,mapping[(row['stage'],row['method'])]]
        actual,_=independent_collisions(values,yt,row['dtype'])
        for key,value in actual.items():
            if row[key]!=value:raise ValueError('Independent full projection audit differs')
        collision_checks+=1
    if collision_checks!=26:raise ValueError('Incomplete projection audit')
    population=pd.read_parquet(ROOT/s['split'])
    for role,pos in [('training',train),('validation',val)]:
        f=population[population.role==role]
        pd.testing.assert_frame_equal(f[['row_id','device_id','binary_label']].reset_index(drop=True),
                                      meta.iloc[pos][['row_id','device_id','binary_label']].reset_index(drop=True))
    if not population.row_id.is_unique or set(population.device_id)!=set(range(2,10)):raise ValueError('Split firewall differs')
    rows=[];sources={};max_error=0.;checked=0
    for method,entry in zip(c['methods'],complete['runs']):
        rel=f"results/run_metadata/{entry['run_id']}.json";verify({rel:entry['metadata_sha256']});sources[rel]=sha256_file(ROOT/rel)
        r=json.loads((ROOT/rel).read_text());idx=expected[method]
        if (r['status']!='completed' or r['method']!=method or r['config_sha256']!=sha256_file(CFG)
            or r['selection_sha256']!=sha256_file(MAN/'selection.json') or r['training_devices']!=list(range(3,10))
            or r['validation_device']!=2 or r['excluded_outer_device']!=1 or r['seed']!=42 or r['threshold']!=.5):
            raise ValueError('Changed/incomplete guard cell')
        if r['feature_indices']!=idx.tolist() or r['features']!=[features[j] for j in idx] or len(idx)!=21:
            raise ValueError('Incorrect original predictor subset')
        if r['model_parameters']!=parameter_metadata(make_model('rf',42)):raise ValueError('Changed RF settings')
        verify({r['model_artifact']:r['model_sha256']});model=joblib.load(ROOT/r['model_artifact'])
        if model.n_features_in_!=21 or model.get_params()!=make_model('rf',42).get_params():raise ValueError('Saved estimator differs')
        row={'method':method,'run_id':r['run_id'],'features':21,'fit_seconds':r['fit_seconds'],
             'model_bytes':r['model_bytes'],'peak_process_rss_bytes':r['peak_process_rss_bytes']}
        group=audit[(audit.stage=='new')&(audit.method==method)&(audit.dtype=='float32')].iloc[0]
        row['source_minimum_errors']=int(group.minimum_errors)
        for role,pos in [('training',train),('validation',val)]:
            info=r[role];verify({info['path']:info['sha256']});p=pd.read_parquet(ROOT/info['path'])
            pd.testing.assert_frame_equal(p[['row_id','device_id','binary_label']].reset_index(drop=True),
                                          meta.iloc[pos][['row_id','device_id','binary_label']].reset_index(drop=True))
            if not np.array_equal(p.prediction,(p.probability_botnet>=.5).astype('int8')):raise ValueError('Wrong threshold labels')
            independent(p.binary_label.to_numpy(),p.probability_botnet.to_numpy(),info['metrics']);checked+=1
            take=np.linspace(0,len(pos)-1,min(128,len(pos)),dtype=int)
            replay=model.predict_proba(x[pos[take]][:,idx])[:,list(model.classes_).index(1)]
            error=float(np.max(np.abs(replay-p.probability_botnet.to_numpy()[take])));max_error=max(max_error,error)
            if error>1e-12 or not np.array_equal(replay>=.5,p.prediction.to_numpy()[take]):raise ValueError('Model replay failed')
            for key in ['macro_f1','fpr','botnet_recall','fp','fn','tn','tp','benign_n','botnet_n']:row[f'{role}_{key}']=info['metrics'][key]
            row[f'{role}_seconds_per_10000']=info['seconds_per_10000']
        rows.append(row)
    table=TABLE/'comparison.csv';pd.DataFrame(rows).to_csv(table,index=False)
    overlap=[]
    for i,a in enumerate(c['methods']):
        for b in c['methods'][i+1:]:
            sa=set(expected[a]);sb=set(expected[b]);overlap.append({'method_a':a,'method_b':b,'shared':len(sa&sb),'identical':sa==sb})
    pd.DataFrame(overlap).to_csv(TABLE/'feature_overlap.csv',index=False)
    guard=next(r for r in rows if r['method']=='guard21');score21=next(r for r in rows if r['method']=='score21')
    utility=next(r for r in rows if r['method']=='utility21');mi=next(r for r in rows if r['method']=='pooled_mi21')
    report=ROOT/'reports/weekly/assignment-03/Consistency_Guard_Pilot.md'
    lines=['# Source-consistency repair — exploratory pilot draft','',
           '## Accepted scope','',
           'DEC-007 authorized six new RF fits, all with 21 original features. Training/guard devices are 3–9 (377,936 rows); '
           'device 2 is validation only (43,111 rows); device 1 is excluded. The old device-2 outcomes and source preflight were already seen. '
           'This post-result pilot is not an untouched confirmation or full nested method study. Original experiments and cumulative DOCX remain unchanged.','',
           '## Selection mechanism and source audit','',
           'The guard retains the previous lambda=1 top-20 features and adds one original feature that removes all exact opposite-label collisions on the full source training population. '
           'Candidate preference is the unchanged utility-minus-KS score, then original column index. MI/KS scores from the earlier 14,000-source-row sample are reused. '
           'No validation data enter this choice. Inconsistency sums min(benign, attack) over exact projected-vector groups. '
           'The guard uses float32, matching the installed RF fit/prediction input conversion, with signed zero canonicalized and no additional rounding.','',
           f'The base has {before["mixed_vectors"]} mixed vector, {before["mixed_benign"]:,} benign and {before["mixed_attack"]:,} attack rows within it, '
           f'and a finite-source minimum-error count of {before["minimum_errors"]}. Of 95 possible additions, {len(eligible)} eliminate these conflicts. '
           f'The fixed rule selects `{features[chosen[0]]}` (index {chosen[0]}), yielding zero exact source collisions. '
           'This is an empirical consistency property, not a guarantee of low FPR or generalization.','',
           '| Prior subset | Float64 minimum errors | RF float32 minimum errors |','|---|---:|---:|']
    for name in ['all115','utility_l1','stability_only','utility_l0','pooled_mi','random20']:
        t=audit[(audit.stage=='prior')&(audit.method==name)].set_index('dtype')
        lines.append(f'| {name} | {int(t.loc["float64","minimum_errors"]):,} | {int(t.loc["float32","minimum_errors"]):,} |')
    lines+=['','Comment: precision can merge vectors that differ in float64; the guard therefore checks the representation consumed by RF. '
            'The minimum is over this finite labeled training population; it is not a population Bayes-error estimate or a lower bound specifically on false positives. '
            'Source errors can be redistributed between false positives and false negatives.','',
            '## Equal-size model comparison','',
            '| Method | Source minimum errors | Train macro-F1 | Validation macro-F1 | Validation FP / FN | FPR (%) | Attack recall (%) | Fit (s) | Model (MiB) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['method']} | {r['source_minimum_errors']} | {r['training_macro_f1']:.8f} | {r['validation_macro_f1']:.8f} | {r['validation_fp']} / {r['validation_fn']} | {r['validation_fpr']*100:.6f} | {r['validation_botnet_recall']*100:.6f} | {r['fit_seconds']:.2f} | {r['model_bytes']/2**20:.3f} |")
    lines+=['','Comment: all six rows use identical training/validation records, RF settings/seed and >=0.5 threshold. '
            'Score21 extends the same original ranking; random_add21 appends one seed-42 random input to the same base. '
            'Utility/MI/random21 are equally sized subset controls. Candidate-scan cost is separate from classifier-fitting cost; '
            'the guard inspects 95 candidates but fits only one model. A source-consistency pass alone is not a validation benefit.','',
            '## Observed trade-off','',
            f"Guard21 produces {guard['validation_fp']} FP / {guard['validation_fn']} FN. Score21 produces {score21['validation_fp']} / {score21['validation_fn']}; "
            f"utility21 {utility['validation_fp']} / {utility['validation_fn']}; pooled MI21 {mi['validation_fp']} / {mi['validation_fn']}. "
            'All controls are retained; these exact counts, rather than a rounded near-perfect F1, determine the descriptive comparison. '
            'No method is selected for deployment or claimed generally superior from this one-device/one-seed pilot. '
            'The unchanged earlier 115-feature and random20 controls both had 0 FP / 6 FN, contextual values rather than equal-size new fits.','',
            '## Verification and limitations','',
            f'Six new fits completed in {complete["total_seconds"]:.2f} seconds. Independently checked {checked} metric objects, '
            f'{collision_checks} full projection audits, all 95 candidate additions, exact split/feature/parameter identity, '
            f'and saved-model replay on 128 rows/role (maximum probability error {max_error:.3g}). Protected original artifacts remained unchanged. '
            'The technical gate is independent of favorable performance.','',
            'Consistency-based feature selection is established work, not an invention of this project. '
            'Academic boundaries: [[SRC-018 Dash and Liu 2003 Consistency Selection]], [[SRC-019 Shin et al 2011 Consistency Measures]], '
            'and [[EXT-003 Source-only Stable Features Candidate]]. A novel source-only reliability contribution remains unverified. '
            'Exact source consistency is weak for continuous-valued data and may coexist with overfitting; float32 equality is not a model of all tree split tolerances. '
            'A full study needs separately accepted device-group validation, stronger matched baselines/seeds and compatible untouched confirmation.','',
            'Artifacts: `data/manifests/selector-guard/{selection,completion,validation}.json`; '
            '`results/tables/selector-guard/{candidate_additions,source_collision_audit,comparison,feature_overlap}.csv`; '
            '`results/run_metadata/GUARD-d1-v2-*-s42.json`. Run: [[RUN-GUARD-001 Source Consistency Repair]].']
    report.write_text('\n'.join(lines)+'\n');verify(frozen['protected_sha256'])
    outputs=[TABLE/n for n in ['candidate_additions.csv','source_collision_audit.csv','comparison.csv','feature_overlap.csv']]+[report]
    write_json(MAN/'validation.json',{'status':'passed','decision':'DEC-007','phase':'optional','analysis_status':'exploratory',
               'validated_utc':stamp(),'fits':6,'metric_objects':checked,'source_projection_audits':collision_checks,
               'candidate_additions_independently_checked':len(candidates),'guard_source_minimum_errors':0,
               'training_rows':len(train),'validation_rows':len(val),'selected_addition':features[chosen[0]],
               'model_replay_max_abs_error':max_error,'protected_originals_unchanged':True,'outer_device_evaluated':False,
               'run_metadata_sha256':sources,'output_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in outputs},
               'validation_seconds':time.perf_counter()-began,'script_sha256':sha256_file(ROOT/'scripts/summarize_selector_guard.py')})
    print(pd.DataFrame(rows)[['method','source_minimum_errors','validation_macro_f1','validation_fp','validation_fn']].to_string(index=False))
    print(f'Validated six fits / {checked} metric objects / {collision_checks} projections / 95 additions.',flush=True)


if __name__=='__main__':main()
