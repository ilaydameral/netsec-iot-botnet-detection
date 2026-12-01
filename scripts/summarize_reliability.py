"""Independently check exploratory diagnostics and make separate figures/tables."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_curve, roc_auc_score
from src.netsec.data import sha256_file, write_json
from src.netsec.diagnostics import curve_partition, exact_membership, nested_fraction
from scripts.run_reliability import ROOT, MAN, CFG, benchmark, verify

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'results/runtime_cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def independent(y, p, metrics):
    y = np.asarray(y); p = np.asarray(p); pred = p >= .5
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any(): raise ValueError('Invalid probabilities')
    tn = int(((y == 0) & ~pred).sum()); fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum()); tp = int(((y == 1) & pred).sum())
    counts = {'n': len(y), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'benign_n': tn+fp, 'botnet_n': tp+fn}
    for k, value in counts.items():
        if metrics[k] != value: raise ValueError(f'Independent count differs: {k}')
    expected = {'precision': tp/(tp+fp) if tp+fp else None,
                'fpr': fp/(tn+fp) if tn+fp else None, 'botnet_recall': tp/(tp+fn) if tp+fn else None}
    if tn+fp and tp+fn:
        precision, recall, _ = precision_recall_curve(y, p)
        expected.update({'macro_f1': (2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))/2,
                         'balanced_accuracy': (tn/(tn+fp)+tp/(tp+fn))/2,
                         'roc_auc': roc_auc_score(y, p), 'pr_auc': -np.trapezoid(precision, recall)})
    else:
        expected.update({k: None for k in ['macro_f1','balanced_accuracy','roc_auc','pr_auc']})
    for k, value in expected.items():
        if value is None:
            if metrics[k] is not None: raise ValueError(f'Undefined metric replaced: {k}')
        elif not np.isclose(metrics[k], value, atol=1e-12, rtol=0):
            raise ValueError(f'Independent metric differs: {k}')


def saved_predictions(info, meta, positions):
    verify({info['path']: info['sha256']})
    f = pd.read_parquet(ROOT/info['path'])
    if f.row_id.tolist() != meta.iloc[positions].row_id.tolist() or not np.array_equal(f.binary_label, meta.iloc[positions].binary_label):
        raise ValueError('Prediction split/ground truth differs')
    if not np.array_equal(f.prediction, (f.probability_botnet >= .5).astype('int8')):
        raise ValueError('Saved threshold labels differ')
    independent(f.binary_label, f.probability_botnet, info['metrics'])
    return f


def main():
    complete = json.loads((MAN/'completion.json').read_text()); cfg = yaml.safe_load(CFG.read_text())
    if complete['status'] != 'completed' or len(complete['runs']) != 81: raise ValueError('Complete all diagnostic cells')
    frozen = json.loads((MAN/'source-snapshot.json').read_text()); verify(frozen['protected_sha256'])
    x, meta, _ = benchmark(); by_id = pd.Series(np.arange(len(meta)), index=meta.row_id)
    training=[]; exact=[]; curves=[]; bands=[]; populations=[]; sources={}; checked=0
    max_distance_error=0.; max_replay_error=0.
    for entry in complete['runs']:
        path = ROOT/f"results/run_metadata/{entry['run_id']}.json"
        verify({str(path.relative_to(ROOT)): entry['metadata_sha256']})
        r = json.loads(path.read_text()); d = r['device_id']
        if r['status'] != 'completed' or r['config_sha256'] != frozen['config_sha256']:
            raise ValueError('Changed/incomplete diagnostic record')
        sources[str(path.relative_to(ROOT))] = sha256_file(path)
        if r['task'] == 'curve':
            pool, validation, val_device = curve_partition(meta, d)
            selected = nested_fraction(meta, pool, cfg['fractions'][r['fraction_index']], cfg['seed'])
            if val_device != r['validation_device'] or set(meta.iloc[selected].device_id) != set(r['training_devices']):
                raise ValueError('Wrong inner device partition')
            verify({r['model_artifact']: r['model_sha256']})
            model = joblib.load(ROOT/r['model_artifact'])
            row = {'run_id': r['run_id'], 'outer_excluded_device': d, 'validation_device': val_device,
                   'model': r['model'], 'fraction': r['fraction'], 'training_rows': len(selected),
                   'validation_rows': len(validation), 'fit_seconds': r['fit_seconds']}
            for role, positions in [('training', selected), ('validation', validation)]:
                f = saved_predictions(r[role], meta, positions); checked += 1
                take = np.linspace(0, len(positions)-1, min(128, len(positions)), dtype=int)
                replay = model.predict_proba(x[positions[take]])[:, list(model.classes_).index(1)]
                error = float(np.max(np.abs(replay-f.probability_botnet.to_numpy()[take])))
                if error > 1e-12: raise ValueError('New model/prediction replay mismatch')
                max_replay_error = max(max_replay_error, error)
                for key in ['macro_f1', 'fpr', 'botnet_recall', 'benign_n', 'botnet_n']:
                    row[f'{role}_{key}'] = r[role]['metrics'][key]
            row['training_minus_validation_f1'] = row['training_macro_f1'] - row['validation_macro_f1']
            curves.append(row)
        else:
            positions = np.flatnonzero((meta.device_id != d).to_numpy())
            full = pd.read_parquet(ROOT/r['source_population']['eligible_path'])
            matched = exact_membership(full.feature_hash, meta.iloc[positions].feature_hash)
            if int(matched.sum()) != r['exact_overlap']['matched_rows']: raise ValueError('Exact overlap differs')
            for m in r['models']:
                saved_predictions(m['training'], meta, positions); checked += 1
                trained = m['training']['metrics']; tested = m['controlled_test']; ft = m['full_test']
                training.append({'device_id': d, 'model': m['model'], 'training_macro_f1': trained['macro_f1'],
                                 'controlled_macro_f1': tested['macro_f1'], 'full_macro_f1': ft['macro_f1'],
                                 'training_minus_controlled_f1': trained['macro_f1']-tested['macro_f1'],
                                 'training_minus_full_f1': trained['macro_f1']-ft['macro_f1'],
                                 'training_fpr': trained['fpr'], 'controlled_fpr': tested['fpr'], 'full_fpr': ft['fpr']})
                f = pd.read_parquet(ROOT/m['source_full_predictions'])
                for label, mask in [('all', np.ones(len(full), dtype=bool)), ('exact_match', matched), ('no_exact_match', ~matched)]:
                    metrics = next(g for g in m['full_subgroups'] if g['group'] == label)
                    independent(f.binary_label.to_numpy()[mask], f.probability_botnet.to_numpy()[mask], metrics); checked += 1
                    exact.append({'device_id': d, 'model': m['model'], **metrics})
            geo = r['geometry']; verify({geo['observations']: geo['observations_sha256'], geo['bundle']: geo['bundle_sha256']})
            g = pd.read_parquet(ROOT/geo['observations']); reference=g[g.role=='reference']; cal=g[g.role=='calibration']; query=g[g.role=='query']
            if not g.row_id.is_unique or set(reference.device_id) | set(cal.device_id) != set(r['training_devices']):
                raise ValueError('Reference/calibration population incorrect')
            if set(query.device_id) != {d} or set(reference.row_id) & set(cal.row_id): raise ValueError('Geometry device separation failed')
            bundle = joblib.load(ROOT/geo['bundle']); scaler = bundle['scale']
            if scaler.n_samples_seen_ != len(positions): raise ValueError('Geometry scaler fit population differs')
            np.testing.assert_allclose(scaler.mean_, x[positions].mean(axis=0), rtol=1e-11, atol=1e-12)
            boundaries = np.quantile(cal.distance.to_numpy(), cfg['geometry_quantiles'], method='linear')
            np.testing.assert_array_equal(boundaries, geo['calibration_distance_quantiles'])
            expected_band = np.searchsorted(boundaries, query.distance.to_numpy(), side='right')
            np.testing.assert_array_equal(expected_band, query.band.to_numpy())
            xr = scaler.transform(x[by_id.loc[reference.row_id].to_numpy()])
            checks = pd.concat([cal.iloc[:6], query.iloc[:6]])
            for _, q in checks.iterrows():
                z = scaler.transform(x[[int(by_id[q.row_id])]])[0]
                direct = np.sqrt(((xr-z)**2).sum(axis=1).min()/x.shape[1])
                error = abs(float(direct)-float(q.distance)); max_distance_error=max(max_distance_error,error)
                if error > 1e-5: raise ValueError('Independent sampled nearest-reference distance differs')
            populations.append({'device_id': d, **r['exact_overlap'],
                                **{f'query_distance_q{q}':v for q,v in zip([0,10,50,90,100],geo['query_distance_quantiles'])}})
            for metrics in geo['band_metrics']:
                mask = query.band.to_numpy() == metrics['band']
                independent(query.binary_label.to_numpy()[mask], query[f"p_{metrics['model']}"].to_numpy()[mask], metrics); checked += 1
                bands.append({'device_id': d, **metrics})
        print(f"Verified {r['run_id']}", flush=True)
    td=ROOT/'results/tables/reliability'; fd=ROOT/'results/figures/reliability'
    td.mkdir(parents=True,exist_ok=True);fd.mkdir(parents=True,exist_ok=True)
    tables={'training_generalization':pd.DataFrame(training),'exact_groups':pd.DataFrame(exact),
            'learning_curves':pd.DataFrame(curves),'similarity_bands':pd.DataFrame(bands),'similarity_population':pd.DataFrame(populations)}
    for name, f in tables.items(): f.to_csv(td/f'{name}.csv',index=False)
    curve_df=tables['learning_curves']; summaries=[]
    for (name,frac), f in curve_df.groupby(['model','fraction']):
        summaries.append({'model':name,'fraction':frac,'devices':len(f),
                          'median_training_rows':float(f.training_rows.median()),
                          'median_training_f1':float(f.training_macro_f1.median()),
                          'median_validation_f1':float(f.validation_macro_f1.median()),
                          'median_paired_train_minus_validation':float(f.training_minus_validation_f1.median()),
                          'worst_validation_f1':float(f.validation_macro_f1.min()),'max_validation_fpr':float(f.validation_fpr.max())})
    summary=pd.DataFrame(summaries);summary.to_csv(td/'curve_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for row,name in enumerate(cfg['curve_models']):
        g=summary[summary.model==name].sort_values('fraction')
        for col,detail in enumerate([False,True]):
            ax=axes[row,col]
            ax.plot(g.fraction*100,g.median_training_f1,'o-',label='Training median')
            ax.plot(g.fraction*100,g.median_validation_f1,'s-',label='Inner-device validation median')
            ax.set(title=f'{name.upper()} — '+('detail scale' if detail else 'full scale'),xlabel='Training-pool fraction (%)',ylabel='Macro-F1',xticks=[5,20,50,100])
            if not detail:ax.set_ylim(0,1.02)
            ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(fd/f'learning_curves.{ext}',dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); train_df=tables['training_generalization']
    for name,g in train_df.groupby('model'):
        g=g.sort_values('device_id');ax.plot(g.device_id,g.training_minus_controlled_f1,'o-',label=name.upper())
    ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Held-out device',ylabel='Training minus controlled-test macro-F1',xticks=range(1,10))
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(fd/f'training_test_gaps.{ext}',dpi=300)
    plt.close(fig)
    validation={'status':'passed','validated_utc':datetime.now(timezone.utc).isoformat(),
                'phase':'optional','analysis_status':'exploratory','records':81,'curve_fits':72,
                'independently_checked_metric_objects':checked,'model_replay_max_abs_probability_error':max_replay_error,
                'sampled_distance_max_abs_error':max_distance_error,'protected_core_e2s_raw_unchanged':True,
                'run_metadata_sha256':sources,'script_sha256':sha256_file(Path(__file__)),
                'output_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in list(td.glob('*.csv'))+list(fd.glob('*'))}}
    write_json(MAN/'validation.json',validation)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
