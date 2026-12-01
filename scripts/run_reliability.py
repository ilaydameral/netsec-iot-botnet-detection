"""Isolated optional diagnostic workers and first-device resource gate."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.netsec.data import sha256_file, write_json
from src.netsec.diagnostics import (curve_partition, exact_membership, nested_fraction,
                                    stratified_cap, subgroup_metrics)
from src.netsec.evaluation import binary_metrics
from src.netsec.models import make_model, parameter_metadata

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / 'data/manifests/reliability'
CFG = ROOT / 'configs/reliability.yaml'


def verify(mapping):
    for rel, digest in mapping.items():
        if sha256_file(ROOT / rel) != digest:
            raise ValueError(f'Protected artifact changed: {rel}')


def freeze_inputs():
    path = MAN / 'source-snapshot.json'
    if not path.exists():
        e2s = json.loads((ROOT/'data/manifests/e2s/source-snapshot.json').read_text())
        e0 = json.loads((ROOT/'data/manifests/e0-audit.json').read_text())
        protected = {**e2s['core_sha256'], **e2s['model_prediction_sha256'], **e2s['raw_sha256'],
                     **e0['checksums'], **e0['benchmark_feature_files']}
        ev = json.loads((ROOT/'data/manifests/e2s/validation.json').read_text())
        protected.update(ev['run_metadata_sha256']); protected.update(ev['output_sha256'])
        for rel in ev['run_metadata_sha256']:
            record = json.loads((ROOT/rel).read_text())
            protected[record['predictions']] = record['predictions_sha256']
            protected[record['population']['eligible_path']] = record['population']['eligible_sha256']
        actual = [CFG, ROOT/'src/netsec/diagnostics.py', Path(__file__), ROOT/'scripts/summarize_reliability.py',
                  ROOT/'data/manifests/e2s/validation.json', ROOT/'data/manifests/e2s/completion.json']
        protected.update({str(p.relative_to(ROOT)): sha256_file(p) for p in actual})
        verify(protected)
        write_json(path, {'created_utc': datetime.now(timezone.utc).isoformat(),
                         'phase': 'optional', 'analysis_status': 'exploratory',
                         'protected_sha256': protected, 'config_sha256': sha256_file(CFG)})
    frozen = json.loads(path.read_text())
    if frozen['config_sha256'] != sha256_file(CFG):
        raise ValueError('Diagnostic design changed after source freeze')
    return frozen


def benchmark():
    audit = json.loads((ROOT/'data/manifests/e0-audit.json').read_text())
    verify({**audit['checksums'], **audit['benchmark_feature_files']})
    meta = pd.read_parquet(ROOT/'data/manifests/benchmark.parquet')
    frame = pd.concat([pd.read_parquet(ROOT/f'data/processed/benchmark-device-{d:02d}.parquet')
                       for d in range(1, 10)], ignore_index=True)
    features = audit['features']
    if len(features) != 115 or list(frame.columns) != features + ['row_id']:
        raise ValueError('Predictor allowlist changed')
    if frame.row_id.tolist() != meta.row_id.tolist():
        raise ValueError('Benchmark row alignment changed')
    return frame[features].to_numpy(dtype='float64'), meta, features


def score_save(model, x, indices, meta, path, batch_rows, check):
    p = np.empty(len(indices), dtype=float)
    for offset in range(0, len(indices), batch_rows):
        check()
        batch = indices[offset:offset+batch_rows]
        p[offset:offset+len(batch)] = model.predict_proba(x[batch])[:, list(model.classes_).index(1)]
    output = meta.iloc[indices][['row_id', 'device_id', 'binary_label']].copy()
    output['probability_botnet'] = p
    output['prediction'] = (p >= .5).astype('int8')
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(path, index=False)
    return {'path': str(path.relative_to(ROOT)), 'sha256': sha256_file(path),
            'metrics': binary_metrics(output.binary_label.to_numpy(), p)}


def geometry(x, meta, device, cfg, record, check):
    pool = np.flatnonzero((meta.device_id != device).to_numpy())
    ref = stratified_cap(meta, pool, cfg['geometry_reference_rows'], cfg['seed'])
    cal = stratified_cap(meta, np.setdiff1d(pool, ref), cfg['geometry_calibration_rows'], cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    query = np.sort(np.concatenate([rng.permutation(np.flatnonzero(
        ((meta.device_id == device) & (meta.binary_label == y)).to_numpy()))[:cfg['geometry_query_per_class']]
        for y in [0, 1]]))
    if set(ref) & set(cal) or device in set(meta.iloc[np.r_[ref, cal]].device_id):
        raise ValueError('Diagnostic reference/calibration leaked target device')
    check()
    scaler = StandardScaler().fit(x[pool])
    with threadpool_limits(limits=1):
        nn = NearestNeighbors(n_neighbors=1, algorithm='brute', metric='euclidean', n_jobs=1)
        nn.fit(scaler.transform(x[ref]))
        dc = nn.kneighbors(scaler.transform(x[cal]), return_distance=True)[0][:, 0] / np.sqrt(x.shape[1])
        dq = nn.kneighbors(scaler.transform(x[query]), return_distance=True)[0][:, 0] / np.sqrt(x.shape[1])
    if not np.isfinite(np.r_[dc, dq]).all():
        raise ValueError('Nonfinite diagnostic distances')
    boundaries = np.quantile(dc, cfg['geometry_quantiles'], method='linear')
    bands = np.searchsorted(boundaries, dq, side='right')
    observations = meta.iloc[np.r_[ref, cal, query]][['row_id', 'device_id', 'binary_label']].copy()
    observations['role'] = ['reference']*len(ref) + ['calibration']*len(cal) + ['query']*len(query)
    observations['distance'] = np.r_[np.full(len(ref), np.nan), dc, dq]
    observations['band'] = np.r_[np.full(len(ref)+len(cal), -1), bands]
    group_metrics = []
    for name in cfg['existing_models']:
        source = ROOT/f'results/run_metadata/CONFIRMATORY-E2-d{device}-{name}-s42.json'
        base = json.loads(source.read_text())
        pred = pd.read_parquet(ROOT/base['predictions']).set_index('row_id')
        p = pred.loc[meta.iloc[query].row_id, 'probability_botnet'].to_numpy()
        y = meta.iloc[query].binary_label.to_numpy()
        for band in range(len(boundaries)+1):
            group_metrics.append({'model': name, 'band': band,
                                  **subgroup_metrics(y[bands == band], p[bands == band])})
        observations[f'p_{name}'] = np.r_[np.full(len(ref)+len(cal), np.nan), p]
    out = ROOT/f'data/processed/reliability/REL-GEOMETRY-d{device}-s42.parquet'
    out.parent.mkdir(parents=True, exist_ok=True); observations.to_parquet(out, index=False)
    bundle = ROOT/f'models/reliability/REL-GEOMETRY-d{device}-s42.joblib'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'scale': scaler, 'reference_index': nn}, bundle, compress=3)
    record['geometry'] = {'reference_rows': len(ref), 'calibration_rows': len(cal), 'query_rows': len(query),
                          'scaler_training_rows': len(pool), 'training_devices': sorted(meta.iloc[pool].device_id.unique().tolist()),
                          'calibration_distance_quantiles': boundaries.tolist(),
                          'query_distance_quantiles': np.quantile(dq, [0, .1, .5, .9, 1]).tolist(),
                          'observations': str(out.relative_to(ROOT)), 'observations_sha256': sha256_file(out),
                          'bundle': str(bundle.relative_to(ROOT)), 'bundle_sha256': sha256_file(bundle),
                          'band_metrics': group_metrics,
                          'interpretation': 'Relative training-reference geometry; finite reference distances are upper bounds, not a certificate that close neighbors do not exist.'}
    check()


def existing(x, meta, device, cfg, record, check):
    train = np.flatnonzero((meta.device_id != device).to_numpy())
    marker = json.loads((ROOT/f'data/manifests/e2s/device-{device:02d}.json').read_text())
    full = pd.read_parquet(ROOT/marker['eligible_path'])
    verify({marker['eligible_path']: marker['eligible_sha256']})
    seen = exact_membership(full.feature_hash, meta.iloc[train].feature_hash)
    record['training_devices'] = sorted(meta.iloc[train].device_id.unique().tolist())
    record['source_population'] = marker
    record['exact_overlap'] = {'n': len(full), 'matched_rows': int(seen.sum()),
                               'matched_benign': int(((full.binary_label.to_numpy() == 0) & seen).sum())}
    record['models'] = []
    for name in cfg['existing_models']:
        check()
        path = ROOT/f'results/run_metadata/CONFIRMATORY-E2-d{device}-{name}-s42.json'
        base = json.loads(path.read_text())
        verify({base['model_artifact']: base['model_sha256'], base['predictions']: base['predictions_sha256']})
        model = joblib.load(ROOT/base['model_artifact'])
        trained = score_save(model, x, train, meta,
                             ROOT/f'results/predictions/REL-TRAIN-d{device}-{name}-s42.parquet', cfg['batch_rows'], check)
        source = json.loads((ROOT/f'results/run_metadata/E2S-d{device}-{name}-s42.json').read_text())
        verify({source['predictions']: source['predictions_sha256']})
        p = pd.read_parquet(ROOT/source['predictions'])
        if p.row_id.tolist() != full.row_id.tolist() or not np.array_equal(p.binary_label, full.binary_label):
            raise ValueError('Full prediction population differs')
        if int(seen.sum()) != source['feature_overlap']['test_rows_with_overlap']:
            raise ValueError('Binary digest overlap check disagrees with source')
        groups = [{'group': label, **subgroup_metrics(p.binary_label.to_numpy()[mask],
                                                     p.probability_botnet.to_numpy()[mask])}
                  for label, mask in [('all', np.ones(len(p), dtype=bool)), ('exact_match', seen), ('no_exact_match', ~seen)]]
        verify({base['model_artifact']: base['model_sha256']})
        record['models'].append({'model': name, 'source_run': base['run_id'], 'source_run_sha256': sha256_file(path),
                                 'original_model': base['model_artifact'], 'original_model_sha256': base['model_sha256'],
                                 'training': trained, 'controlled_test': base['device_metrics'][0],
                                 'full_test': source['metrics'], 'full_subgroups': groups,
                                 'source_full_predictions': source['predictions'],
                                 'source_full_predictions_sha256': source['predictions_sha256']})
        del model
    geometry(x, meta, device, cfg, record, check)


def curve(x, meta, device, name, fraction_index, cfg, record, check):
    pool, val, val_device = curve_partition(meta, device)
    frac = cfg['fractions'][fraction_index]
    train = nested_fraction(meta, pool, frac, cfg['seed'])
    if device in set(meta.iloc[np.r_[train, val]].device_id) or set(train) & set(val):
        raise ValueError('Curve outer/inner device isolation failed')
    model = make_model(name, cfg['seed'])
    record.update({'model': name, 'fraction': frac, 'fraction_index': fraction_index,
                   'training_rows': len(train), 'training_pool_rows': len(pool), 'validation_rows': len(val),
                   'training_devices': sorted(meta.iloc[train].device_id.unique().tolist()),
                   'validation_device': val_device, 'excluded_outer_device': device,
                   'model_parameters': parameter_metadata(model)})
    check(); began = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); model.fit(x[train], meta.iloc[train].binary_label.to_numpy())
    record['fit_seconds'] = time.perf_counter() - began
    record['warnings'] = [str(w.message) for w in caught]
    check()
    for role, indices in [('training', train), ('validation', val)]:
        record[role] = score_save(model, x, indices, meta,
                                  ROOT/f"results/predictions/{record['run_id']}-{role}.parquet", cfg['batch_rows'], check)
    path = ROOT/f"models/reliability/{record['run_id']}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True); joblib.dump(model, path, compress=3)
    record.update({'model_artifact': str(path.relative_to(ROOT)), 'model_sha256': sha256_file(path)})


def worker(task, device, name=None, fraction_index=None):
    cfg = yaml.safe_load(CFG.read_text()); frozen = freeze_inputs()
    if device not in cfg['devices'] or (task == 'curve' and (name not in cfg['curve_models'] or fraction_index not in range(4))):
        raise ValueError('Outside approved diagnostic matrix')
    if device != cfg['pilot_device']:
        gate = json.loads((MAN/'pilot-gate.json').read_text())
        if gate['status'] != 'passed' or gate['config_sha256'] != frozen['config_sha256']:
            raise ValueError('First-device gate not passed')
    rid = (f'REL-EXIST-d{device}-s42' if task == 'existing'
           else f'REL-CURVE-d{device}-{name}-f{int(cfg["fractions"][fraction_index]*100):03d}-s42')
    output = ROOT/f'results/run_metadata/{rid}.json'
    if output.exists():
        raise FileExistsError('Preserve old diagnostic attempt')
    start = time.perf_counter(); ram = psutil.virtual_memory().total
    def check():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
        if peak >= cfg['peak_rss_fraction_stop'] * ram:
            raise MemoryError('Diagnostic memory stop')
        if time.perf_counter() - start > cfg['total_wall_seconds']:
            raise TimeoutError('Diagnostic worker wall budget')
    record = {'run_id': rid, 'status': 'running', 'task': task, 'device_id': device,
              'phase': 'optional', 'analysis_status': 'exploratory', 'decision': 'DEC-005',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'seed': cfg['seed'], 'threshold': .5,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'git_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
              'python': sys.version, 'platform': platform.platform(),
              'packages': {p: importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','xgboost','scipy','joblib','pyarrow']},
              'config_sha256': sha256_file(CFG), 'source_snapshot_sha256': sha256_file(MAN/'source-snapshot.json'),
              'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in [Path(__file__), ROOT/'src/netsec/diagnostics.py']}}
    write_json(output, record)
    try:
        verify({p: h for p, h in frozen['protected_sha256'].items() if p in
                ['configs/reliability.yaml', 'src/netsec/diagnostics.py', 'scripts/run_reliability.py']})
        x, meta, features = benchmark()
        record.update({'features': features, 'predictor_count': len(features), 'excluded_metadata': list(meta.columns),
                       'benchmark_sha256': sha256_file(ROOT/'data/manifests/benchmark.parquet')})
        if task == 'existing': existing(x, meta, device, cfg, record, check)
        else: curve(x, meta, device, name, fraction_index, cfg, record, check)
        check(); record['status'] = 'completed'
    except BaseException as exc:
        record.update({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}); raise
    finally:
        record.update({'finished_utc': datetime.now(timezone.utc).isoformat(),
                       'total_seconds': time.perf_counter()-start,
                       'peak_process_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)),
                       'physical_ram_bytes': ram})
        write_json(output, record)
    print(f'{rid}: completed in {record["total_seconds"]:.2f}s', flush=True)


def driver(stage):
    cfg = yaml.safe_load(CFG.read_text()); frozen = freeze_inputs(); verify(frozen['protected_sha256'])
    if stage == 'full':
        gate = json.loads((MAN/'pilot-gate.json').read_text())
        if gate['status'] != 'passed' or gate['config_sha256'] != frozen['config_sha256']:
            raise ValueError('First-device gate required')
    devices = [cfg['pilot_device']] if stage == 'pilot' else cfg['devices']
    began = time.perf_counter(); limit = cfg['pilot_wall_seconds'] if stage == 'pilot' else cfg['total_wall_seconds']
    runs = []
    for d in devices:
        cells = [('existing', None, None)] + [('curve', n, i) for n in cfg['curve_models'] for i in range(4)]
        for task, name, i in cells:
            rid = f'REL-EXIST-d{d}-s42' if task == 'existing' else f'REL-CURVE-d{d}-{name}-f{int(cfg["fractions"][i]*100):03d}-s42'
            path = ROOT/f'results/run_metadata/{rid}.json'
            if not path.exists():
                args = [sys.executable, '-m', 'scripts.run_reliability', 'worker', '--task', task, '--device', str(d)]
                if task == 'curve': args += ['--model', name, '--fraction-index', str(i)]
                remaining = limit - (time.perf_counter()-began)
                try:
                    if remaining <= 0: raise TimeoutError('Diagnostic invocation budget exhausted')
                    subprocess.run(args, cwd=ROOT, check=True, timeout=remaining)
                except (subprocess.SubprocessError, TimeoutError) as exc:
                    write_json(MAN/f'{stage}-failure.json', {'status': 'failed', 'run_id': rid, 'error': str(exc)})
                    raise
            record = json.loads(path.read_text())
            if record['status'] != 'completed' or record['config_sha256'] != frozen['config_sha256']:
                raise ValueError('Incomplete/changed diagnostic attempt')
            if record['peak_process_rss_bytes'] >= cfg['peak_rss_fraction_stop'] * record['physical_ram_bytes']:
                raise MemoryError('Conservative diagnostic resource gate')
            runs.append({'run_id': rid, 'metadata_sha256': sha256_file(path)})
    verify(frozen['protected_sha256'])
    expected = 9 if stage == 'pilot' else 81
    if len(runs) != expected: raise ValueError('Incomplete diagnostic matrix')
    write_json(MAN/('pilot-gate.json' if stage == 'pilot' else 'completion.json'),
               {'status': 'passed' if stage == 'pilot' else 'completed', 'phase': 'optional',
                'analysis_status': 'exploratory', 'config_sha256': frozen['config_sha256'],
                'runs': runs, 'new_learning_curve_fits': 8 if stage == 'pilot' else 72,
                'protected_core_e2s_raw_unchanged': True, 'performance_dependent_stop': False})
    print(f'Reliability {stage}: {len(runs)} completed records', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['pilot', 'full', 'worker'])
    p.add_argument('--task', choices=['existing', 'curve']); p.add_argument('--device', type=int)
    p.add_argument('--model', choices=['rf', 'xgb']); p.add_argument('--fraction-index', type=int)
    a = p.parse_args()
    if a.stage == 'worker': worker(a.task, a.device, a.model, a.fraction_index)
    else: driver(a.stage)
