"""Bounded driver: first fixed device gate, then remaining authorized folds."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import yaml
from src.netsec.data import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    path = ROOT / 'data/manifests/e2s/source-snapshot.json'
    if path.exists():
        r = json.loads(path.read_text())
    else:
        complete = json.loads((ROOT / 'results/run_metadata/all-core-completion.json').read_text())
        validation = ROOT / 'results/run_metadata/scientific-results-validation.json'
        if complete['status'] != 'completed' or sha256_file(validation) != complete['independent_results_validation_sha256']:
            raise ValueError('Primary completion/validation gate missing')
        files = [ROOT/'EXPERIMENT_PROTOCOL_V1.md', ROOT/'PROJECT_CHARTER.md', ROOT/'uv.lock',
                 ROOT/'data/manifests/e0-audit.json', ROOT/'data/manifests/source-inventory.json',
                 ROOT/'results/run_metadata/all-core-completion.json', validation,
                 ROOT/'reports/weekly/assignment-03/Results_and_Comments.md']
        files += list((ROOT/'configs').glob('*.yaml'))
        files += [ROOT/p for p in ['src/netsec/data.py','src/netsec/models.py','src/netsec/evaluation.py','scripts/run_model.py']]
        files = [p for p in files if p.name != 'e2s.yaml']
        files += list((ROOT/'results/tables').glob('*seed42*'))
        files += [ROOT/p for p in complete['run_metadata_sha256']]
        core = {str(p.relative_to(ROOT)): sha256_file(p) for p in files if p.is_file()}
        model_predictions = {}
        for rel, h in complete['run_metadata_sha256'].items():
            if core[rel] != h:
                raise ValueError('Changed primary run metadata')
            record = json.loads((ROOT/rel).read_text())
            for p in ['src/netsec/data.py','src/netsec/models.py','src/netsec/evaluation.py','scripts/run_model.py']:
                if core[p] != record['code_and_authority_sha256'][p]:
                    raise ValueError('Critical training/metric code differs from protected core')
            for p, h in [(record['predictions'],record['predictions_sha256']), (record['model_artifact'],record['model_sha256'])]:
                model_predictions[p] = h
        acquisition = json.loads((ROOT/'data/manifests/acquisition.json').read_text())
        raw = {f['path']: f['sha256'] for f in acquisition['original_files']+acquisition['extracted_files']}
        r = {'created_utc': datetime.now(timezone.utc).isoformat(), 'core_sha256': core,
             'model_prediction_sha256': model_predictions, 'raw_sha256': raw,
             'e2s_config_sha256': sha256_file(ROOT/'configs/e2s.yaml'),
             'note': 'Extension activation after primary results; no authority/core replacement'}
        for rel,h in {**core,**model_predictions,**raw}.items():
            if sha256_file(ROOT/rel) != h:
                raise ValueError(f'Changed baseline/source: {rel}')
        write_json(path,r)
    for rel,h in r['core_sha256'].items():
        if sha256_file(ROOT/rel) != h:
            raise ValueError(f'Protected core changed: {rel}')
    if sha256_file(ROOT/'configs/e2s.yaml') != r['e2s_config_sha256']:
        raise ValueError('Extension config changed after snapshot')
    return r


def main(stage):
    cfg = yaml.safe_load((ROOT/'configs/e2s.yaml').read_text())
    frozen = snapshot()
    start = time.perf_counter()
    devices = [cfg['pilot_device']] if stage == 'pilot' else cfg['held_out_devices']
    if stage == 'full':
        gate = json.loads((ROOT/'data/manifests/e2s/pilot-gate.json').read_text())
        if gate['status'] != 'passed' or gate['config_sha256'] != frozen['e2s_config_sha256']:
            raise ValueError('Pilot gate not valid')
    limit = cfg['pilot_wall_limit_seconds'] if stage == 'pilot' else cfg['total_wall_limit_seconds']
    results = []
    for device in devices:
        for name in cfg['models']:
            rid = f'E2S-d{device}-{name}-s42'
            path = ROOT/f'results/run_metadata/{rid}.json'
            if not path.exists():
                remaining = limit - (time.perf_counter()-start)
                if remaining <= 0:
                    raise TimeoutError('Invocation budget exhausted; no incomplete cohort will be marked complete')
                try:
                    subprocess.run([sys.executable,'-m','scripts.evaluate_e2s','--model',name,'--device',str(device)],
                                   cwd=ROOT,check=True,timeout=remaining)
                except subprocess.SubprocessError as exc:
                    write_json(ROOT/f'data/manifests/e2s/{stage}-failure.json',{'status':'failed','run_id':rid,'error':str(exc),
                               'note':'Preserve completed/partial runs; no model/config/sample change'})
                    raise
            r = json.loads(path.read_text())
            if r['status'] != 'completed' or r['config_sha256'] != frozen['e2s_config_sha256']:
                raise ValueError(f'Previous incomplete/changed run: {rid}')
            if r['peak_process_rss_bytes'] >= cfg['peak_rss_fraction_stop'] * r['physical_ram_bytes']:
                raise MemoryError('Pilot/full resource peak requires review')
            if sha256_file(ROOT/r['predictions']) != r['predictions_sha256']:
                raise ValueError('Changed sensitivity predictions')
            results.append({'run_id':rid,'metadata_sha256':sha256_file(path),'test_rows':r['test_rows'],
                            'total_seconds':r['total_seconds'],'peak_process_rss_bytes':r['peak_process_rss_bytes']})
    if stage == 'pilot':
        write_json(ROOT/'data/manifests/e2s/pilot-gate.json',{'status':'passed','device_id':cfg['pilot_device'],
                   'config_sha256':frozen['e2s_config_sha256'],'runs':results,'no_performance_dependent_stop':True})
    else:
        if len(results) != 45:
            raise ValueError('All five models and all nine devices are required')
        # Every primary result/model/prediction and every original file remains unchanged.
        for rel,h in {**frozen['core_sha256'],**frozen['model_prediction_sha256'],**frozen['raw_sha256']}.items():
            if sha256_file(ROOT/rel) != h:
                raise ValueError(f'Original artifact changed: {rel}')
        write_json(ROOT/'data/manifests/e2s/completion.json',{'status':'completed','phase':'optional','analysis_status':'exploratory',
                   'config_sha256':frozen['e2s_config_sha256'],'runs':results,'evaluations':45,'new_training_fits':0,
                   'original_core_and_raw_unchanged':True,'source_snapshot_sha256':sha256_file(ROOT/'data/manifests/e2s/source-snapshot.json')})
    print(f'E2-S {stage} completed: {len(results)} evaluations; no refitting.',flush=True)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['pilot','full']);args=p.parse_args()
    main(args.stage)
