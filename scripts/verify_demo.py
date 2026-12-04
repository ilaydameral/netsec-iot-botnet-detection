"""Verify local demonstrator delivery without modifying scientific artifacts."""
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from src.netsec.data import sha256_file,write_json
from src.netsec.demonstrator import ROOT,manifest,verify_inputs


def main():
    began=time.perf_counter();m=manifest();input_count=verify_inputs(m)
    original=json.loads((ROOT/'data/manifests/selector-guard/source-snapshot.json').read_text())
    guard=json.loads((ROOT/'data/manifests/selector-guard/validation.json').read_text())
    protected={**original['protected_sha256'],**guard['run_metadata_sha256'],**guard['output_sha256']}
    for rel in guard['run_metadata_sha256']:
        r=json.loads((ROOT/rel).read_text());protected[r['model_artifact']]=r['model_sha256']
        for role in ['training','validation']:protected[r[role]['path']]=r[role]['sha256']
    for rel in ['data/manifests/selector-guard/selection.json','data/manifests/selector-guard/completion.json',
                'data/manifests/selector-guard/validation.json','data/manifests/selector-guard/software-verification.json']:
        protected[rel]=sha256_file(ROOT/rel)
    def verify_originals():
        for rel,h in protected.items():
            if sha256_file(ROOT/rel)!=h:raise ValueError(f'Original research artifact changed: {rel}')
    verify_originals()
    snapshot=ROOT/'results/run_metadata/demo-source-snapshot.json'
    if not snapshot.exists():write_json(snapshot,{'created_utc':datetime.now(timezone.utc).isoformat(),'protected_sha256':protected})
    else:
        old=json.loads(snapshot.read_text())
        for rel,h in old['protected_sha256'].items():
            if sha256_file(ROOT/rel)!=h:raise ValueError('Prior demo source snapshot mismatch')
    tests=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,capture_output=True)
    log=ROOT/'results/run_metadata/demo-tests.txt';log.write_text((tests.stdout+'\n'+tests.stderr).rstrip()+'\n')
    match=re.search(r'(\d+) passed',tests.stdout)
    if tests.returncode or not match:raise RuntimeError('Application tests failed; inspect results/run_metadata/demo-tests.txt')
    if 'skipped' in tests.stdout:raise RuntimeError('Run tests in the separate application environment so UI checks execute')
    compiled=subprocess.run([sys.executable,'-m','compileall','-q','src','scripts','app','tests'],cwd=ROOT,capture_output=True,text=True)
    if compiled.returncode:raise RuntimeError('Syntax compilation failed')
    browser_path=ROOT/'results/run_metadata/demo-browser-verification.json';browser=json.loads(browser_path.read_text())
    if browser['status']!='passed' or browser['page_errors'] or len(browser['checks'])<37:raise ValueError('Complete CSV acceptance verification required')
    if browser.get('test_source_sha256')!=sha256_file(ROOT/'scripts/browser_demo_smoke.cjs'):
        raise ValueError('Browser evidence does not match the current acceptance test')
    for rel,h in browser['screenshots'].items():
        if sha256_file(ROOT/rel)!=h:raise ValueError('Browser evidence changed')
    layout_path=ROOT/'results/run_metadata/demo-layout-verification.json';layout=json.loads(layout_path.read_text())
    if layout['status']!='passed' or layout['page_errors'] or len(layout['checks'])!=20:
        raise ValueError('All five pages require four header-layout checks')
    if layout['app_source_sha256']!=sha256_file(ROOT/'app/streamlit_app.py') or layout['test_source_sha256']!=sha256_file(ROOT/'scripts/browser_layout_check.cjs'):
        raise ValueError('Layout evidence does not match current code')
    for rel,h in layout['screenshots'].items():
        if sha256_file(ROOT/rel)!=h:raise ValueError('Layout evidence changed')
    repro_path=ROOT/'results/run_metadata/clean-analysis-reproduction.json';repro=json.loads(repro_path.read_text())
    if repro['status']!='passed' or repro['records']!=50 or repro['device_metric_objects']!=90 or repro['summary_rows']!=10:
        raise ValueError('Main-table analysis reproduction incomplete')
    if sha256_file(ROOT/repro['output'])!=repro['output_sha256']:raise ValueError('Reproduction output changed')
    if repro['environment']!=sys.prefix:raise ValueError('Verification/reproduction environments differ')
    for p,v in m['inference_packages'].items():
        if importlib.metadata.version(p)!=v:raise ValueError('Inference package mismatch')
    # Confirm the original environment still exposes the recorded model versions.
    core_code='import importlib.metadata,json;print(json.dumps({p:importlib.metadata.version(p) for p in '+repr(list(m['inference_packages']))+'}))'
    core=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/python'),'-B','-c',core_code],text=True,cwd=ROOT))
    if core!=m['inference_packages']:raise ValueError('Original scientific environment versions changed')
    verify_originals();verify_inputs(m)
    paths=list((ROOT/'app').glob('*.py'))+list((ROOT/'app/pages').glob('*.py'))
    paths+=[ROOT/p for p in ['app/artifacts.json','app/MODEL_CARD.md','app/README.md','app/overview.css','app/launch.command',
                           'app/requirements.in','app/core-requirements.txt','app/requirements.lock','.streamlit/config.toml',
                           'src/netsec/demonstrator.py','scripts/build_demo_assets.py','scripts/reproduce_main_table.py',
                           'scripts/browser_demo_smoke.cjs','scripts/browser_layout_check.cjs','scripts/verify_demo.py','tests/test_demonstrator.py','tests/test_demo_ui.py']]
    write_json(ROOT/'results/run_metadata/demo-validation.json',{
        'status':'passed','verified_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Charter M7 local five-page frozen-model demonstrator and clean-environment main-table analysis reproduction; no fresh acquisition/E0/retraining or manuscript submission.',
        'user_authorization':'User explicitly prioritized completing the application before report text on 2026-11-16.',
        'authority':'PROJECT_CHARTER sections 11, 13 and M7/M10; locked experimental method unchanged',
        'python':sys.version,'environment':sys.prefix,'packages':{p:importlib.metadata.version(p) for p in ['streamlit',*m['inference_packages']]},
        'tests_passed':int(match.group(1)),'test_log':str(log.relative_to(ROOT)),'test_log_sha256':sha256_file(log),
        'syntax_compilation':'passed','browser_checks':len(browser['checks']),'browser_evidence_sha256':sha256_file(browser_path),
        'header_layout_checks':len(layout['checks']),'layout_evidence_sha256':sha256_file(layout_path),
        'source_inputs_verified':input_count,'protected_scientific_paths':len(protected),'protected_originals_unchanged':True,
        'scientific_environment_versions_unchanged':True,'new_scientific_training_runs':0,'local_server':'http://127.0.0.1:8501',
        'reproduction_evidence_sha256':sha256_file(repro_path),'main_table_max_absolute_error':repro['maximum_absolute_error'],
        'code_and_delivery_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in paths},
        'total_seconds':time.perf_counter()-began})
    print(f'Demo verified: {match.group(1)} tests, {len(browser["checks"])} browser checks, {len(protected)} unchanged research artifacts; clean table max error {repro["maximum_absolute_error"]:.3g}.')


if __name__=='__main__':main()
