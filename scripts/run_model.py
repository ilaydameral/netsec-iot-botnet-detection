"""One isolated pilot or locked experiment. Pilot never computes test metrics."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import resource
import re
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning

from src.netsec.data import write_json, sha256_file
from src.netsec.evaluation import binary_metrics
from src.netsec.models import make_model, parameter_metadata

ROOT = Path(__file__).resolve().parents[1]


def run(mode: str, name: str, protocol: str, fold: int, seed: int, attempt_label: str | None = None):
    run_started = time.perf_counter()
    audit_path = ROOT / "data/manifests/e0-audit.json"
    audit = json.loads(audit_path.read_text())
    for filename, expected in {**audit["checksums"], **audit["benchmark_feature_files"]}.items():
        if sha256_file(ROOT / filename) != expected:
            raise ValueError(f"Frozen E0 artifact changed: {filename}")
    inv = json.loads((ROOT / "data/processed/clean/inventory.json").read_text())
    features = audit["features"]
    meta = pd.read_parquet(ROOT / "data/manifests/benchmark.parquet")
    frames = [pd.read_parquet(ROOT / f"data/processed/benchmark-device-{d:02d}.parquet") for d in range(1, 10)]
    frame = pd.concat(frames, ignore_index=True)
    del frames
    if frame.row_id.tolist() != meta.row_id.tolist():
        raise ValueError("Benchmark predictor/metadata alignment failed")
    if len(features) != 115 or list(frame.columns) != features + ["row_id"]:
        raise ValueError("Unexpected predictor allowlist")
    x = frame[features].to_numpy(dtype="float64")
    del frame
    y = meta.binary_label.to_numpy(dtype="int8")
    if protocol == "E1":
        split_path = ROOT / "data/manifests/e1-split.parquet"
        split = pd.read_parquet(split_path)
        if split.row_id.tolist() != meta.row_id.tolist():
            raise ValueError("E1 manifest does not match benchmark rows")
        train = (split.e1_partition == "train").to_numpy()
        test = ~train
    else:
        split_path = ROOT / "data/manifests/e2-folds.json"
        train = (meta.device_id != fold).to_numpy()
        test = ~train
        if set(meta.loc[train, "device_id"]) & set(meta.loc[test, "device_id"]):
            raise ValueError("Held-out device leakage")
    if set(np.unique(y[train])) != {0, 1} or set(np.unique(y[test])) != {0, 1}:
        raise ValueError("Binary class support missing")
    run_id = f"{mode.upper()}-{protocol}{'-d'+str(fold) if protocol == 'E2' else ''}-{name}-s{seed}"
    base_run_id = run_id
    if attempt_label:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", attempt_label):
            raise ValueError("Attempt label must be a simple identifier")
        run_id += "-" + attempt_label
    output = ROOT / "results/run_metadata" / f"{run_id}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a run: {output}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    record = {"run_id": run_id, "status": "running", "mode": mode, "model": name,
              "attempt_label": attempt_label, "supersedes_run_id": base_run_id if attempt_label else None,
              "protocol": protocol, "fold": fold if protocol == "E2" else None, "seed": seed,
              "started_utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit, "git_dirty": dirty,
              "python": sys.version, "platform": platform.platform(),
              "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "scipy", "psutil", "joblib"]},
              "e0_audit_sha256": sha256_file(audit_path), "split_sha256": sha256_file(split_path),
              "benchmark_manifest_sha256": sha256_file(ROOT / "data/manifests/benchmark.parquet"),
              "schema_sha256": inv["schema_sha256"],
              "features": features, "excluded_metadata": [c for c in meta if c not in features],
              "training_devices": sorted(int(d) for d in meta.loc[train, "device_id"].unique()),
              "test_devices": sorted(int(d) for d in meta.loc[test, "device_id"].unique()),
              "training_rows": int(train.sum()), "test_rows": int(test.sum()),
              "model_config_sha256": sha256_file(ROOT / "configs/models.yaml"),
              "analysis_config_sha256": sha256_file(ROOT / "configs/analysis.yaml"),
              "data_config_sha256": sha256_file(ROOT / "configs/data.yaml"),
              "code_and_authority_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
                  sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")) +
                         [ROOT / "uv.lock", ROOT / "EXPERIMENT_PROTOCOL_V1.md", ROOT / "PROJECT_CHARTER.md"])},
              "threshold": 0.5, "threshold_comparison": ">=", "warnings": []}
    write_json(output, record)
    proc = psutil.Process()
    stop = threading.Event()
    memory = {"peak_process_rss_bytes": proc.memory_info().rss, "samples_over_80pct_physical": 0,
              "longest_over_80pct_physical_seconds": 0.0, "physical_ram_bytes": psutil.virtual_memory().total}
    def monitor():
        began = None
        while not stop.wait(0.2):
            rss = proc.memory_info().rss
            memory["peak_process_rss_bytes"] = max(memory["peak_process_rss_bytes"], rss)
            if rss >= 0.8 * memory["physical_ram_bytes"]:
                began = time.perf_counter() if began is None else began
                memory["samples_over_80pct_physical"] += 1
                memory["longest_over_80pct_physical_seconds"] = max(memory["longest_over_80pct_physical_seconds"], time.perf_counter() - began)
            else:
                began = None
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        model = make_model(name, seed)
        record["explicit_model_parameters"] = parameter_metadata(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t = time.perf_counter()
            model.fit(x[train], y[train])
            record["training_seconds"] = time.perf_counter() - t
        record["warnings"] = [str(w.message) for w in caught]
        record["convergence_warning"] = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        xtest = x[test]
        model.predict_proba(xtest[:32])
        replay = xtest[np.arange(10000) % len(xtest)]
        t = time.perf_counter()
        model.predict_proba(replay)
        record["inference_seconds_per_10000"] = time.perf_counter() - t
        record["inference_timing"] = "one warmed predict_proba batch; includes LR scaler; excludes disk load; deterministic replay if test has <10000 rows"
        if mode == "pilot":
            record["test_metrics_inspected"] = False
            record["test_predictions_saved"] = False
        else:
            probabilities = model.predict_proba(xtest)[:, list(model.classes_).index(1)]
            record["overall_metrics"] = binary_metrics(y[test], probabilities)
            record["device_metrics"] = []
            test_meta = meta.loc[test].reset_index(drop=True)
            for d in sorted(test_meta.device_id.unique()):
                mask = (test_meta.device_id == d).to_numpy()
                record["device_metrics"].append({"device_id": int(d), **binary_metrics(y[test][mask], probabilities[mask])})
            predictions = test_meta.copy()
            predictions["probability_botnet"] = probabilities
            predictions["prediction"] = (probabilities >= 0.5).astype("int8")
            predpath = ROOT / "results/predictions" / f"{run_id}.parquet"
            predpath.parent.mkdir(parents=True, exist_ok=True)
            predictions.to_parquet(predpath, index=False)
            record["predictions"] = str(predpath.relative_to(ROOT))
            record["predictions_sha256"] = sha256_file(predpath)
        modelpath = ROOT / "models" / f"{run_id}.joblib"
        modelpath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, modelpath, compress=3)
        record["model_artifact"] = str(modelpath.relative_to(ROOT))
        record["model_size_bytes"] = modelpath.stat().st_size
        record["model_sha256"] = sha256_file(modelpath)
        record["status"] = "completed"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        stop.set()
        watcher.join()
        high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            high_water *= 1024
        memory["peak_process_rss_bytes"] = max(memory["peak_process_rss_bytes"], int(high_water))
        record.update(memory)
        record["memory_measurement"] = "process high-water RSS (getrusage, platform-adjusted bytes) plus 0.2s RSS samples during fit/predict/serialization; no child training processes used"
        record["peak_above_80pct_physical_requires_review"] = memory["peak_process_rss_bytes"] >= 0.8 * memory["physical_ram_bytes"]
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        record["total_run_seconds"] = time.perf_counter() - run_started
        record["resource_warning"] = record["total_run_seconds"] > 3600 or memory["longest_over_80pct_physical_seconds"] >= 5
        write_json(output, record)
    print(json.dumps({k: record.get(k) for k in ["run_id", "status", "training_seconds", "convergence_warning", "resource_warning"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "confirmatory"], required=True)
    p.add_argument("--model", choices=["dummy", "lr", "dt", "rf", "xgb"], required=True)
    p.add_argument("--protocol", choices=["E1", "E2"], required=True)
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attempt-label", default=None)
    a = p.parse_args()
    if a.protocol == "E2" and not 1 <= a.fold <= 9:
        p.error("Fold must be a device 1..9")
    if a.mode == "confirmatory":
        gate_path = ROOT / "data/manifests/pilot-gate.json"
        if not gate_path.exists():
            p.error("Complete and review the resource pilot gate before confirmatory runs")
        gate = json.loads(gate_path.read_text())
        if gate.get("status") != "passed" or gate.get("e0_audit_sha256") != sha256_file(ROOT / "data/manifests/e0-audit.json"):
            p.error("Pilot gate is invalid or does not match the current E0 benchmark")
    run(a.mode, a.model, a.protocol, a.fold, a.seed, a.attempt_label)
