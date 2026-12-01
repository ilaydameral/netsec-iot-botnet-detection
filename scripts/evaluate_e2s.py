"""One optional full-held-out evaluation of an existing seed-42 E2 model."""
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
import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from src.netsec.data import sha256_file, write_json, hash_overlap
from src.netsec.evaluation import binary_metrics
from src.netsec.sensitivity import prepare_population, score_batches, compare_shared

ROOT = Path(__file__).resolve().parents[1]


def evaluate(name, device):
    config = yaml.safe_load((ROOT / "configs/e2s.yaml").read_text())
    if name not in config["models"] or device not in config["held_out_devices"]:
        raise ValueError("Outside approved extension")
    snapshot = json.loads((ROOT / "data/manifests/e2s/source-snapshot.json").read_text())
    for p, h in snapshot["core_sha256"].items():
        if sha256_file(ROOT / p) != h:
            raise ValueError(f"Protected core artifact changed: {p}")
    if device != config["pilot_device"]:
        gate = json.loads((ROOT / "data/manifests/e2s/pilot-gate.json").read_text())
        if gate["status"] != "passed" or gate["config_sha256"] != sha256_file(ROOT / "configs/e2s.yaml"):
            raise ValueError("Device-1 resource/consistency gate not passed")
    rid = f"E2S-d{device}-{name}-s42"
    output = ROOT / f"results/run_metadata/{rid}.json"
    if output.exists():
        raise FileExistsError("Preserve old attempt; never overwrite a run")
    baseline_path = ROOT / f"results/run_metadata/CONFIRMATORY-E2-d{device}-{name}-s42.json"
    base = json.loads(baseline_path.read_text())
    if base["training_devices"] != [d for d in range(1, 10) if d != device] or base["test_devices"] != [device]:
        raise ValueError("Original E2 device isolation failed")
    modelpath = ROOT / base["model_artifact"]
    if sha256_file(modelpath) != base["model_sha256"] or sha256_file(ROOT / base["predictions"]) != base["predictions_sha256"]:
        raise ValueError("Changed original model or predictions")
    started = time.perf_counter()
    proc = psutil.Process()
    ram = psutil.virtual_memory().total
    def check():
        high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if max(high, proc.memory_info().rss) >= config["peak_rss_fraction_stop"] * ram:
            raise MemoryError("Conservative E2-S process-peak RAM stop")
        if time.perf_counter() - started > config["total_wall_limit_seconds"]:
            raise TimeoutError("E2-S worker wall budget exceeded")
    record = {"run_id": rid, "status": "running", "phase": "optional", "analysis_status": "exploratory",
              "protocol": "E2-S", "model": name, "device_id": device, "training_seed": 42,
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
              "python": sys.version, "platform": platform.platform(),
              "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "scipy", "joblib"]},
              "baseline_run": base["run_id"], "baseline_run_sha256": sha256_file(baseline_path),
              "model_artifact": base["model_artifact"], "model_sha256": base["model_sha256"],
              "training_rows": base["training_rows"], "training_devices": base["training_devices"], "test_devices": [device],
              "training_repeated": False, "threshold": 0.5, "threshold_comparison": ">=",
              "e0_audit_sha256": base["e0_audit_sha256"], "config_sha256": sha256_file(ROOT / "configs/e2s.yaml"),
              "split_sha256": base["split_sha256"], "snapshot_sha256": sha256_file(ROOT / "data/manifests/e2s/source-snapshot.json"),
              "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in [Path(__file__), ROOT / "src/netsec/sensitivity.py", ROOT / "src/netsec/evaluation.py"]}}
    write_json(output, record)
    writer = None
    try:
        audit = json.loads((ROOT / "data/manifests/e0-audit.json").read_text())
        meta, population = prepare_population(ROOT, device, audit)
        check()
        model = joblib.load(modelpath)
        if model.n_features_in_ != 115:
            raise ValueError("Frozen model predictor count differs")
        scaler_hash = None
        if name == "lr":
            if model['scale'].n_samples_seen_ != base["training_rows"]:
                raise ValueError("Frozen scaler training population differs")
            scaler_hash = model['scale'].mean_.tobytes()
        p = np.empty(len(meta), dtype=float)
        record.update({"test_rows": len(meta), "population": population, "features": audit["features"],
                       "excluded_metadata": list(meta.columns), "model_size_bytes": modelpath.stat().st_size})
        destination = ROOT / f"results/predictions/{rid}.parquet"
        temporary = destination.with_suffix('.parquet.part')
        destination.parent.mkdir(exist_ok=True, parents=True)
        inference_seconds = 0.0
        for offset, probability, elapsed in score_batches(model, ROOT / f"data/processed/clean/device-{device:02d}.parquet",
                                                         meta, audit["features"], config["batch_rows"], check):
            n = len(probability)
            p[offset:offset+n] = probability
            batch = meta.iloc[offset:offset+n][["row_id", "device_id", "binary_label"]].copy()
            batch["probability_botnet"] = probability
            batch["prediction"] = (probability >= 0.5).astype('int8')
            table = pa.Table.from_pandas(batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression='zstd')
            writer.write_table(table)
            inference_seconds += elapsed
        writer.close(); writer = None
        check()
        controlled = pd.read_parquet(ROOT / base["predictions"])
        record["shared_controlled_consistency"] = compare_shared(meta, p, controlled, config["shared_probability_atol"])
        record["metrics"] = binary_metrics(meta.binary_label.to_numpy(), p)
        record["controlled_metrics"] = base["device_metrics"][0]
        record["attack_fraction"] = float(meta.binary_label.mean())
        training = pd.read_parquet(ROOT / "data/manifests/benchmark.parquet", columns=["device_id", "feature_hash"])
        record["feature_overlap"] = hash_overlap(training.loc[training.device_id != device, 'feature_hash'], meta.feature_hash)
        fn = meta.loc[(meta.binary_label.to_numpy() == 1) & (p < 0.5)]
        record["false_negative_source_counts"] = fn.source_class.value_counts().to_dict()
        record["source_class_counts"] = meta.source_class.value_counts().to_dict()
        if name == 'lr' and model['scale'].mean_.tobytes() != scaler_hash:
            raise ValueError("Frozen scaler mutated")
        if sha256_file(modelpath) != base["model_sha256"]:
            raise ValueError("Model artifact changed")
        temporary.replace(destination)
        record.update({"predictions": str(destination.relative_to(ROOT)), "predictions_sha256": sha256_file(destination),
                       "scoring_seconds": inference_seconds,
                       "timing_scope": "sum of actual predict_proba calls on all eligible classes; excludes loading/selection; not a new replacement for core timing",
                       "status": "completed"})
    except BaseException as exc:
        record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if writer:
            writer.close()
        record.update({"finished_utc": datetime.now(timezone.utc).isoformat(),
                       "total_seconds": time.perf_counter()-started,
                       "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)),
                       "physical_ram_bytes": ram, "memory_scope": "process high-water RSS including population preparation, scoring and metrics"})
        write_json(output, record)
    print(json.dumps({k:record[k] for k in ['run_id','status','test_rows','total_seconds','peak_process_rss_bytes']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--device', required=True, type=int)
    args = p.parse_args()
    evaluate(args.model, args.device)
