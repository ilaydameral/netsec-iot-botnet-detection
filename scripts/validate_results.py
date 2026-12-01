"""Independently rederive saved metrics and verify data/model/split provenance."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from src.netsec.data import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def assert_metrics(frame, metric):
    y, pred, p = frame.binary_label.to_numpy(), frame.prediction.to_numpy(), frame.probability_botnet.to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert np.array_equal(pred, (p >= 0.5).astype(int))
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    assert tn + fp > 0 and tp + fn > 0
    precision, recall, _ = precision_recall_curve(y, p)
    expected = {"macro_f1": (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2,
                "balanced_accuracy": (tn / (tn + fp) + tp / (tp + fn)) / 2,
                "fpr": fp / (fp + tn), "botnet_recall": tp / (tp + fn),
                "roc_auc": roc_auc_score(y, p), "pr_auc": -np.trapezoid(precision, recall)}
    for key, value in expected.items():
        assert np.isclose(metric[key], value, rtol=0, atol=1e-12), key
    for key, value in {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": len(y)}.items():
        assert metric[key] == value, key
    if tp + fp:
        assert np.isclose(metric["precision"], tp / (tp + fp), rtol=0, atol=1e-12)
    else:
        assert metric["precision"] is None and not metric["precision_defined"]


def main():
    marker_path = ROOT / "results/run_metadata/all-core-completion.json"
    marker = json.loads(marker_path.read_text())
    e0_path = ROOT / "data/manifests/e0-audit.json"
    e0 = json.loads(e0_path.read_text()); e0_hash = sha256_file(e0_path)
    assert marker["status"] == "completed" and marker["e0_audit_sha256"] == e0_hash
    for p, expected in {**e0["checksums"], **e0["benchmark_feature_files"]}.items():
        assert sha256_file(ROOT / p) == expected
    acquisition = json.loads((ROOT / "data/manifests/acquisition.json").read_text())
    raw_paths = {}
    for entry in acquisition["original_files"] + acquisition["extracted_files"]:
        assert entry["path"] not in raw_paths or raw_paths[entry["path"]] == entry["sha256"]
        raw_paths[entry["path"]] = entry["sha256"]
    for p, expected in raw_paths.items():
        assert sha256_file(ROOT / p) == expected, p
    meta = pd.read_parquet(ROOT / "data/manifests/benchmark.parquet")
    lookup = meta.set_index("row_id", verify_integrity=True)
    split = pd.read_parquet(ROOT / "data/manifests/e1-split.parquet")
    random_test_ids = set(split.loc[split.e1_partition == "test", "row_id"])
    x = pd.concat([pd.read_parquet(ROOT / f"data/processed/benchmark-device-{d:02d}.parquet") for d in range(1, 10)], ignore_index=True)
    assert x.row_id.tolist() == meta.row_id.tolist()
    assert list(x.columns) == e0["features"] + ["row_id"]
    values = x[e0["features"]].to_numpy(); del x
    source_hashes, scalers_checked, metric_blocks = {}, 0, 0
    initial_device_scores = {}
    import yaml
    settings = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    for relpath, expected_hash in marker["run_metadata_sha256"].items():
        path = ROOT / relpath
        assert sha256_file(path) == expected_hash
        r = json.loads(path.read_text())
        assert r["status"] == "completed" and r["e0_audit_sha256"] == e0_hash
        assert not r["convergence_warning"] and not r["resource_warning"]
        for filename, expected in [(r["predictions"], r["predictions_sha256"]), (r["model_artifact"], r["model_sha256"])]:
            assert sha256_file(ROOT / filename) == expected
        assert (ROOT / r["model_artifact"]).stat().st_size == r["model_size_bytes"]
        for cfg, key in [("models", "model_config_sha256"), ("analysis", "analysis_config_sha256"), ("data", "data_config_sha256")]:
            assert sha256_file(ROOT / f"configs/{cfg}.yaml") == r[key]
        params = r["explicit_model_parameters"]
        for name, value in settings[r["model"]].items():
            assert params[("model__" if r["model"] == "lr" else "") + name] == value
        if r["model"] != "dummy":
            assert params["model__random_state" if r["model"] == "lr" else "random_state"] == r["seed"]
        f = pd.read_parquet(ROOT / r["predictions"])
        assert f.row_id.is_unique
        ground = lookup.loc[f.row_id]
        assert np.array_equal(ground.binary_label.to_numpy(), f.binary_label.to_numpy())
        assert np.array_equal(ground.device_id.to_numpy(), f.device_id.to_numpy())
        if r["protocol"] == "E1":
            assert set(f.row_id) == random_test_ids
            train_mask = (split.e1_partition == "train").to_numpy()
            assert r["training_devices"] == r["test_devices"] == list(range(1, 10))
        else:
            assert set(f.row_id) == set(meta.loc[meta.device_id == r["fold"], "row_id"])
            train_mask = (meta.device_id != r["fold"]).to_numpy()
            assert r["test_devices"] == [r["fold"]]
            assert r["training_devices"] == [d for d in range(1, 10) if d != r["fold"]]
        assert int(train_mask.sum()) == r["training_rows"] and len(f) == r["test_rows"]
        assert_metrics(f, r["overall_metrics"]); metric_blocks += 1
        for m in r["device_metrics"]:
            g = f[f.device_id == m["device_id"]]
            assert_metrics(g, m); metric_blocks += 1
            if r["seed"] == 42:
                initial_device_scores[(r["model"], r["protocol"], m["device_id"])] = m["macro_f1"]
        if r["model"] == "lr":
            model = joblib.load(ROOT / r["model_artifact"])
            assert model["scale"].n_samples_seen_ == r["training_rows"]
            np.testing.assert_allclose(model["scale"].mean_, values[train_mask].mean(axis=0), rtol=1e-10, atol=1e-12)
            scalers_checked += 1
        source_hashes[relpath] = expected_hash
    paired = json.loads((ROOT / "results/tables/paired_statistics_seed42.json").read_text())
    for name in ["dummy", "lr", "dt", "rf", "xgb"]:
        gaps = np.array([initial_device_scores[(name, "E1", d)] - initial_device_scores[(name, "E2", d)] for d in range(1, 10)])
        assert paired[name]["median_paired_gap"] == float(np.median(gaps))
        samples = np.random.default_rng(42).integers(0, 9, size=(10000, 9))
        ci = np.quantile(np.median(gaps[samples], axis=1), [0.025, 0.975], method="linear")
        np.testing.assert_array_equal(ci, paired[name]["ci95_percentile"])
    result = {"status": "passed", "e0_audit_sha256": e0_hash, "verified_raw_paths": len(raw_paths),
              "verified_runs": len(source_hashes), "metric_blocks_rederived": metric_blocks,
              "actual_training_only_scalers_checked": scalers_checked, "run_metadata_sha256": source_hashes,
              "checks": ["raw/model/prediction/config hashes", "test support and source labels", "fixed splits across seeds",
                         "threshold and all confusion/performance metrics", "actual LR training-only means", "paired medians/device bootstrap"],
              "clean_environment_reproduction": "not performed", "script_sha256": sha256_file(Path(__file__))}
    target = ROOT / "results/run_metadata/scientific-results-validation.json"
    write_json(target, result)
    marker["independent_results_validation_sha256"] = sha256_file(target)
    write_json(marker_path, marker)
    print(json.dumps({k: result[k] for k in ["status", "verified_raw_paths", "verified_runs", "metric_blocks_rederived", "actual_training_only_scalers_checked"]}))


if __name__ == "__main__":
    main()
