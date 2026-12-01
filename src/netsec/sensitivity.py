"""Inference-only full-held-out helpers; no fitting or scientific-rule changes."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.netsec.data import META, representatives, sha256_file, write_json


def prepare_population(root, device, audit):
    clean = root / f"data/processed/clean/device-{device:02d}.parquet"
    checkpoint = root / f"data/processed/clean/device-{device:02d}.inventory.json"
    import json
    original = json.loads(checkpoint.read_text())
    clean_hash = sha256_file(clean)
    if original["clean_parquet_sha256"] != clean_hash or original["features"] != audit["features"]:
        raise ValueError("Clean source changed or schema differs")
    inventory = json.loads((root / "data/manifests/source-inventory.json").read_text())
    canonical = {r["source_file"]: r["sha256"] for r in inventory["files"] if r["device_id"] == device}
    if canonical != {r["source_file"]: r["sha256"] for r in original["files"]}:
        raise ValueError("Source provenance checkpoint differs from original E0")
    target = root / f"data/processed/e2s/device-{device:02d}-eligible.parquet"
    marker = root / f"data/manifests/e2s/device-{device:02d}.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["clean_sha256"] != clean_hash or sha256_file(target) != saved["eligible_sha256"]:
            raise ValueError("Changed E2-S population cache")
        meta = pd.read_parquet(target)
    else:
        meta, measured = representatives(pd.read_parquet(clean, columns=list(META)))
        meta = meta.reset_index(drop=True)
        expected = next(d for d in audit["devices"] if d["device_id"] == device)
        for key, value in measured.items():
            if expected[key] != value:
                raise ValueError(f"E0 population accounting mismatch: {key}")
        target.parent.mkdir(parents=True, exist_ok=True)
        meta.to_parquet(target, index=False)
        saved = {"device_id": device, "eligible_rows": len(meta), "clean_sha256": clean_hash,
                 "eligible_path": str(target.relative_to(root)), "eligible_sha256": sha256_file(target),
                 "e0_accounting": measured}
        write_json(marker, saved)
    if not meta.row_id.is_unique or set(meta.device_id) != {device} or set(meta.binary_label) != {0, 1}:
        raise ValueError("Invalid eligible population identity/support")
    expected = next(d for d in audit["devices"] if d["device_id"] == device)
    if len(meta) != expected["eligible_rows"]:
        raise ValueError("Incomplete full-held-out population")
    return meta, saved


def score_batches(model, clean, eligible, features, batch_rows=50000, checkpoint=None):
    """Yield identical original-row order and probabilities from frozen model."""
    allowed = set(eligible.row_id)
    cursor = 0
    for batch in pq.ParquetFile(clean).iter_batches(batch_size=batch_rows, columns=features + ["row_id"]):
        if checkpoint:
            checkpoint()
        frame = batch.to_pandas()
        frame = frame.loc[frame.row_id.isin(allowed)]
        if frame.empty:
            continue
        n = len(frame)
        if frame.row_id.tolist() != eligible.row_id.iloc[cursor:cursor + n].tolist():
            raise ValueError("Eligible/predictor stream row alignment failed")
        x = frame[features].to_numpy(dtype="float64")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite predictors after original E0")
        import time
        start = time.perf_counter()
        probabilities = model.predict_proba(x)[:, list(model.classes_).index(1)]
        elapsed = time.perf_counter() - start
        if probabilities.shape != (n,) or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Invalid frozen-model probabilities")
        yield cursor, probabilities, elapsed
        cursor += n
    if cursor != len(eligible):
        raise ValueError("Predictor stream did not cover every eligible observation")


def compare_shared(eligible, probabilities, controlled, atol=1e-12):
    positions = pd.Index(eligible.row_id).get_indexer(controlled.row_id)
    if (positions < 0).any() or not controlled.row_id.is_unique:
        raise ValueError("Original controlled rows are not a unique subset of full test")
    if not np.array_equal(eligible.binary_label.to_numpy()[positions], controlled.binary_label.to_numpy()):
        raise ValueError("Controlled/full ground truth mismatch")
    actual = probabilities[positions]
    maximum = float(np.max(np.abs(actual - controlled.probability_botnet.to_numpy())))
    mismatches = int(np.count_nonzero((actual >= 0.5).astype(int) != controlled.prediction.to_numpy()))
    if maximum > atol or mismatches:
        raise ValueError(f"Frozen-model shared predictions changed: max_abs={maximum}; labels={mismatches}")
    return {"controlled_rows_recovered": len(positions), "max_probability_abs_difference": maximum,
            "probability_atol": atol, "predicted_label_mismatches": mismatches}
