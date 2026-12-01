from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

DEVICES = (
    "Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor", "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera", "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera", "SimpleHome_XCS7_1003_WHT_Security_Camera",
)
META = ("row_id", "device_id", "source_file", "source_row", "source_class",
        "attack_type", "botnet_family", "binary_label", "feature_hash")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def provenance(path: Path, raw_root: Path) -> dict:
    rel = path.relative_to(raw_root)
    matches = [name for name in DEVICES if name in rel.parts]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely map a device: {rel}")
    device = matches[0]
    if path.name.lower() == "benign_traffic.csv":
        family, subtype, label = "benign", "benign", 0
    else:
        families = [x for x in ("gafgyt", "mirai") if x + "_attacks" in rel.parts]
        if len(families) != 1:
            raise ValueError(f"Cannot map attack family: {rel}")
        family, subtype, label = families[0], path.stem.lower(), 1
        allowed = {"gafgyt": {"combo", "junk", "scan", "tcp", "udp"},
                   "mirai": {"ack", "scan", "syn", "udp", "udpplain"}}
        if subtype not in allowed[family]:
            raise ValueError(f"Unknown attack subtype: {rel}")
    return {"device_id": DEVICES.index(device) + 1, "device_name": device,
            "source_file": rel.as_posix(), "botnet_family": family,
            "attack_type": subtype, "binary_label": label,
            "source_class": "benign" if label == 0 else f"{family}/{subtype}"}


def feature_hashes(values: np.ndarray) -> list[bytes]:
    """SHA-256 of all 115 canonical little-endian float64 values; -0 == +0."""
    x = np.array(values, dtype="<f8", order="C", copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Hash input must be finite")
    x[x == 0] = 0.0
    return [hashlib.sha256(row.tobytes()).digest() for row in x]


def clean_numeric(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    x = numeric.to_numpy(dtype="float64")
    missing = frame.isna().to_numpy()
    coerced = numeric.isna().to_numpy() & ~missing
    infinite = np.isinf(x)
    finite = np.isfinite(x).all(axis=1)
    return x, finite, {"raw_rows": len(frame), "valid_rows": int(finite.sum()),
                       "missing_rows": int(missing.any(axis=1).sum()),
                       "non_numeric_rows": int(coerced.any(axis=1).sum()),
                       "infinite_rows": int(infinite.any(axis=1).sum()),
                       "invalid_rows": int((~finite).sum())}


def representatives(metadata: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Collapse only within device/source class; quarantine within-device conflicts."""
    required = set(META)
    if not required.issubset(metadata):
        raise ValueError(f"Missing metadata: {required - set(metadata)}")
    if metadata.device_id.nunique() != 1:
        raise ValueError("Process one device at a time; cross-device copies must survive")
    labels = metadata.groupby("feature_hash", sort=False).binary_label.nunique()
    conflicts = labels[labels > 1].index
    ordered = metadata.sort_values(["source_file", "source_row"], kind="stable")
    unique = ordered.drop_duplicates(["device_id", "source_class", "feature_hash"], keep="first")
    eligible = unique.loc[~unique.feature_hash.isin(conflicts)].copy()
    return eligible, {
        "finite_rows": len(metadata),
        "unique_device_feature_vectors": int(labels.size),
        "within_device_source_class_duplicate_rows": int(len(metadata) - len(unique)),
        "conflicting_feature_vectors": len(conflicts),
        "conflicting_rows": int(metadata.feature_hash.isin(conflicts).sum()),
        "quarantined_representative_rows": int(len(unique) - len(eligible)),
        "eligible_rows": len(eligible),
    }


def sample_manifest(eligible: pd.DataFrame, benign_cap: int, attack_cap: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    chosen = []
    for source_class, group in eligible.groupby("source_class", sort=True):
        cap = benign_cap if source_class == "benign" else attack_cap
        positions = np.sort(rng.choice(len(group), size=min(cap, len(group)), replace=False))
        chosen.append(group.iloc[positions])
    return pd.concat(chosen, ignore_index=True).sort_values(["source_file", "source_row"], kind="stable").reset_index(drop=True)


def split_manifests(meta: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, list[dict]]:
    expected = set(range(1, 10))
    if set(meta.device_id.unique()) != expected:
        raise ValueError("All nine devices are mandatory")
    counts = meta.groupby(["device_id", "binary_label"]).size()
    if len(counts) != 18 or (counts < 2).any():
        raise ValueError("Both binary classes must support E1 stratification for every device")
    strata = meta.device_id.astype(str) + ":" + meta.binary_label.astype(str)
    train, test = train_test_split(np.arange(len(meta)), test_size=0.2, random_state=seed, stratify=strata)
    split = meta[["row_id", "device_id", "binary_label", "feature_hash"]].copy()
    split["e1_partition"] = "train"
    split.loc[test, "e1_partition"] = "test"
    for indices in (train, test):
        support = meta.iloc[indices].groupby(["device_id", "binary_label"]).size()
        if len(support) != 18 or (support == 0).any():
            raise ValueError("Actual E1 split lacks required device/class support")
    folds = [{"fold": d, "training_devices": sorted(expected - {d}), "test_devices": [d]}
             for d in sorted(expected)]
    return split, folds


def hash_overlap(train_hashes, test_hashes) -> dict:
    train_hashes, test_hashes = list(train_hashes), list(test_hashes)
    common = set(train_hashes) & set(test_hashes)
    return {"overlap_unique_vectors": len(common),
            "train_rows_with_overlap": sum(h in common for h in train_hashes),
            "test_rows_with_overlap": sum(h in common for h in test_hashes)}


def inventory(raw_root: Path, output: Path, chunksize: int = 100000) -> dict:
    """Full finite-value/schema/hash inventory; no sampling or model fitting."""
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in raw_root.rglob("*.csv")
                   if "__MACOSX" not in p.parts and p.name != "demonstrate_structure.csv")
    if not files:
        raise ValueError("No original CSV files found")
    features = list(pd.read_csv(files[0], nrows=0).columns)
    prefixes = ("MI_dir_", "H_", "HH_", "HH_jit_", "HpHp_")
    if len(features) != 115 or len(set(features)) != 115 or not all(c.startswith(prefixes) for c in features):
        raise ValueError("Unexpected original 115-feature schema; manual audit required")
    rows = []
    for d, device_name in enumerate(DEVICES, start=1):
        device_files = [p for p in files if provenance(p, raw_root)["device_id"] == d]
        if not device_files:
            raise ValueError(f"Missing device {device_name}")
        target = output / f"device-{d:02d}.parquet"
        marker = output / f"device-{d:02d}.inventory.json"
        if target.exists() and marker.exists():
            saved = json.loads(marker.read_text())
            if sorted(r["source_file"] for r in saved["files"]) != sorted(p.relative_to(raw_root).as_posix() for p in device_files):
                raise ValueError("Resume source-file inventory changed; do not reuse an incomplete device checkpoint")
            if saved["features"] != features:
                raise ValueError("Resume schema mismatch")
            if saved.get("clean_parquet_sha256") != sha256_file(target):
                raise ValueError("Derived inventory checkpoint changed or predates checksum verification")
            for record in saved["files"]:
                if sha256_file(raw_root / record["source_file"]) != record["sha256"]:
                    raise ValueError("Raw input changed since inventory checkpoint")
            rows.extend(saved["files"])
            print(f"Inventory device {d}/9: verified checkpoint", flush=True)
            continue
        temp = target.with_suffix(".parquet.part")
        writer = None
        device_records = []
        try:
            for path in device_files:
                info = provenance(path, raw_root)
                digest = sha256_file(path)
                totals = {k: 0 for k in ("raw_rows", "valid_rows", "missing_rows", "non_numeric_rows", "infinite_rows", "invalid_rows")}
                source_offset = 0
                for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                    if list(chunk.columns) != features:
                        raise ValueError(f"Schema mismatch: {path}")
                    x, valid, counts = clean_numeric(chunk)
                    for k, n in counts.items():
                        totals[k] += n
                    numbers = np.arange(source_offset, source_offset + len(chunk))[valid]
                    source_offset += len(chunk)
                    if not valid.any():
                        continue
                    clean = pd.DataFrame(x[valid], columns=features)
                    # Identical whole files in different device/source classes
                    # remain different observations under the protocol.
                    identity = f"{d}:{info['source_class']}:{digest}"
                    clean["row_id"] = [f"{identity}:{int(n)}" for n in numbers]
                    for k in ("device_id", "source_file", "source_class", "attack_type", "botnet_family", "binary_label"):
                        clean[k] = info[k]
                    clean["source_row"] = numbers
                    clean["feature_hash"] = feature_hashes(x[valid])
                    table = pa.Table.from_pandas(clean, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                    writer.write_table(table)
                record = {**info, **totals, "sha256": digest, "bytes": path.stat().st_size}
                device_records.append(record)
                print(f"Inventory {info['source_file']}: {totals['raw_rows']} rows", flush=True)
        finally:
            if writer:
                writer.close()
        if writer is None:
            raise ValueError(f"No finite predictors remain for device {d}")
        temp.replace(target)
        write_json(marker, {"features": features, "files": device_records, "clean_parquet_sha256": sha256_file(target)})
        rows.extend(device_records)
    result = {"features": features, "schema_sha256": hashlib.sha256(json.dumps(features).encode()).hexdigest(),
              "feature_hash": "SHA-256 over canonical little-endian float64 vector, signed zero normalized; finite rows only",
              "files": rows, "total_rows": sum(r["raw_rows"] for r in rows),
              "excluded_non_observation_files": ["demonstrate_structure.csv (official feature-header example, not a device traffic file)"],
              "invalid_rows": sum(r["invalid_rows"] for r in rows), "devices": len(DEVICES),
              "source_class": "benign or original botnet family plus attack subtype",
              "source_class_decision": "DEC-003; student approved before benchmark/model results"}
    write_json(output / "inventory.json", result)
    return result


def build_benchmark(clean_root: Path, processed: Path, manifests: Path, benign_cap=30000, attack_cap=3000,
                    artifact_root: Path | None = None) -> dict:
    """Apply the reviewed E0 rules; callers must verify the source-class decision."""
    processed.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    inv = json.loads((clean_root / "inventory.json").read_text())
    def artifact_key(path):
        return str(path.resolve().relative_to(artifact_root.resolve())) if artifact_root else str(path)
    features = inv["features"]
    selected = []
    audits, all_device_hashes, conflicts_saved = [], [], []
    for d in range(1, 10):
        device_path = clean_root / f"device-{d:02d}.parquet"
        metadata = pd.read_parquet(device_path, columns=list(META))
        per_hash = metadata.groupby("feature_hash", sort=False).agg(rows=("row_id", "size"), labels=("binary_label", "nunique")).reset_index()
        per_hash["device_id"] = d
        all_device_hashes.append(per_hash[["feature_hash", "device_id", "rows"]])
        conflict_hashes = per_hash.loc[per_hash.labels > 1, "feature_hash"]
        conflicts_saved.append(metadata.loc[metadata.feature_hash.isin(conflict_hashes)])
        eligible, audit = representatives(metadata)
        sample = sample_manifest(eligible, benign_cap, attack_cap)
        sample["benchmark_device_index"] = np.arange(len(sample))
        selected.append(sample)
        selected_ids = set(sample.row_id)
        target = processed / f"benchmark-device-{d:02d}.parquet"
        writer = None
        try:
            for batch in pq.ParquetFile(device_path).iter_batches(batch_size=50000):
                frame = batch.to_pandas()
                keep = frame.row_id.isin(selected_ids)
                if keep.any():
                    table = pa.Table.from_pandas(frame.loc[keep, features + ["row_id"]], preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(target, table.schema, compression="zstd")
                    writer.write_table(table)
        finally:
            if writer:
                writer.close()
        actual_ids = pd.read_parquet(target, columns=["row_id"]).row_id.tolist()
        if actual_ids != sample.row_id.tolist():
            raise ValueError("Feature and metadata row alignment failed")
        audits.append({"device_id": d, **audit, "benchmark_rows": len(sample),
                       "class_counts": {str(k): int(v) for k, v in sample.binary_label.value_counts().items()},
                       "source_class_counts": sample.source_class.value_counts().to_dict()})
        print(f"Benchmark device {d}/9: {len(sample)} selected", flush=True)
    meta = pd.concat(selected, ignore_index=True)
    if not meta.row_id.is_unique:
        raise ValueError("Source-qualified row identifiers must be globally unique")
    meta["benchmark_index"] = np.arange(len(meta))
    meta.to_parquet(manifests / "benchmark.parquet", index=False)
    pd.concat(conflicts_saved, ignore_index=True).to_parquet(manifests / "quarantine.parquet", index=False)
    global_hashes = pd.concat(all_device_hashes, ignore_index=True)
    global_counts = global_hashes.groupby("feature_hash", sort=False).agg(device_count=("device_id", "nunique"), raw_rows=("rows", "sum"))
    cross = global_counts.loc[global_counts.device_count > 1]
    cross.to_parquet(manifests / "cross-device-feature-hashes.parquet")
    split, folds = split_manifests(meta)
    split.to_parquet(manifests / "e1-split.parquet", index=False)
    write_json(manifests / "e2-folds.json", folds)
    overlaps = [{"protocol": "E1", **hash_overlap(meta.loc[split.e1_partition == "train", "feature_hash"], meta.loc[split.e1_partition == "test", "feature_hash"])}]
    for d in range(1, 10):
        overlaps.append({"protocol": "E2", "held_out_device": d,
                         **hash_overlap(meta.loc[meta.device_id != d, "feature_hash"], meta.loc[meta.device_id == d, "feature_hash"])})
    result = {"seed": 42, "benign_cap": benign_cap, "attack_cap": attack_cap,
              "schema_sha256": inv["schema_sha256"], "features": features,
              "devices": audits, "benchmark_rows": len(meta),
              "cross_device_identical_vectors": len(cross),
              "finite_rows_on_cross_device_vectors": int(cross.raw_rows.sum()),
              "cross_device_identical_vectors_scope": "all finite source rows before within-device quarantine/deduplication/sampling",
              "overlap_audit": overlaps,
              "artifact_paths_relative_to": "project root" if artifact_root else "caller-supplied paths",
              "checksums": {artifact_key(manifests / name): sha256_file(manifests / name) for name in
                            ["benchmark.parquet", "quarantine.parquet", "cross-device-feature-hashes.parquet",
                             "e1-split.parquet", "e2-folds.json"]},
              "benchmark_feature_files": {artifact_key(p): sha256_file(p) for p in sorted(processed.glob("benchmark-device-*.parquet"))}}
    write_json(manifests / "e0-audit.json", result)
    return result
