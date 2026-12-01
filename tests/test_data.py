from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.netsec.data import (DEVICES, feature_hashes, clean_numeric, representatives,
                             sample_manifest, split_manifests, hash_overlap, provenance,
                             inventory, build_benchmark, META)


def metadata(labels, hashes, classes=None):
    return pd.DataFrame({"row_id": [f"f:{i}" for i in range(len(labels))],
                         "device_id": 1, "source_file": [f"{i:02d}.csv" for i in range(len(labels))],
                         "source_row": 0, "source_class": classes or ["benign" if l == 0 else "mirai/ack" for l in labels],
                         "attack_type": "ack", "botnet_family": "mirai",
                         "binary_label": labels, "feature_hash": hashes})


def test_hash_all_predictors_and_signed_zero():
    x = np.zeros((2, 115))
    x[1, 1] = -0.0
    assert feature_hashes(x)[0] == feature_hashes(x)[1]
    x[1, 114] = 1
    assert feature_hashes(x)[0] != feature_hashes(x)[1]
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        feature_hashes(x)


def test_invalid_value_union_and_counts():
    x, finite, counts = clean_numeric(pd.DataFrame({"a": [1, None, "bad", np.inf], "b": [2, 3, 4, np.nan]}))
    assert finite.tolist() == [True, False, False, False]
    assert counts == {"raw_rows": 4, "valid_rows": 1, "missing_rows": 2,
                      "non_numeric_rows": 1, "infinite_rows": 1, "invalid_rows": 3}


def test_collapse_only_same_source_class_and_quarantine_all_conflicts():
    meta = metadata([1, 1, 1, 0, 1], [b"a", b"a", b"a", b"b", b"b"],
                    ["mirai/ack", "mirai/ack", "gafgyt/udp", "benign", "mirai/ack"])
    kept, audit = representatives(meta)
    assert kept.row_id.tolist() == ["f:0", "f:2"]
    assert audit["within_device_source_class_duplicate_rows"] == 1
    assert audit["conflicting_rows"] == 2
    assert audit["conflicting_feature_vectors"] == 1
    assert audit["finite_rows"] == (audit["within_device_source_class_duplicate_rows"] +
                                     audit["quarantined_representative_rows"] + audit["eligible_rows"])
    assert meta.row_id.tolist() == [f"f:{i}" for i in range(5)]


def test_cross_device_copies_not_collapsed():
    meta = metadata([0, 0], [b"a", b"a"])
    meta.loc[1, "device_id"] = 2
    with pytest.raises(ValueError):
        representatives(meta)


def test_sampling_caps_and_reproducibility():
    meta = metadata([0] * 20 + [1] * 20, [str(i).encode() for i in range(40)])
    first = sample_manifest(meta, 5, 3)
    assert first.source_class.value_counts().to_dict() == {"benign": 5, "mirai/ack": 3}
    pd.testing.assert_frame_equal(first, sample_manifest(meta, 5, 3))
    assert first.row_id.is_unique


def test_split_device_isolation_support_and_overlap():
    rows = []
    for d in range(1, 10):
        for label in [0, 1]:
            for i in range(20):
                rows.append({"row_id": f"{d}:{label}:{i}", "device_id": d,
                             "binary_label": label, "feature_hash": f"{d}:{label}:{i}".encode()})
    meta = pd.DataFrame(rows)
    split, folds = split_manifests(meta)
    assert (split.e1_partition == "test").sum() == 72
    assert len(folds) == 9
    for f in folds:
        assert set(f["training_devices"]).isdisjoint(f["test_devices"])
        assert len(f["training_devices"]) == 8
    assert hash_overlap([b"a", b"b"], [b"b", b"b", b"c"]) == {
        "overlap_unique_vectors": 1, "train_rows_with_overlap": 1, "test_rows_with_overlap": 2}
    with pytest.raises(ValueError):
        split_manifests(meta[meta.device_id != 9])


def test_provenance_rejects_unknowns(tmp_path):
    p = tmp_path / DEVICES[0] / "gafgyt_attacks" / "udp.csv"
    assert provenance(p, tmp_path)["source_class"] == "gafgyt/udp"
    with pytest.raises(ValueError):
        provenance(tmp_path / "mystery" / "benign_traffic.csv", tmp_path)
    with pytest.raises(ValueError):
        provenance(tmp_path / DEVICES[0] / "other" / "udp.csv", tmp_path)


def test_full_synthetic_inventory_benchmark_alignment_and_raw_immutability(tmp_path):
    root = tmp_path / "raw"
    columns = [f"MI_dir_f{i}" for i in range(115)]
    for d, name in enumerate(DEVICES, start=1):
        device = root / name
        (device / "mirai_attacks").mkdir(parents=True)
        for label in [0, 1]:
            # Two devices deliberately contain byte-identical original files.
            x = np.arange(20 * 115, dtype=float).reshape(20, 115) + min(d, 8) * 10000 + label * 1000000
            x[1] = x[0]  # one within-source duplicate per class
            path = device / ("benign_traffic.csv" if label == 0 else "mirai_attacks/ack.csv")
            pd.DataFrame(x, columns=columns).to_csv(path, index=False)
    before = {str(p): p.read_bytes() for p in root.rglob("*.csv")}
    clean = tmp_path / "clean"
    inv = inventory(root, clean, chunksize=7)
    assert inv["total_rows"] == 360
    assert inv["invalid_rows"] == 0
    out, manifests = tmp_path / "processed", tmp_path / "manifests"
    audit = build_benchmark(clean, out, manifests, benign_cap=10, attack_cap=8, artifact_root=tmp_path)
    assert all(not Path(name).is_absolute() for name in audit["checksums"])
    assert audit["benchmark_rows"] == 162
    assert audit["cross_device_identical_vectors"] == 38
    assert audit["overlap_audit"][8]["test_rows_with_overlap"] > 0
    meta = pd.read_parquet(manifests / "benchmark.parquet")
    assert meta.row_id.is_unique
    assert len(pd.read_parquet(manifests / "quarantine.parquet")) == 0
    for d in range(1, 10):
        frame = pd.read_parquet(out / f"benchmark-device-{d:02d}.parquet")
        assert list(frame.columns) == columns + ["row_id"]
        assert not set(META).difference({"row_id"}) & set(frame.columns)
        assert frame.row_id.tolist() == meta.loc[meta.device_id == d, "row_id"].tolist()
    assert before == {str(p): p.read_bytes() for p in root.rglob("*.csv")}
    # Reuse requires the same complete source set, not merely old-file hashes.
    assert inventory(root, clean, chunksize=7)["total_rows"] == 360
    added = root / DEVICES[0] / "mirai_attacks/scan.csv"
    added.write_bytes((root / DEVICES[0] / "mirai_attacks/ack.csv").read_bytes())
    with pytest.raises(ValueError, match="source-file inventory changed"):
        inventory(root, clean, chunksize=7)
