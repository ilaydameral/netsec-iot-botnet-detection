import json
import zipfile
from pathlib import Path

import pytest
import scripts.recover_partial_zip as recovery
from scripts.acquire_data import safe_member


def test_unsafe_archive_paths_rejected():
    for p in ["../outside.csv", "/absolute.csv", "a/../../outside.csv", "..\\outside.csv"]:
        with pytest.raises(ValueError):
            safe_member(p)


def test_partial_zip_recovery_requires_complete_crc_valid_member(tmp_path, monkeypatch):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    archive = raw / "full.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("Device/first.csv", b"a,b\n1,2\n")
        z.writestr("Device/second.csv", b"x" * 10000)
    part = raw / "partial.zip.part"
    part.write_bytes(archive.read_bytes()[:500])
    monkeypatch.setattr(recovery, "ROOT", tmp_path)
    recovery.recover(part)
    r = json.loads((tmp_path / "data/manifests/partial-recovery.json").read_text())
    assert r["dataset_complete"] is False
    assert len(r["files"]) == 1
    assert (raw / "partial-recovered/Device/first.csv").read_bytes() == b"a,b\n1,2\n"
    assert not (raw / "partial-recovered/Device/second.csv").exists()
