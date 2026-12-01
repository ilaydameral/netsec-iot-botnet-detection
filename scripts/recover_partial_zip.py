"""Recover only complete local ZIP members with verified size and CRC.

This does NOT mark the dataset acquired or satisfy the nine-device E0 gate.
Useful when an official-source archive transfer stops between members.
"""
import json
import struct
import zlib
from pathlib import Path

from scripts.acquire_data import ROOT, safe_member, digest


def recover(path: Path):
    raw = ROOT / "data/raw"
    target_root = raw / "partial-recovered"
    records = []
    with path.open("rb") as f:
        while True:
            header = f.read(30)
            if len(header) != 30 or header[:4] != b"PK\x03\x04":
                break
            _, _, flags, method, _, _, crc, compressed_size, size, namelen, extralen = struct.unpack("<IHHHHHIIIHH", header)
            name = f.read(namelen).decode("utf-8")
            f.read(extralen)
            safe_member(name)
            if flags & 8:
                break  # data-descriptor streaming entries require a different parser
            if name.endswith("/"):
                continue
            compressed = f.read(compressed_size)
            if len(compressed) != compressed_size:
                break
            if method == 8:
                content = zlib.decompress(compressed, -15)
            elif method == 0:
                content = compressed
            else:
                raise ValueError(f"Unsupported ZIP compression {method}")
            if len(content) != size or zlib.crc32(content) != crc:
                raise ValueError(f"Invalid complete member: {name}")
            target = target_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != content:
                raise ValueError("Refusing to overwrite different recovered input")
            if not target.exists():
                target.write_bytes(content)
            records.append({"path": str(target.relative_to(ROOT)), "bytes": size,
                            "sha256": digest(target), "zip_crc32": f"{crc:08x}"})
    manifest = {"source_partial_archive": str(path.relative_to(ROOT)),
                "source_partial_sha256": digest(path), "dataset_complete": False,
                "verification": "Only complete local ZIP members; verified original size and CRC; local SHA-256 recorded",
                "files": records}
    dest = ROOT / "data/manifests/partial-recovery.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    recover(ROOT / "data/raw/nbaiot-uci-442.zip.part")
