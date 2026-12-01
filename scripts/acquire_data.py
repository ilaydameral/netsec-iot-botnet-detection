"""Acquire the official UCI archive without executing downloaded content.

The archive and extracted CSV contents are immutable inputs. This command never
replaces an existing completed archive. Partial downloads can be resumed by curl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip"
SOURCE = "https://archive.ics.uci.edu/dataset/442/"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_member(name: str) -> PurePosixPath:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe archive member: {name}")
    return p


def acquire(download: bool, extract: bool, restart: bool = False) -> None:
    raw = ROOT / "data/raw"
    manifests = ROOT / "data/manifests"
    raw.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    archive = raw / "nbaiot-uci-442.zip"
    part = archive.with_suffix(".zip.part")
    if restart and part.exists():
        failed = raw / "failed"
        failed.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        saved = failed / f"nbaiot-uci-442-{stamp}.zip.part"
        part.rename(saved)
        print(f"Preserved incomplete attempt: {saved.relative_to(ROOT)}", flush=True)
    if download and not archive.exists():
        print("Downloading the official UCI archive; partial bytes are not accepted as complete data", flush=True)
        command = [
            "curl", "--fail", "--location", "--retry", "3", "--silent", "--show-error", "--continue-at", "-",
            "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
            "--output", str(part), URL,
        ]
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            (manifests / "acquisition-failure.json").write_text(json.dumps({
                "utc": datetime.now(timezone.utc).isoformat(), "url": URL,
                "curl_exit": exc.returncode, "partial_bytes": part.stat().st_size if part.exists() else 0,
                "complete": False, "note": "No benchmark or model run may use incomplete input",
            }, indent=2) + "\n")
            raise
        with zipfile.ZipFile(part) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f"ZIP CRC failed: {bad}")
        part.rename(archive)
    if not archive.exists():
        raise FileNotFoundError("Run with --download first")
    before = digest(archive)
    extracted = raw / "extracted"
    members = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            safe_member(info.filename)
            members.append({"path": info.filename, "bytes": info.file_size, "crc32": f"{info.CRC:08x}"})
        if extract:
            for info in z.infolist():
                target = extracted / str(safe_member(info.filename))
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target.exists():
                    if target.stat().st_size != info.file_size:
                        raise ValueError(f"Existing extracted file size mismatch: {target}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(target.suffix + ".part")
                with z.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temp.rename(target)
    if extract:
        for rar in sorted(extracted.rglob("*.rar")):
            listing = subprocess.check_output(["/usr/bin/tar", "-tf", str(rar)], text=True)
            for name in listing.splitlines():
                safe_member(name)
            marker = rar.with_suffix(".extracted.json")
            if marker.exists():
                continue
            family_dir = rar.parent / rar.stem
            family_dir.mkdir(exist_ok=True)
            subprocess.run(["/usr/bin/tar", "-xf", str(rar), "-C", str(family_dir)], check=True)
            marker.write_text(json.dumps({"archive_sha256": digest(rar), "members": listing.splitlines()}, indent=2) + "\n")
    files = []
    for path in sorted(extracted.rglob("*")) if extracted.exists() else []:
        if path.is_file() and path.suffix.lower() in {".csv", ".rar"}:
            files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": digest(path)})
    assert digest(archive) == before, "Acquisition unexpectedly modified source archive"
    record = {
        "accessed_utc": datetime.now(timezone.utc).isoformat(), "source": SOURCE,
        "download_url": URL, "license": "CC BY 4.0", "license_verified_at": SOURCE,
        "archive": str(archive.relative_to(ROOT)), "archive_bytes": archive.stat().st_size,
        "archive_sha256": before, "zip_members": members, "extracted_files": files,
        "external_reference_checksum": None,
        "verification": "HTTPS official source; ZIP CRC; locally measured SHA-256; no publisher checksum asserted",
    }
    (manifests / "acquisition.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"archive_bytes": record["archive_bytes"], "archive_sha256": before,
                      "members": len(members), "csv_files": sum(x["path"].endswith(".csv") for x in files)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--restart-download", action="store_true", help="Preserve a failed partial and retry from byte zero when server cannot resume")
    args = parser.parse_args()
    acquire(args.download, args.extract, args.restart_download)
