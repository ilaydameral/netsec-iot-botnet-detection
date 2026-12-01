"""Download the same 27 original files from UCI's working legacy endpoint.

Expected paths/sizes are obtained from the CURRENT official dataset page, not a
third-party mirror. Completed originals are never overwritten. Incomplete
attempts remain separate and cannot satisfy the acquisition gate.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

from scripts.acquire_data import ROOT, safe_member, digest
from src.netsec.data import write_json

PAGE = "https://archive.ics.uci.edu/dataset/442/"
BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/00442/"


def main():
    manifests = ROOT / "data/manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    page = manifests / "uci-source-page.html"
    if not page.exists():
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "60", "--output", str(page), PAGE], check=True)
    files = None
    for block in re.findall(r'<script[^>]*data-sveltekit-fetched[^>]*>(.*?)</script>', page.read_text(), re.S):
        body = json.loads(json.loads(block)["body"])
        for entry in body:
            value = entry.get("result", {}).get("data", {}).get("json", {})
            if isinstance(value, dict) and "filesInfo" in value:
                files = value["filesInfo"]
    if not files or len(files) != 27:
        raise ValueError("Official file inventory changed; review instead of silently guessing")
    write_inventory = {"source": PAGE, "individual_base": BASE,
                       "accessed_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    (manifests / "official-file-list.json").write_text(json.dumps(write_inventory, indent=2) + "\n")
    root = ROOT / "data/raw/extracted"
    root.mkdir(parents=True, exist_ok=True)

    def download(info):
        name = str(safe_member(info["path"]))
        size = int(info["size"])
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + quote(name)
        acquisition_method = "official UCI legacy file endpoint"
        recovered = ROOT / "data/raw/partial-recovered" / name
        if target.exists():
            if target.stat().st_size != size:
                raise ValueError(f"Existing original has incorrect size: {name}")
            if recovered.exists() and digest(recovered) == digest(target):
                acquisition_method = "complete CRC-verified member recovered from interrupted official UCI ZIP"
        else:
            # Reuse only the CRC-verified whole member recovered from the failed ZIP.
            if recovered.exists() and recovered.stat().st_size == size:
                import shutil
                shutil.copyfile(recovered, target)
                acquisition_method = "complete CRC-verified member recovered from interrupted official UCI ZIP"
            else:
                for attempt in range(1, 4):
                    temp = target.with_suffix(target.suffix + f".attempt-{attempt}.part")
                    if temp.exists():
                        # Do not append to a response from a server without Range support.
                        temp = target.with_suffix(target.suffix + f".attempt-{attempt}-{time.time_ns()}.part")
                    command = ["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "30",
                               "--max-time", "3600", "--speed-limit", "1024", "--speed-time", "120", "--output", str(temp), url]
                    print(f"Downloading {name} ({size / 2**20:.1f} MiB), attempt {attempt}", flush=True)
                    done = subprocess.run(command)
                    if done.returncode == 0 and temp.exists() and temp.stat().st_size == size:
                        temp.rename(target)
                        break
                    print(f"Incomplete {name}: curl={done.returncode}, bytes={temp.stat().st_size if temp.exists() else 0}", flush=True)
                else:
                    raise RuntimeError(f"Could not acquire original file: {name}")
        record = {"path": str(target.relative_to(ROOT)), "official_path": name,
                  "url": url, "bytes": size, "sha256": digest(target), "acquisition_method": acquisition_method}
        print(f"Verified file: {name}", flush=True)
        return record

    completed = []
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, info) for info in sorted(files, key=lambda f: int(f["size"]))]
        for future in as_completed(futures):
            try:
                completed.append(future.result())
            except Exception as exc:
                errors.append(str(exc))
            checkpoint = {"source": PAGE, "license": "CC BY 4.0", "complete": len(completed) == 27,
                          "acquired_files": sorted(completed, key=lambda f: f["official_path"]), "errors": errors}
            write_json(manifests / "individual-acquisition-progress.json", checkpoint)
    if errors:
        raise RuntimeError("Incomplete acquisition; completed originals preserved: " + "; ".join(errors))
    for rar in sorted(root.rglob("*.rar")):
        listing = subprocess.check_output(["/usr/bin/tar", "-tf", str(rar)], text=True)
        names = listing.splitlines()
        for name in names:
            safe_member(name)
            if not name.endswith("/") and Path(name).suffix.lower() != ".csv":
                raise ValueError(f"Unexpected RAR content: {name}")
        family_dir = rar.parent / rar.stem
        family_dir.mkdir(exist_ok=True)
        # Original RAR members have bare filenames. Isolate family directories
        # so Mirai scan.csv cannot overwrite Gafgyt scan.csv.
        subprocess.run(["/usr/bin/tar", "-xf", str(rar), "-C", str(family_dir)], check=True)
    csvs = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(root.rglob("*.csv"))]
    record = {"accessed_utc": datetime.now(timezone.utc).isoformat(), "source": PAGE, "license": "CC BY 4.0",
              "method": "27 original files via working official UCI legacy endpoint; current official path/size inventory",
              "complete": True, "original_files": sorted(completed, key=lambda f: f["official_path"]),
              "extracted_files": csvs, "raw_originals_unchanged": all(digest(ROOT / f["path"]) == f["sha256"] for f in completed),
              "external_reference_checksum": None}
    (manifests / "acquisition.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"complete": True, "original_files": len(completed), "csv_files_including_structure_example": len(csvs)}), flush=True)


if __name__ == "__main__":
    main()
