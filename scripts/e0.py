from pathlib import Path
import argparse
import json
import yaml
from src.netsec.data import inventory, build_benchmark, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["inventory", "benchmark"])
    p.add_argument("--approved-source-class", action="store_true")
    p.add_argument("--fallback", action="store_true")
    a = p.parse_args()
    acquisition_path = ROOT / "data/manifests/acquisition.json"
    if not acquisition_path.exists():
        p.error("Complete official acquisition and extraction first; partial data is not E0")
    acquisition = json.loads(acquisition_path.read_text())
    if not acquisition.get("complete") or not acquisition.get("raw_originals_unchanged"):
        p.error("Acquisition is incomplete or original hashes failed")
    if len(acquisition.get("original_files", [])) != 27 or len(acquisition.get("extracted_files", [])) != 90:
        p.error("Expected 27 original files and 89 traffic CSVs plus one schema example; review source inventory")
    for entry in acquisition["original_files"] + acquisition["extracted_files"]:
        if sha256_file(ROOT / entry["path"]) != entry["sha256"]:
            p.error(f"Acquired data changed: {entry['path']}")
    if a.stage == "inventory":
        r = inventory(ROOT / "data/raw/extracted", ROOT / "data/processed/clean")
        write_json(ROOT / "data/manifests/source-inventory.json", r)
        print(json.dumps({k: r[k] for k in ["total_rows", "invalid_rows", "devices"]}, indent=2))
    else:
        if not a.approved_source_class:
            p.error("Review actual provenance and record source-class approval first")
        data_config = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
        if data_config.get("source_class_decision") != "DEC-003" or data_config.get("approval") != "internal-lock":
            p.error("Accepted provenance decision is not recorded")
        if a.fallback:
            p.error("Fallback requires a documented resource-trigger record; not yet enabled")
        r = build_benchmark(ROOT / "data/processed/clean", ROOT / "data/processed", ROOT / "data/manifests", artifact_root=ROOT)
        print(json.dumps({k: r[k] for k in ["benchmark_rows", "cross_device_identical_vectors"]}, indent=2))
