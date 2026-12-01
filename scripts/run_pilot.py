"""Resource pilot: fixed first held-out device; never optimize on test scores."""
import json
import argparse
import subprocess
import sys
from pathlib import Path
from src.netsec.data import write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-label", default=None, help="Explicit new ID for a preserved failed software attempt; no setting changes")
    args = parser.parse_args()
    audit_hash = sha256_file(ROOT / "data/manifests/e0-audit.json")
    results = []
    for name in ["lr", "rf", "xgb"]:
        for protocol in ["E1", "E2"]:
            run_id = f"PILOT-{protocol}{'-d1' if protocol == 'E2' else ''}-{name}-s42"
            path = ROOT / "results/run_metadata" / f"{run_id}.json"
            attempt_label = None
            if path.exists() and json.loads(path.read_text()).get("status") != "completed" and args.retry_label:
                attempt_label = args.retry_label
                run_id += "-" + attempt_label
                path = ROOT / "results/run_metadata" / f"{run_id}.json"
            if not path.exists():
                try:
                    command = [sys.executable, "-m", "scripts.run_model", "--mode", "pilot", "--model", name,
                               "--protocol", protocol, "--fold", "1", "--seed", "42"]
                    if attempt_label:
                        command += ["--attempt-label", attempt_label]
                    subprocess.run(command, cwd=ROOT, check=True, timeout=3660)
                except (subprocess.SubprocessError, TimeoutError) as exc:
                    write_json(ROOT / "data/manifests/pilot-failure.json", {"run_id": run_id, "error": str(exc), "test_results_viewed": False})
                    raise
            result = json.loads(path.read_text())
            if result.get("e0_audit_sha256") != audit_hash:
                raise RuntimeError(f"Pilot record belongs to a different benchmark: {run_id}")
            if result["status"] != "completed" or result.get("resource_warning") or result.get("convergence_warning") or result.get("peak_above_80pct_physical_requires_review"):
                raise RuntimeError(f"Pilot requires review: {run_id}; no automatic configuration/cap change")
            results.append({"run_id": run_id, "training_seconds": result["training_seconds"],
                            "peak_process_rss_bytes": result["peak_process_rss_bytes"]})
    write_json(ROOT / "data/manifests/pilot-gate.json", {"status": "passed", "test_metrics_inspected": False,
               "e0_audit_sha256": sha256_file(ROOT / "data/manifests/e0-audit.json"),
               "held_out_device_selection": "lowest fixed device ID 1, before any performance result", "runs": results})
    print("Six resource-only pilot fits passed; no test performance metrics computed.")
