"""Resume the prespecified all-five-model first pass after the pilot gate.

No automatic tuning, cap changes, model selection, or optional extension.
"""
import json
import subprocess
import sys
from pathlib import Path
from src.netsec.data import write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    gate_path = ROOT / "data/manifests/pilot-gate.json"
    if not gate_path.exists():
        raise RuntimeError("Resource pilot has not passed")
    gate = json.loads(gate_path.read_text())
    if gate.get("status") != "passed" or gate.get("e0_audit_sha256") != sha256_file(ROOT / "data/manifests/e0-audit.json"):
        raise RuntimeError("Resource gate does not match current benchmark")
    for name in ["dummy", "lr", "dt", "rf", "xgb"]:
        for protocol, folds in [("E1", [1]), ("E2", list(range(1, 10)))]:
            for fold in folds:
                run_id = f"CONFIRMATORY-{protocol}{'-d'+str(fold) if protocol == 'E2' else ''}-{name}-s42"
                path = ROOT / "results/run_metadata" / f"{run_id}.json"
                if path.exists():
                    existing = json.loads(path.read_text())
                    if existing.get("status") != "completed":
                        raise RuntimeError(f"Review previous failed/incomplete run: {run_id}")
                    if existing["e0_audit_sha256"] != gate["e0_audit_sha256"]:
                        raise RuntimeError("Existing run has a different benchmark; do not mix results")
                    print(f"Verified completed checkpoint: {run_id}", flush=True)
                    continue
                try:
                    subprocess.run([sys.executable, "-m", "scripts.run_model", "--mode", "confirmatory",
                                    "--model", name, "--protocol", protocol, "--fold", str(fold), "--seed", "42"],
                                   cwd=ROOT, check=True, timeout=7200)
                except subprocess.SubprocessError as exc:
                    write_json(ROOT / "results/run_metadata/core-interruption.json", {"run_id": run_id, "error": str(exc),
                               "note": "No automatic protocol change. Preserve completed and failed runs."})
                    raise
    write_json(ROOT / "results/run_metadata/initial-core-completion.json", {
        "status": "completed", "initial_model_fits": 50, "confirmatory_repetitions": "pending selection and execution",
        "e0_audit_sha256": gate["e0_audit_sha256"]})
    print("All 50 initial fits completed. Selected-model repetitions and analysis remain separate.")
