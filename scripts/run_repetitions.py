"""Repeat the preselected leaders; reuse seed 42 and preserve all first-pass runs."""
import json
import subprocess
import sys
from pathlib import Path

from src.netsec.data import sha256_file, write_json
from src.netsec.selection import select_leaders

ROOT = Path(__file__).resolve().parents[1]


def main():
    completion = json.loads((ROOT / "results/run_metadata/initial-core-completion.json").read_text())
    e0_hash = sha256_file(ROOT / "data/manifests/e0-audit.json")
    if completion["status"] != "completed" or completion["e0_audit_sha256"] != e0_hash:
        raise ValueError("Complete matching initial results first")
    records, initial_hashes = [], {}
    for path in sorted((ROOT / "results/run_metadata").glob("CONFIRMATORY-*-s42.json")):
        r = json.loads(path.read_text())
        if r["status"] != "completed" or r["e0_audit_sha256"] != e0_hash:
            raise ValueError("Incompatible initial run")
        if r["model_config_sha256"] != sha256_file(ROOT / "configs/models.yaml"):
            raise ValueError("Model settings changed since initial results")
        if sha256_file(ROOT / r["predictions"]) != r["predictions_sha256"]:
            raise ValueError("Initial predictions changed")
        records.append(r)
        initial_hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    if len(records) != 50:
        raise ValueError("Exactly 50 initial runs required")
    selected = select_leaders(records)
    selected.update({"e0_audit_sha256": e0_hash, "initial_run_sha256": initial_hashes,
                     "seed_42": "reused from initial pass; never counted twice"})
    selection_path = ROOT / "results/tables/selected_models_seed42.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selected:
        raise ValueError("Selection evidence changed; do not silently replace")
    write_json(selection_path, selected)
    print("Locked-rule leading models: " + ", ".join(selected["leading_models"]), flush=True)
    applicable = [n for n in selected["leading_models"] if n in {"dt", "rf", "xgb"}]
    completed = []
    for name in applicable:
        for seed in [52, 62]:
            for protocol, folds in [("E1", [1]), ("E2", range(1, 10))]:
                for fold in folds:
                    rid = f"CONFIRMATORY-{protocol}{'-d'+str(fold) if protocol == 'E2' else ''}-{name}-s{seed}"
                    path = ROOT / "results/run_metadata" / f"{rid}.json"
                    if not path.exists():
                        subprocess.run([sys.executable, "-m", "scripts.run_model", "--mode", "confirmatory",
                                        "--model", name, "--protocol", protocol, "--fold", str(fold), "--seed", str(seed)],
                                       cwd=ROOT, check=True, timeout=7200)
                    r = json.loads(path.read_text())
                    if r["status"] != "completed" or r["e0_audit_sha256"] != e0_hash:
                        raise ValueError("Failed/incompatible repetition; no automatic setting change")
                    if r["model_config_sha256"] != sha256_file(ROOT / "configs/models.yaml"):
                        raise ValueError("Repetition model settings mismatch")
                    if r.get("convergence_warning") or r.get("resource_warning"):
                        raise ValueError("Repetition warning requires review; preserve existing result")
                    completed.append(rid)
    write_json(ROOT / "results/run_metadata/confirmatory-repetitions-completion.json", {
        "status": "completed", "selected_models": selected["leading_models"], "stochastic_models_repeated": applicable,
        "deterministic_models_not_repeated": [n for n in selected["leading_models"] if n not in applicable],
        "seeds": [42, 52, 62], "additional_runs": completed, "initial_seed_42_reused": True,
        "e0_audit_sha256": e0_hash, "selection_sha256": sha256_file(selection_path),
        "determinism_note": "LR uses deterministic lbfgs; random_state is not used by this solver. No synthetic seed variation."})
    print(f"Confirmatory repetitions complete: {len(completed)} additional fits; seed 42 reused.", flush=True)


if __name__ == "__main__":
    main()
