"""Describe the already measured batch; never replace recorded timing results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.netsec.data import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    marker = json.loads((ROOT / "results/run_metadata/all-core-completion.json").read_text())
    rows = []
    for relpath in sorted(marker["run_metadata_sha256"]):
        r = json.loads((ROOT / relpath).read_text())
        p = ROOT / r["predictions"]
        if sha256_file(p) != r["predictions_sha256"]:
            raise ValueError("Changed predictions")
        f = pd.read_parquet(p, columns=["binary_label"])
        replay = f.iloc[np.arange(10000) % len(f)]
        rows.append({"run_id": r["run_id"], "model": r["model"], "protocol": r["protocol"],
                     "fold": r["fold"], "seed": r["seed"], "timed_rows": 10000,
                     "benign_rows": int((replay.binary_label == 0).sum()),
                     "botnet_rows": int((replay.binary_label == 1).sum())})
    target = ROOT / "results/tables/inference_batch_composition.csv"
    pd.DataFrame(rows).to_csv(target, index=False)
    write_json(ROOT / "results/tables/inference_batch_audit.json", {
        "status": "completed", "runs": len(rows), "composition_sha256": sha256_file(target),
        "scope": "post-test audit of the pre-existing deterministic first-10000-row warmed batch; no timing rerun or rule change",
        "limitation": "LODO timed batches contain benign rows only because source order puts benign first. Costs are batch-specific, not representative mixed-traffic or feature-extraction latency.",
        "script_sha256": sha256_file(Path(__file__))})
    print({"audited_batches": len(rows), "lodo_batches_all_benign": all(r["botnet_rows"] == 0 for r in rows if r["protocol"] == "E2")})
