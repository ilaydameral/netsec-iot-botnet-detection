"""Report selected-model seeds separately; never pool seeds into more devices."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/runtime_cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.netsec.data import sha256_file, write_json
from src.netsec.evaluation import paired_summary


def main():
    finished = json.loads((ROOT / "results/run_metadata/confirmatory-repetitions-completion.json").read_text())
    e0 = sha256_file(ROOT / "data/manifests/e0-audit.json")
    selection = ROOT / "results/tables/selected_models_seed42.json"
    if finished["status"] != "completed" or finished["e0_audit_sha256"] != e0 or finished["selection_sha256"] != sha256_file(selection):
        raise ValueError("Repetitions/selection do not match the benchmark")
    e4_path = ROOT / "results/tables/failure_analysis_provenance.json"
    e4 = json.loads(e4_path.read_text())
    if e4["status"] != "completed" or e4["e0_audit_sha256"] != e0 or e4["distinct_case_observations"] < 10:
        raise ValueError("Complete the charter E4 failure analysis before claiming full core completion")
    rows, stats, seed_summaries, sources = [], {}, [], {}
    for name in finished["selected_models"]:
        seeds = [42, 52, 62] if name in finished["stochastic_models_repeated"] else [42]
        for seed in seeds:
            local = []
            for protocol, folds in [("E1", [1]), ("E2", range(1, 10))]:
                for fold in folds:
                    rid = f"CONFIRMATORY-{protocol}{'-d'+str(fold) if protocol == 'E2' else ''}-{name}-s{seed}"
                    p = ROOT / "results/run_metadata" / f"{rid}.json"
                    r = json.loads(p.read_text())
                    if r["status"] != "completed" or r["e0_audit_sha256"] != e0:
                        raise ValueError("Invalid repetition record")
                    if sha256_file(ROOT / r["predictions"]) != r["predictions_sha256"] or sha256_file(ROOT / r["model_artifact"]) != r["model_sha256"]:
                        raise ValueError("Saved model/predictions changed")
                    sources[str(p.relative_to(ROOT))] = sha256_file(p)
                    local.extend({"run_id": rid, "model": name, "seed": seed, "protocol": protocol, **d} for d in r["device_metrics"])
            d = pd.DataFrame(local)
            a = d[d.protocol == "E1"].sort_values("device_id")
            b = d[d.protocol == "E2"].sort_values("device_id")
            if a.device_id.tolist() != list(range(1, 10)) or b.device_id.tolist() != list(range(1, 10)):
                raise ValueError("Incorrect repetition device pairing")
            s = paired_summary(a.macro_f1, b.macro_f1)
            stats[f"{name}-s{seed}"] = s
            seed_summaries.append({"model": name, "seed": seed, "device_n": 9,
                                   "random_median_macro_f1": float(a.macro_f1.median()),
                                   "lodo_median_macro_f1": float(b.macro_f1.median()),
                                   "lodo_worst_device_macro_f1": float(b.macro_f1.min()),
                                   "lodo_median_fpr": float(b.fpr.median()),
                                   "median_paired_gap": s["median_paired_gap"],
                                   "gap_ci95_low": s["ci95_percentile"][0], "gap_ci95_high": s["ci95_percentile"][1]})
            rows.extend(local)
    table_dir = ROOT / "results/tables"
    pd.DataFrame(rows).to_csv(table_dir / "selected_model_repetitions.csv", index=False)
    summary = pd.DataFrame(seed_summaries)
    summary.to_csv(table_dir / "selected_model_seed_summary.csv", index=False)
    write_json(table_dir / "selected_model_seed_statistics.json", stats)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, group in summary.groupby("model", sort=False):
        ax.plot(group.seed, group.lodo_median_macro_f1, marker="o", label=name.upper())
    ax.set(xlabel="Training seed (fixed benchmark/splits)", ylabel="Median LODO macro-F1",
           xticks=[42, 52, 62], ylim=(0, 1.02))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(ROOT / f"results/figures/selected_seed_stability.{ext}", dpi=300)
    plt.close(fig)
    # Verify the complete first pass too; all scientific artifacts remain inspectable.
    for p in sorted((ROOT / "results/run_metadata").glob("CONFIRMATORY-*-s42.json")):
        r = json.loads(p.read_text())
        if sha256_file(ROOT / r["predictions"]) != r["predictions_sha256"] or sha256_file(ROOT / r["model_artifact"]) != r["model_sha256"]:
            raise ValueError("First-pass model/prediction artifact changed")
        sources[str(p.relative_to(ROOT))] = sha256_file(p)
    write_json(ROOT / "results/run_metadata/all-core-completion.json", {
        "status": "completed", "scope": "E0, six successful resource fits, all 50 initial fits, prespecified selected-model training repetitions and E4",
        "e0_audit_sha256": e0, "run_metadata_sha256": sources, "initial_fits": 50,
        "additional_repetition_fits": len(finished["additional_runs"]),
        "selected_models": finished["selected_models"], "device_n": 9,
        "failure_analysis_sha256": sha256_file(e4_path), "failure_case_selection_status": "exploratory",
        "seed_42_primary_results_preserved": True, "seeds_are_not_independent_devices": True,
        "optional_extensions": [], "manuscript_submission_complete": False})
    print("Selected-model seed tables/figure and full core artifact verification completed.")


if __name__ == "__main__":
    main()
