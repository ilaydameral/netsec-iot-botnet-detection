"""Charter E4: saved-prediction counts and explicitly exploratory case profiles."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/runtime_cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.netsec.data import sha256_file, write_json


def main():
    if not (ROOT / "results/run_metadata/initial-core-completion.json").exists():
        raise ValueError("Complete the first pass before descriptive error analysis")
    e0_hash = sha256_file(ROOT / "data/manifests/e0-audit.json")
    confusion, fn_rows, errors, source_hashes = [], [], [], {}
    for name in ["dummy", "lr", "dt", "rf", "xgb"]:
        for d in range(1, 10):
            rid = f"CONFIRMATORY-E2-d{d}-{name}-s42"
            p = ROOT / f"results/run_metadata/{rid}.json"
            r = json.loads(p.read_text())
            if r["status"] != "completed" or r["e0_audit_sha256"] != e0_hash:
                raise ValueError("Incompatible E4 source run")
            pred_path = ROOT / r["predictions"]
            if sha256_file(pred_path) != r["predictions_sha256"]:
                raise ValueError("Changed source predictions")
            source_hashes[str(p.relative_to(ROOT))] = sha256_file(p)
            f = pd.read_parquet(pred_path)
            y, pred = f.binary_label.to_numpy(), f.prediction.to_numpy()
            counts = {"tn": int(((y == 0) & (pred == 0)).sum()), "fp": int(((y == 0) & (pred == 1)).sum()),
                      "fn": int(((y == 1) & (pred == 0)).sum()), "tp": int(((y == 1) & (pred == 1)).sum())}
            m = r["device_metrics"][0]
            if any(counts[k] != m[k] for k in counts):
                raise ValueError("Confusion counts disagree with recorded metrics")
            confusion.append({"model": name, "device_id": d, "run_id": rid, **counts,
                              "macro_f1": m["macro_f1"], "fpr": m["fpr"], "botnet_recall": m["botnet_recall"]})
            for source_class, g in f[f.binary_label == 1].groupby("source_class", sort=True):
                n_fn = int((g.prediction == 0).sum())
                fn_rows.append({"model": name, "device_id": d, "source_class": source_class,
                                "attack_n": len(g), "false_negatives": n_fn, "false_negative_fraction": n_fn / len(g)})
            if name != "dummy":
                e = f[f.binary_label != f.prediction].copy()
                e["model"], e["run_id"], e["device_macro_f1"] = name, rid, m["macro_f1"]
                e["error_type"] = np.where(e.binary_label == 0, "FP", "FN")
                errors.append(e)
    table_dir = ROOT / "results/tables"
    conf = pd.DataFrame(confusion)
    conf.to_csv(table_dir / "lodo_confusion_seed42.csv", index=False)
    pd.DataFrame(fn_rows).to_csv(table_dir / "lodo_false_negative_subtypes_seed42.csv", index=False)
    summary = pd.read_csv(table_dir / "protocol_summary_seed42.csv")
    summary[summary.protocol == "E2"].to_csv(table_dir / "lodo_mean_median_worst_comparison_seed42.csv", index=False)
    all_errors = pd.concat(errors, ignore_index=True)
    ordered = all_errors.sort_values(["device_macro_f1", "device_id", "source_class", "source_row", "row_id"], kind="stable")
    chosen, used = [], set()
    # Illustrative post-test selection: cover model × FP/FN at its worst eligible
    # device, then other device/model groups. Never used to adjust fitting.
    def take(frame):
        candidate = frame[~frame.row_id.isin(used)]
        if len(candidate):
            row = candidate.iloc[0]
            chosen.append(row)
            used.add(row.row_id)
    for name in ["lr", "dt", "rf", "xgb"]:
        for error_type in ["FP", "FN"]:
            take(ordered[(ordered.model == name) & (ordered.error_type == error_type)])
    for _, g in all_errors.sort_values(["device_id", "model", "error_type", "source_class", "source_row"], kind="stable").groupby(["device_id", "model", "error_type"], sort=True):
        if len(chosen) >= 10:
            break
        take(g)
    if len(chosen) < 10 or len(used) < 10:
        raise ValueError("Fewer than ten distinct failure cases available; do not invent examples")
    cases = pd.DataFrame(chosen).reset_index(drop=True)
    cases.insert(0, "case_id", [f"CASE-{i:02d}" for i in range(1, 11)])
    audit = json.loads((ROOT / "data/manifests/e0-audit.json").read_text())
    profiles = []
    for d, group in cases.groupby("device_id"):
        frame = pd.read_parquet(ROOT / f"data/processed/benchmark-device-{d:02d}.parquet")
        profiles.append(frame[frame.row_id.isin(group.row_id)])
    profiles = pd.concat(profiles, ignore_index=True)
    cases = cases.merge(profiles, on="row_id", how="left", validate="one_to_one")
    if not np.isfinite(cases[audit["features"]].to_numpy()).all():
        raise ValueError("Missing/non-finite failure profile")
    cases.to_csv(table_dir / "failure_case_profiles_seed42.csv", index=False)
    display = audit["features"][:3] + [next(c for c in audit["features"] if c.startswith(prefix) and c.endswith("_weight")) for prefix in ["H_", "HH_", "HpHp_"]]
    text = ["# E4 case profiles — exploratory illustrations", "",
            "Ten distinct observations from saved initial LODO errors. Case selection was operationalized after initial results: one available FP/FN per learned model, prioritizing its weakest eligible device and source order, then other device/model/error groups. These are coverage examples, not a random sample or frequency estimate. No model, predictor, threshold or hypothesis was changed.", "",
            "All 115 original feature values, labels, probabilities, row IDs and provenance are preserved in `results/tables/failure_case_profiles_seed42.csv`. The following compact display is not ML feature selection and does not establish why the model made its decision or any packet-level cause.", "",
            "| Case | Model/device | Error | Botnet probability | " + " | ".join(display) + " |",
            "|---|---|---|---:|" + "---:|" * len(display)]
    for _, r in cases.iterrows():
        text.append(f"| {r.case_id} | {r.model}/d{r.device_id} | {r.error_type} | {r.probability_botnet:.8f} | " + " | ".join(f"{r[c]:.6g}" for c in display) + " |")
    (ROOT / "reports/weekly/assignment-03/Failure_Case_Profiles.md").write_text("\n".join(text) + "\n")
    selected = json.loads((table_dir / "selected_models_seed42.json").read_text())["leading_models"]
    for name in selected:
        fig, axes = plt.subplots(3, 3, figsize=(6, 6))
        for d, ax in enumerate(axes.flat, start=1):
            r = conf[(conf.model == name) & (conf.device_id == d)].iloc[0]
            values = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
            ax.imshow(values, cmap="Blues", vmin=0, vmax=30000)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(values[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if values[i, j] > 15000 else "black")
            ax.set_title(f"Device {d}", fontsize=9)
            ax.set_xticks([0, 1], ["Benign", "Botnet"], fontsize=7)
            ax.set_yticks([0, 1], ["Benign", "Botnet"], fontsize=7)
        fig.supxlabel("Predicted class", fontsize=10)
        fig.supylabel("True class", fontsize=10)
        fig.suptitle(f"{name.upper()} — LODO confusion counts, seed 42", fontsize=11)
        fig.tight_layout()
        for ext in ["png", "svg"]:
            fig.savefig(ROOT / f"results/figures/{name}_lodo_confusion_seed42.{ext}", dpi=300)
        plt.close(fig)
    outputs = ["lodo_confusion_seed42.csv", "lodo_false_negative_subtypes_seed42.csv",
               "lodo_mean_median_worst_comparison_seed42.csv", "failure_case_profiles_seed42.csv"]
    write_json(table_dir / "failure_analysis_provenance.json", {
        "status": "completed", "authority": "PROJECT_CHARTER section 8 E4", "seed": 42,
        "e0_audit_sha256": e0_hash, "source_run_sha256": source_hashes,
        "distinct_case_observations": len(used), "case_selection_status": "exploratory",
        "case_interpretation": "illustrative original-feature profiles; no causal or population-frequency claim",
        "outputs_sha256": {str((table_dir / name).relative_to(ROOT)): sha256_file(table_dir / name) for name in outputs},
        "script_sha256": sha256_file(Path(__file__))})
    print("E4 completed: 45 confusion records, all attack-subtype FN denominators, ten distinct feature profiles and selected-model confusion figures.")


if __name__ == "__main__":
    main()
