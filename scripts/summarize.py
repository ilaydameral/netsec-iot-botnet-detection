"""Generate tables/figures only from a complete, checksum-matched first pass."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/runtime_cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.netsec.data import write_json, sha256_file, DEVICES
from src.netsec.evaluation import paired_summary, ranking_comparison


def summarize():
    complete = ROOT / "results/run_metadata/initial-core-completion.json"
    if not complete.exists():
        raise RuntimeError("All 50 initial fits must complete before the primary summary")
    e0_hash = sha256_file(ROOT / "data/manifests/e0-audit.json")
    records, devices = [], []
    for name in ["dummy", "lr", "dt", "rf", "xgb"]:
        for protocol, folds in [("E1", [1]), ("E2", list(range(1, 10)))]:
            for fold in folds:
                run_id = f"CONFIRMATORY-{protocol}{'-d'+str(fold) if protocol == 'E2' else ''}-{name}-s42"
                path = ROOT / "results/run_metadata" / f"{run_id}.json"
                r = json.loads(path.read_text())
                if r["status"] != "completed" or r["e0_audit_sha256"] != e0_hash:
                    raise ValueError(f"Invalid or incompatible result: {run_id}")
                pred_path = ROOT / r["predictions"]
                if sha256_file(pred_path) != r["predictions_sha256"]:
                    raise ValueError("Predictions changed since run completion")
                records.append(r)
                for row in r["device_metrics"]:
                    devices.append({"run_id": run_id, "model": name, "protocol": protocol,
                                    "seed": 42, **row})
    per_device = pd.DataFrame(devices)
    if len(per_device) != 90:
        raise ValueError("Expected 5 models × 2 protocols × 9 device metrics")
    summaries, gaps, statistical = [], [], {}
    for name in ["dummy", "lr", "dt", "rf", "xgb"]:
        for protocol in ["E1", "E2"]:
            d = per_device[(per_device.model == name) & (per_device.protocol == protocol)].sort_values("device_id")
            if d.device_id.tolist() != list(range(1, 10)):
                raise ValueError("Incorrect device pairing")
            summaries.append({"model": name, "protocol": protocol, "device_n": 9,
                              "median_macro_f1": float(d.macro_f1.median()),
                              "mean_macro_f1": float(d.macro_f1.mean()),
                              "std_macro_f1_ddof1": float(d.macro_f1.std(ddof=1)),
                              "min_macro_f1": float(d.macro_f1.min()), "max_macro_f1": float(d.macro_f1.max()),
                              "median_fpr": float(d.fpr.median()), "median_botnet_recall": float(d.botnet_recall.median()),
                              "median_balanced_accuracy": float(d.balanced_accuracy.median())})
        a = per_device[(per_device.model == name) & (per_device.protocol == "E1")].sort_values("device_id")
        b = per_device[(per_device.model == name) & (per_device.protocol == "E2")].sort_values("device_id")
        statistical[name] = paired_summary(a.macro_f1, b.macro_f1)
        for device, x, y in zip(range(1, 10), a.macro_f1, b.macro_f1):
            gaps.append({"model": name, "device_id": device, "random_macro_f1": x,
                         "lodo_macro_f1": y, "gap": x - y,
                         "h3_practical_threshold_met": bool(name != "dummy" and x - y >= 0.10)})
    summary = pd.DataFrame(summaries)
    learned = summary[summary.model != "dummy"]
    ranks = ranking_comparison(
        learned[learned.protocol == "E1"].set_index("model").median_macro_f1.to_dict(),
        learned[learned.protocol == "E2"].set_index("model").median_macro_f1.to_dict())
    table_dir = ROOT / "results/tables"
    figure_dir = ROOT / "results/figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    per_device.to_csv(table_dir / "device_metrics_seed42.csv", index=False)
    summary.to_csv(table_dir / "protocol_summary_seed42.csv", index=False)
    gap_df = pd.DataFrame(gaps)
    gap_df.to_csv(table_dir / "paired_device_gaps_seed42.csv", index=False)
    cost = pd.DataFrame([{k: r[k] for k in ["run_id", "model", "protocol", "fold", "training_seconds",
                         "inference_seconds_per_10000", "model_size_bytes", "peak_process_rss_bytes"]} for r in records])
    cost.to_csv(table_dir / "computational_cost_seed42.csv", index=False)
    write_json(table_dir / "paired_statistics_seed42.json", statistical)
    write_json(table_dir / "ranking_seed42.json", ranks)
    sns.set_theme(style="whitegrid", font_scale=0.95)
    names = ["lr", "dt", "rf", "xgb"]
    labels = ["Logistic regression", "Decision tree", "Random forest", "XGBoost"]

    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharey=True)
    for ax, name, label in zip(axes.flat, names, labels):
        for protocol, color, offset in [("E1", "#0072B2", -0.06), ("E2", "#D55E00", 0.06)]:
            d = per_device[(per_device.model == name) & (per_device.protocol == protocol)].sort_values("device_id")
            ax.plot(d.device_id, d.macro_f1, marker="o", ms=3.5, color=color, label="Random" if protocol == "E1" else "LODO")
        ax.set(title=label, xlabel="Physical device ID", ylim=(0, 1.02), xticks=range(1, 10))
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylabel("Macro-F1")
    fig.tight_layout()
    fig.savefig(figure_dir / "device_macro_f1_seed42.png", dpi=300)
    fig.savefig(figure_dir / "device_macro_f1_seed42.svg")
    plt.close(fig)

    heat = gap_df.pivot(index="device_id", columns="model", values="gap")[names]
    extent = max(0.10, float(np.abs(heat.to_numpy()).max()))
    fig, ax = plt.subplots(figsize=(6, 5))
    annotations = heat.map(lambda v: f"{v:.5f}" if round(v, 5) else "0.00000")
    sns.heatmap(heat, ax=ax, cmap="RdBu_r", center=0, vmin=-extent, vmax=extent,
                annot=annotations, fmt="", annot_kws={"fontsize": 9},
                cbar_kws={"label": "Random − LODO macro-F1"})
    ax.set(xlabel="Fixed model", ylabel="Held-out physical device ID")
    fig.tight_layout()
    fig.savefig(figure_dir / "paired_gap_heatmap_seed42.png", dpi=300)
    fig.savefig(figure_dir / "paired_gap_heatmap_seed42.svg")
    plt.close(fig)

    med = np.array([statistical[n]["median_paired_gap"] for n in names])
    ci = np.array([statistical[n]["ci95_percentile"] for n in names])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.errorbar(med, range(4), xerr=np.vstack((med - ci[:, 0], ci[:, 1] - med)), fmt="o", color="#0072B2", capsize=3)
    ax.axvline(0, color="black", lw=0.8, linestyle="--")
    ax.set(yticks=range(4), yticklabels=labels, xlabel="Median paired macro-F1 gap (Random − LODO)")
    ax.set_title("95% device-bootstrap percentile intervals; 9 devices", fontsize=10)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figure_dir / "median_gap_ci_seed42.png", dpi=300)
    fig.savefig(figure_dir / "median_gap_ci_seed42.svg")
    plt.close(fig)
    repeat_marker = ROOT / "results/run_metadata/confirmatory-repetitions-completion.json"
    repeat_state = json.loads(repeat_marker.read_text()) if repeat_marker.exists() else {}
    write_json(table_dir / "summary_provenance.json", {"e0_audit_sha256": e0_hash,
               "scope": "initial seed-42 tables only; repetitions reported separately",
               "initial_fits": 50, "selected_model_repetitions_complete": repeat_state.get("status") == "completed" and repeat_state.get("e0_audit_sha256") == e0_hash,
               "device_names": {str(i + 1): d for i, d in enumerate(DEVICES)},
               "ranking": ranks, "note": "Fixed configurations; overlapping LODO training sets; single archival corpus. No device-memorization causal claim."})
    print("Generated tables and three figure families from all 50 verified initial runs.")


if __name__ == "__main__":
    summarize()
