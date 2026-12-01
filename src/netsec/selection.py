"""Implement protocol §9 and DEC-002 without results-dependent criteria."""
from statistics import median
import math


def select_leaders(records):
    candidates = []
    for name in ["lr", "dt", "rf", "xgb"]:
        rows = [r for r in records if r["model"] == name and r["protocol"] == "E2" and r["seed"] == 42]
        if len(rows) != 9 or sorted(r["fold"] for r in rows) != list(range(1, 10)):
            raise ValueError("Exactly nine initial LODO folds per learned model are required")
        scores, fpr, cost = [], [], []
        for r in rows:
            if r["status"] != "completed" or len(r["device_metrics"]) != 1 or r["device_metrics"][0]["device_id"] != r["fold"]:
                raise ValueError("Incomplete or incorrectly paired LODO result")
            d = r["device_metrics"][0]
            scores.append(d["macro_f1"])
            fpr.append(d["fpr"])
            cost.append(r["inference_seconds_per_10000"])
        if not all(math.isfinite(v) for v in scores + fpr + cost):
            raise ValueError("Non-finite selection evidence")
        candidates.append({"model": name, "median_lodo_macro_f1": median(scores),
                           "worst_device_macro_f1": min(scores), "median_lodo_fpr": median(fpr),
                           "median_lodo_inference_seconds_per_10000": median(cost)})
    def key(r):
        return (-r["median_lodo_macro_f1"], -r["worst_device_macro_f1"], r["median_lodo_fpr"],
                r["median_lodo_inference_seconds_per_10000"])
    candidates.sort(key=key)
    if key(candidates[1]) == key(candidates[2]):
        raise ValueError("All four approved criteria tie at the selection boundary; no arbitrary top-two choice")
    return {"leading_models": [r["model"] for r in candidates[:2]], "candidates_in_recommendation_order": candidates,
            "complete_tie_within_selected_pair": key(candidates[0]) == key(candidates[1]),
            "authority": "EXPERIMENT_PROTOCOL_V1 section 9; DEC-002 including pre-result cost clarification",
            "ranking_analysis_unchanged": "RQ2 uses F1-only exact ties, never recommendation tie-breakers"}
