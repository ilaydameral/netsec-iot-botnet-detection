import pytest
from src.netsec.selection import select_leaders


def records(spec):
    return [{"model": model, "protocol": "E2", "seed": 42, "fold": d, "status": "completed",
             "device_metrics": [{"device_id": d, "macro_f1": scores[d - 1], "fpr": fpr}],
             "inference_seconds_per_10000": cost}
            for model, (scores, fpr, cost) in spec.items() for d in range(1, 10)]


def test_selection_uses_median_then_worst_then_fpr_then_approved_cost():
    spec = {"lr": ([0.89] * 9, 0.0, 0.01), "dt": ([0.1] + [0.9] * 8, 0.0, 0.01),
            "rf": ([0.8] + [0.9] * 8, 0.02, 0.02), "xgb": ([0.8] + [0.9] * 8, 0.01, 0.03)}
    assert select_leaders(records(spec))["leading_models"] == ["xgb", "rf"]
    spec["rf"] = (spec["rf"][0], 0.01, 0.02)
    assert select_leaders(records(spec))["leading_models"] == ["rf", "xgb"]


def test_complete_selection_boundary_ties_require_review_and_missing_folds_fail():
    tied = {n: ([0.9] * 9, 0.01, 0.02) for n in ["lr", "dt", "rf", "xgb"]}
    with pytest.raises(ValueError, match="selection boundary"):
        select_leaders(records(tied))
    with pytest.raises(ValueError, match="nine"):
        select_leaders(records(tied)[:-1])
