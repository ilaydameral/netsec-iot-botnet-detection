import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from src.netsec.evaluation import binary_metrics, paired_summary, ranking_comparison
from src.netsec.models import make_model, parameter_metadata


def test_threshold_equality_and_auc_use_probabilities():
    r = binary_metrics([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9])
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (1, 1, 0, 2)
    assert r["roc_auc"] == 0.875
    assert r["fpr"] == 0.5


def test_no_positive_predictions_reports_undefined_precision():
    r = binary_metrics([0, 1], [0.1, 0.1])
    assert r["precision"] is None
    assert r["precision_defined"] is False
    assert r["macro_f1"] == pytest.approx(1 / 3)


def test_invalid_probabilities_or_class_support_rejected():
    for labels, probs in [([0, 0], [0.1, 0.5]), ([0, 1], [0.5, np.nan]), ([0, 1], [0.5, 1.1])]:
        with pytest.raises(ValueError):
            binary_metrics(labels, probs)


def test_pairing_is_median_of_differences_and_bootstrap_reproducible():
    a = np.array([0.8, 0.9, 0.95, 0.99, 0.7, 0.6, 0.5, 0.4, 0.3])
    b = np.array([0.7, 0.7, 0.8, 0.9, 0.65, 0.6, 0.6, 0.45, 0.3])
    r = paired_summary(a, b)
    assert r["median_paired_gap"] == np.median(a - b)
    assert r == paired_summary(a, b)
    assert r["bootstrap_resamples"] == 10000
    assert paired_summary(np.ones(9), np.ones(9))["wilcoxon"] is None


def test_ranking_ties_not_reversals_and_complete_ties_undefined():
    a = dict(lr=0.8, dt=0.8, rf=0.9, xgb=0.95)
    b = dict(lr=0.7, dt=0.8, rf=0.95, xgb=0.9)
    r = ranking_comparison(a, b)
    assert r["strict_reversals"] == [["rf", "xgb"]]
    assert r["random_ranks"][:2] == [3.5, 3.5]
    assert ranking_comparison(dict.fromkeys(a, 1.0), b)["kendall_tau_b"] is None


def test_locked_models_scaler_and_parameters():
    lr = make_model("lr")
    assert isinstance(lr, Pipeline)
    assert lr["model"].max_iter == 1000
    assert make_model("rf").n_estimators == 300
    assert make_model("dt").min_samples_leaf == 20
    assert make_model("dummy").strategy == "prior"
    assert make_model("xgb").get_params()["n_estimators"] == 500


def test_lr_scaler_fits_only_provided_training_rows():
    model = make_model("lr")
    train = np.array([[0.0], [1.0], [2.0], [3.0]])
    model.fit(train, [0, 0, 1, 1])
    assert model["scale"].mean_[0] == 1.5
    model.predict_proba([[100000.0]])
    assert model["scale"].mean_[0] == 1.5


def test_xgboost_parameter_sentinel_is_recordable_without_changing_model():
    import json
    model = make_model("xgb")
    assert np.isnan(model.get_params()["missing"])
    recorded = parameter_metadata(model)
    assert recorded["missing"] == {"nonfinite_parameter_sentinel": "NaN"}
    json.dumps(recorded, allow_nan=False)
    assert np.isnan(model.get_params()["missing"])
