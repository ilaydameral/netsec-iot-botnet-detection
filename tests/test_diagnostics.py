import numpy as np
import pandas as pd
import pytest
from src.netsec.diagnostics import (exact_membership, curve_partition, nested_fraction,
                                    stratified_cap, subgroup_metrics)


def fixture():
    return pd.DataFrame([{'device_id': d, 'binary_label': y, 'row_id': f'{d}-{y}-{j}'}
                         for d in range(1, 10) for y in [0, 1] for j in range(20)])


def test_binary_digest_membership_preserves_trailing_zero_bytes():
    a = b'a' * 31 + b'\0'; b = b'a' * 31 + b'b'
    assert exact_membership([a, b, a], [a]).tolist() == [True, False, True]


def test_curve_has_no_outer_device_and_fractions_are_nested_and_stratified():
    meta = fixture()
    train, validation, vd = curve_partition(meta, 9)
    assert vd == 1 and set(meta.iloc[train].device_id) == set(range(2, 9))
    assert set(meta.iloc[validation].device_id) == {1}
    earlier = set()
    for frac in [.05, .2, .5, 1.]:
        selected = nested_fraction(meta, train, frac, 42)
        assert earlier <= set(selected) <= set(train)
        assert len(meta.iloc[selected].groupby(['device_id', 'binary_label'])) == 14
        earlier = set(selected)
    assert earlier == set(train)


def test_reference_calibration_are_disjoint_with_preserved_strata():
    meta = fixture(); pool = np.arange(len(meta))
    ref = stratified_cap(meta, pool, 90, 42)
    calibration = stratified_cap(meta, np.setdiff1d(pool, ref), 36, 42)
    assert len(ref) == 90 and len(calibration) == 36 and not set(ref) & set(calibration)
    assert len(meta.iloc[ref].groupby(['device_id', 'binary_label'])) == 18
    with pytest.raises(ValueError):
        stratified_cap(meta, pool, 5, 42)


def test_single_class_groups_keep_undefined_metrics_and_actual_rates():
    result = subgroup_metrics([1, 1], [.1, .9])
    assert result['macro_f1'] is None and result['fpr'] is None
    assert result['botnet_recall'] == .5 and result['fn'] == 1
    result = subgroup_metrics([], [])
    assert result['n'] == 0 and result['precision'] is None
