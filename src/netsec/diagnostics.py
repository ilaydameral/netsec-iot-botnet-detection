"""Sampling and descriptive metrics for optional reliability diagnostics only."""
import numpy as np
import pandas as pd
from src.netsec.evaluation import binary_metrics


def exact_membership(values, reference):
    # SHA digests are binary, not null-terminated NumPy strings.
    reference = set(reference)
    return np.fromiter((value in reference for value in values), dtype=bool, count=len(values))


def curve_partition(meta, outer_device):
    validation_device = outer_device % 9 + 1
    train = np.flatnonzero(~meta.device_id.isin([outer_device, validation_device]).to_numpy())
    validation = np.flatnonzero((meta.device_id == validation_device).to_numpy())
    if outer_device == validation_device or not len(train) or not len(validation):
        raise ValueError('Invalid inner device partition')
    return train, validation, validation_device


def nested_fraction(meta, pool, fraction, seed):
    if not 0 < fraction <= 1 or not len(pool):
        raise ValueError('Invalid training fraction/pool')
    rng = np.random.default_rng(seed)
    selected = []
    subset = meta.iloc[pool][['device_id', 'binary_label']].copy()
    subset['position'] = pool
    for _, group in subset.groupby(['device_id', 'binary_label'], sort=True):
        order = rng.permutation(group.position.to_numpy())
        selected.extend(order[:max(1, int(np.ceil(len(order) * fraction)))])
    return np.sort(np.asarray(selected, dtype=int))


def stratified_cap(meta, pool, cap, seed):
    """Proportional largest-remainder allocation with at least one per stratum."""
    if len(pool) <= cap:
        return np.sort(np.asarray(pool, dtype=int))
    subset = meta.iloc[pool][['device_id', 'binary_label']].copy()
    subset['position'] = pool
    groups = [g.position.to_numpy() for _, g in subset.groupby(['device_id', 'binary_label'], sort=True)]
    if cap < len(groups):
        raise ValueError('Cap cannot preserve each stratum')
    sizes = np.array([len(g) for g in groups])
    ideal = (cap - len(groups)) * (sizes - 1) / (sizes - 1).sum()
    counts = 1 + np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - np.floor(ideal)), kind='stable')
    for i in order[:cap - int(counts.sum())]:
        counts[i] += 1
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(g)[:n] for g, n in zip(groups, counts)]))


def subgroup_metrics(y, probabilities):
    y, p = np.asarray(y), np.asarray(probabilities)
    if set(np.unique(y)) == {0, 1}:
        return {'both_classes': True, **binary_metrics(y, p)}
    pred = p >= .5
    tn = int(((y == 0) & ~pred).sum()); fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum()); tp = int(((y == 1) & pred).sum())
    return {'both_classes': False, 'undefined_reason': 'empty or single-true-class subgroup',
            'n': len(y), 'benign_n': tn + fp, 'botnet_n': tp + fn,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'macro_f1': None, 'balanced_accuracy': None, 'roc_auc': None, 'pr_auc': None,
            'fpr': fp / (tn + fp) if tn + fp else None,
            'botnet_recall': tp / (tp + fn) if tp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'threshold': .5, 'threshold_comparison': '>='}
