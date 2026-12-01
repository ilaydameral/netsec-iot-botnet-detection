# Experiment Protocol v1 - IoT Botnet Detection

**Status:** LOCKED BEFORE MODEL RESULTS  
**Project:** Beyond Random Splits: A Device-Disjoint Re-evaluation of Machine Learning Models for IoT Botnet Detection  
**Primary dataset:** N-BaIoT  
**Primary task:** Binary classification (`benign=0`, `botnet=1`)

This document is the short experimental contract. The broader motivation, architecture, interface, risks, and extension backlog remain in `PROJECT_CHARTER.md`.

## 1. Research question and interpretation boundary

**RQ1:** How much does random row-wise evaluation differ from leave-one-device-out evaluation for common IoT botnet classifiers?

**RQ2:** Does the evaluation protocol change the apparent ranking of the models?

The study evaluates **unseen-device generalization**, not unseen-attack or zero-day detection. Mirai or Bashlite/Gafgyt patterns in a held-out device may already exist in training devices.

The study may show that random row-wise evaluation produces more optimistic estimates. A gap may be influenced by device-specific, environment-specific, capture/session-dependent, temporally related, or rolling-window-dependent characteristics. The study will not claim that device-identity memorization is the only proven cause unless a separate experiment directly establishes that claim.

N-BaIoT class proportions come from a controlled laboratory dataset. Neither the curated benchmark nor complete device files will be described as real-world attack prevalence.

## 2. Hypotheses

- **H1:** For the same model and device, random-split macro-F1 will be higher than leave-one-device-out macro-F1. The primary effect is the median paired device-level gap.
- **H2:** At least one pairwise model ranking will reverse between random and leave-one-device-out evaluation. Kendall rank correlation will also be reported.
- **H3:** At least one non-dummy model will exhibit a **practically meaningful degradation of at least 0.10 macro-F1** on at least one held-out device relative to that device's random-split result.

The `0.10` threshold represents practical importance, not statistical significance. Unsupported hypotheses remain part of the final report.

## 3. Data-quality rules

The raw files remain unchanged. The audit records:

- file, device, botnet-family, attack-subtype, and binary-label counts;
- missing, non-numeric, infinite, and non-finite values;
- exact duplicate feature vectors;
- identical feature vectors with conflicting binary labels;
- device/label/subtype distribution;
- feature-hash overlap between every final train and test partition.

Duplicate handling is finalized during E0, before any model performance is inspected:

1. Exact copies within the same device, source class, and feature vector are collapsed to one deterministic representative for the controlled benchmark.
2. Identical feature vectors with conflicting binary labels within the same device are quarantined from modeling and reported.
3. Identical feature vectors occurring across different devices are not silently treated as the same observation; their counts and cross-split overlap are reported separately.
4. Removing exact duplicates does not justify claiming that temporal, session, or rolling-window dependence has been eliminated.

If E0 reveals that these rules produce an invalid benchmark, one data-only amendment may be made before E1/E2 results are viewed. The amendment and reason must be logged.

## 4. Controlled primary benchmark

After the data-quality rules:

- retain at most `30,000` benign rows per device;
- retain at most `3,000` rows per available attack subtype per device;
- sample with seed `42`;
- save selected row identifiers, source provenance, feature hashes, and a benchmark checksum;
- store predictors separately from `device_id`, `source_file`, `attack_type`, `botnet_family`, and `binary_label` metadata.

The approximate maximum size is 540,000 rows. If feasibility testing shows a single fold exceeds 60 minutes or sustained memory approaches 80% of available RAM, the only preregistered fallback is:

- at most `10,000` benign rows per device;
- at most `1,000` rows per attack subtype per device.

This fallback may be activated for resource reasons only, before confirmatory model results are inspected.

## 5. Evaluation protocols

### E1 - Random row-wise evaluation

- Use the controlled primary benchmark.
- Create one deterministic `80/20` train/test split with seed `42`.
- Stratify jointly by device and binary label where group counts permit.
- The same devices may occur in both partitions.
- Report overall metrics and metrics for each device's rows in the random test partition.
- Audit and report exact feature-hash overlap across the partitions.

E1 intentionally represents the easier conventional evaluation condition. Its results will not be interpreted as performance on a new device.

### E2 - Leave-one-device-out evaluation

- Use the same controlled benchmark as E1.
- Create nine outer folds.
- In each fold, train on eight devices and test on the ninth.
- A held-out device cannot contribute to preprocessing fitting, feature selection, threshold selection, or model configuration.
- Report all nine device results individually.

### E2-S - Optional full-held-out sensitivity evaluation

After E1 and E2 are locked, a sensitivity analysis may train on the same controlled eight-device training benchmark and evaluate on all eligible records from the held-out device after the same data-quality rules.

This analysis is labeled **full available held-out-device evaluation**. It tests sensitivity to the controlled sampling decision. It is not described as real-world prevalence. Failure to complete E2-S does not make the core study incomplete.

### Session-aware evaluation

A session/capture-aware intermediate protocol is not part of v1. It may be added only if E0 identifies trustworthy session/capture metadata. Row order alone is insufficient evidence of session identity.

## 6. Models and locked configurations

The mandatory model families are:

- `DummyClassifier(strategy="prior")`
- Logistic Regression: `C=1.0`, `solver="lbfgs"`, `max_iter=1000`
- Decision Tree: `criterion="gini"`, `max_depth=20`, `min_samples_leaf=20`, `class_weight="balanced"`
- Random Forest: `n_estimators=300`, `max_depth=20`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `n_jobs=-1`
- XGBoost: `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `eval_metric="logloss"`, `n_jobs=-1`

The feasibility spike may change a setting only for convergence, compatibility, or resource failure. It cannot use held-out performance to optimize a setting. Any change is logged before E1/E2 confirmatory results.

No broad hyperparameter search is mandatory. If later required, tuning must occur separately inside the current outer training devices using group-aware validation. The held-out device remains untouched.

## 7. Preprocessing and test firewall

- Split manifests are created before fitting transformations.
- Logistic Regression uses `StandardScaler` inside a scikit-learn `Pipeline`.
- Tree models receive unscaled numeric predictors.
- Scaling, imputation, feature selection, class weighting estimates, and thresholds are fitted using training data only.
- No SMOTE, synthetic augmentation, or oversampling is used in the v1 core.
- `device_id`, paths, filenames, labels, and provenance metadata are never predictors.
- The mandatory classification threshold is `0.5`.

After final test results are opened, they cannot be used to change:

- benchmark caps or sampling seed;
- duplicate/conflict rules;
- predictors;
- model configurations;
- preprocessing;
- classification threshold;
- primary metric or aggregation rule;
- hypotheses or practical-importance threshold.

Any post-test exploratory change must be labeled exploratory and cannot replace the locked result.

## 8. Metrics and aggregation

### Primary metric

- Device-level macro-F1.
- Primary LODO aggregate: median macro-F1 across the nine held-out devices.
- Primary generalization gap: median across devices of

```text
random-test macro-F1 for device d - LODO macro-F1 for device d
```

### Secondary metrics

- mean, standard deviation, minimum, and maximum device-level macro-F1;
- balanced accuracy;
- botnet recall;
- precision;
- false-positive rate;
- PR-AUC and ROC-AUC, with prevalence caveats;
- worst-device macro-F1;
- training time;
- inference time per 10,000 rows;
- serialized model size;
- peak memory when reliably measurable.

### Statistical reporting

- raw results for all nine devices;
- device-level bootstrap 95% confidence interval for the median paired gap, seed `42`;
- paired Wilcoxon signed-rank test as supporting evidence;
- Kendall rank correlation and pairwise rank reversals between E1 and E2;
- effect sizes alongside p-values.

## 9. Confirmatory repetitions and model recommendation

After the single-seed screening is complete, select the two leading non-dummy models by:

1. median LODO macro-F1;
2. worst-device macro-F1;
3. lower false-positive rate;
4. lower inference cost as a tie-breaker.

Repeat those models with seeds `42`, `52`, and `62` where stochastic behavior applies. The final recommended model is based on device-disjoint robustness, not random-split accuracy alone.

## 10. Outputs required for every run

- experiment ID;
- date/time and Git commit hash;
- Python/package versions;
- dataset and split checksums;
- model configuration and seed;
- training/test device lists;
- metrics and confusion matrix;
- timing and model size;
- error/failure log;
- predictions with row IDs stored outside Git when too large.

## 11. Optional extensions

The following are outside the locked core and require separate go/no-go decisions:

- normal MLP capacity probe;
- validation-derived alert thresholds and response guidance;
- benign/Mirai/Bashlite three-class task;
- explanation diagnostics tied to a defined failure question;
- compatible second dataset;
- device-invariant representation learning;
- later RAG/LLM incident-analysis study.

Only one substantial extension may be active at a time. It must have a question, data, baseline, metric, time budget, and literature-overlap check. It cannot delay or overwrite the core results.

## 12. Change-control rule

Protocol v1 is locked before model results. A change is allowed only when a data defect, software incompatibility, resource failure, or instructor requirement makes the locked procedure invalid or infeasible.

Every amendment must record:

- what changed;
- why it changed;
- whether any E1/E2/E2-S test result had already been viewed;
- which runs are invalidated;
- whether the change is confirmatory or exploratory.

Unexpected or unattractive results are not valid reasons to change the protocol.

