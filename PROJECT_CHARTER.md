# Project Charter — IoT Botnet Detection

## 1. Approved direction

**Working title (English):** Beyond Random Splits: A Device-Disjoint Re-evaluation of Machine Learning Models for IoT Botnet Detection

**Working title (Turkish):** Rastgele Veri Bölmenin Ötesinde: IoT Botnet Tespit Modellerinin Görülmemiş Cihazlar Üzerinde Yeniden Değerlendirilmesi

**Course fit:** Network Security — IoT Botnet Detection Using Network Traffic Analysis

**Duration and ownership:** Approximately 12 weeks, one student.

**Research type:** Reproducible empirical machine-learning/security study plus a limited demonstration interface.

**Locked experimental contract:** `EXPERIMENT_PROTOCOL_V1.md` is authoritative for sampling, splits, models, metrics, interpretation boundaries, and change control. If a conflict appears, the locked protocol governs the confirmatory experiments.

**Course alignment:** The project directly connects to the syllabus topics DDoS, Intruders, Malicious Software, and constrained/IoT devices. Cryptography, PKI, Kerberos, and TLS remain course background but are not added to the model without a research need.

**Assignment-driven submission model:** Paper sections will be prepared according to the instructor's actual weekly assignments rather than a fixed calendar invented in advance. Each submission will be revised and incorporated into one cumulative manuscript. Technical implementation may proceed ahead of the writing assignments whenever time permits.

## 2. Problem and research question

Many IoT intrusion-detection studies randomly distribute rows from the same devices across training and test sets. A model can therefore obtain a high score partly by learning device-specific traffic patterns instead of transferable botnet behavior. Such a test may not represent deployment on a previously unseen device.

**Primary research question**

> How much does row-wise random splitting overestimate the performance of common machine-learning models for IoT botnet detection when compared with device-disjoint testing on previously unseen IoT devices?

**Secondary research question**

> Does the choice of evaluation protocol change which model appears to be the best model?

## 3. Hypotheses

| ID | Falsifiable hypothesis | Experiment | Main metric |
|---|---|---|---|
| H1 | Row-wise random splitting produces higher performance than leave-one-device-out testing. | E1 versus E2 for the same models and curated records. | Per-device change in macro-F1; 95% confidence interval. |
| H2 | Model rankings are not fully stable across the two evaluation protocols. | Rank the non-dummy models under E1 and E2. | Kendall rank correlation and rank changes. |
| H3 | At least one non-dummy model suffers a practically meaningful drop of at least 0.10 macro-F1 on one or more unseen devices relative to that device's random-split result. | Inspect every held-out-device fold. | Device-level macro-F1 gap; worst-device macro-F1, FPR, and recall. |

H1–H3 may be rejected. A rejected hypothesis must be reported rather than hidden or rescued by changing the protocol.

## 4. Contribution claim

The intended contribution is a controlled, reproducible reassessment of common IoT botnet classifiers under conventional row-wise and device-disjoint evaluation. The study will quantify differences in estimated performance, per-device failure, and model-selection instability while keeping data preparation and model settings comparable. Any gap may reflect device-, environment-, capture/session-, temporal-, or rolling-window-related dependencies; device memorization will not be asserted as the sole cause without a direct experiment.

This project does **not** claim:

- a new botnet family or new dataset;
- a production-ready intrusion-prevention system;
- a novel neural architecture in the mandatory scope;
- real-time packet capture or deployment on an IoT gateway;
- that a high benchmark score proves real-world security;
- that a Streamlit interface is a scientific contribution.

## 5. Dataset decision

### Primary dataset: N-BaIoT

- Official source: UCI Machine Learning Repository, dataset ID 442.
- License: CC BY 4.0; attribution is required.
- Raw scale: 7,062,606 instances.
- Structure: 115 numerical network-traffic features.
- Devices: nine commercial IoT devices.
- Threats: Mirai and BASHLITE/Gafgyt; ten attack subtypes plus benign traffic.
- Dataset organization exposes device identity through its directory/file structure, enabling device-disjoint evaluation.

### Why this dataset

- It contains traffic from real commercial devices infected with real botnet malware.
- Labels and device groupings already exist; no manual labeling or unsafe malware execution is required.
- It directly matches the course topic and supports both classical ML and a later NN extension.
- Its size is large enough for meaningful experiments but can be converted into a deterministic laptop-scale benchmark.

### Modeling table

Each modeled row will contain:

- 115 numerical predictors;
- `device_id` — metadata only, never a predictor;
- `source_file` — provenance only, never a predictor;
- `attack_type` — original subtype metadata;
- `botnet_family` — benign, Mirai, or Bashlite/Gafgyt metadata;
- `binary_label` — `0=benign`, `1=botnet`, the primary target.

### Deterministic benchmark construction

The full raw data will be downloaded and inventoried, but the primary repeated experiments will use a preregistered benchmark subset:

1. Parse device, family, subtype, and binary label from the source path.
2. Reject rows containing non-finite predictor values and record their counts.
3. Hash all 115 predictor values.
4. Collapse exact repeated copies within the same device/source class, retaining one deterministic representative.
5. Quarantine identical feature vectors with conflicting binary labels within the same device and report their count.
6. Report identical cross-device feature vectors separately; do not remove them merely because they occur under different device identities.
7. For every device retain at most 30,000 benign rows.
8. For every device retain at most 3,000 rows from each available attack subtype.
9. Use a fixed seed (`42`) and save the selected row identifiers/manifest.

The resulting benchmark will contain at most about 540,000 rows. This cap may be reduced to 10,000 benign and 1,000 rows per attack subtype only if the feasibility spike exceeds the compute limits defined below. The cap will never be changed after inspecting final test performance.

**Important limitation:** The curated benchmark is designed for controlled comparison and does not reproduce a real deployment prevalence. Precision and PR-AUC will therefore be interpreted only for this benchmark distribution. FPR, recall, macro-F1, balanced accuracy, and per-device results remain central.

### Dataset not used in the mandatory scope

CICIoT2023 is not part of the 12-week core. It contains 33 attacks and 105 devices and is a possible post-course external-validation dataset, but adding it now would increase storage, preprocessing, label-harmonization, and compute risk.

## 6. Prediction task

**Mandatory task:** Binary classification — benign traffic versus botnet traffic.

**Optional task after the core is complete:** Three-class classification — benign versus Mirai versus Bashlite/Gafgyt, only if every evaluation fold contains a scientifically valid set of classes.

The project will not begin with eleven-class prediction because not every device necessarily provides equally usable examples for every subtype; this could make leave-one-device-out comparisons invalid or misleading.

## 7. Models

### Mandatory models

| Model | Role | Reason |
|---|---|---|
| DummyClassifier | Lower bound | Detects whether a learned model improves over a trivial class-prior strategy. |
| Logistic Regression | Simple linear baseline | Fast, interpretable, and useful for measuring whether complex nonlinear models are necessary. |
| Decision Tree | Simple nonlinear baseline | Matches common IoT-POT-style classifiers and exposes overfitting clearly. |
| Random Forest | Main classical ensemble | Strong, familiar tabular baseline with limited preprocessing needs. |
| XGBoost | Strong tabular baseline | Tests whether a high-capacity boosted model remains robust under unseen-device evaluation. |

KNN will not be a mandatory full-scale model because prediction cost and memory use grow sharply with hundreds of thousands of training rows. It may be reproduced on the pilot subset only to connect with the professor-provided IoT-POT study.

### Fixed model policy

- Model settings will be selected from modest, documented configurations before final tests.
- Final test folds will never be used to choose features, hyperparameters, or thresholds.
- A small training-only search is allowed during the feasibility spike; once frozen, the same settings are used in both protocols.
- `random_state=42` is used wherever supported.

### Initial locked configurations

These are the preregistered starting configurations. A change is permitted only during the feasibility spike for a documented convergence or resource problem, never because of final test performance.

- **DummyClassifier:** `strategy="prior"`.
- **Logistic Regression:** `C=1.0`, `solver="lbfgs"`, `max_iter=1000`; preceded by `StandardScaler` in a pipeline.
- **Decision Tree:** `criterion="gini"`, `max_depth=20`, `min_samples_leaf=20`, `class_weight="balanced"`.
- **Random Forest:** `n_estimators=300`, `max_depth=20`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `n_jobs=-1`.
- **XGBoost:** `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `eval_metric="logloss"`, `n_jobs=-1`.

All classifiers use a decision threshold of `0.5` in the mandatory comparison. Threshold optimization is not part of the core study.

### Optional neural-network extension

A small feed-forward MLP may be added only after all mandatory experiments pass. Its purpose is not merely to add deep learning; it tests whether increased model capacity changes the random-to-device-disjoint generalization gap.

A domain-adversarial/device-invariant neural network is reserved for a later paper unless the mandatory work is fully complete by the end of week 8 and the supervisor approves the expansion.

LLM and RAG components are explicitly outside the first paper. A later system may use retrieval to turn verified detector outputs into source-grounded incident reports, but it requires a separate evaluation design.

## 8. Experimental protocols

### E0 — Data-quality and leakage audit

- File/device/class counts.
- Missing and non-finite values.
- Exact duplicate and conflicting-label counts.
- Class distribution by device and attack subtype.
- Verification that `device_id`, paths, labels, filenames, IP/MAC identifiers, or derived metadata are not included as predictors.
- Hash-based overlap check between every training and test partition.

### E1 — Conventional row-wise evaluation

- Use the curated benchmark.
- Perform a deterministic 80/20 split stratified jointly by device and binary label.
- Both partitions may contain rows from the same device; this intentionally represents the conventional protocol being audited.
- Report overall and per-device results.

### E2 — Leave-one-device-out evaluation

- Create nine outer folds.
- In each fold, train on eight devices and test on the ninth, which is never observed during fitting.
- Repeat for every device.
- Use the same features, data-quality rules, and frozen model configurations as E1.

### Optional E2-S — Full available held-out-device sensitivity

- Train on the same controlled eight-device benchmark used in E2.
- Test on all eligible records from the held-out device after the same data-quality rules.
- Use this only to test sensitivity to the controlled sampling decision.
- Do not describe the resulting class proportions as real-world prevalence.

### E3 — Confirmatory repetitions

- Select the two best non-dummy models using the prespecified aggregate criterion, not a single test score.
- Repeat their stochastic training with seeds 42, 52, and 62.
- Report variation across both held-out devices and seeds.

### E4 — Failure analysis

- Confusion matrices per held-out device.
- False-positive and false-negative counts per device.
- Attack subtype composition of false negatives.
- Comparison of best-average versus best-worst-device models.
- Document at least ten representative failure cases by feature profile; do not claim packet-level causes that the aggregated features cannot establish.

### Optional E5 — MLP capacity probe

- Standardized 115-feature input.
- Architecture: `115 -> 128 -> 64 -> 1`, ReLU activations, dropout `0.30`, sigmoid probability output.
- Training: Adam (`learning_rate=0.001`), binary cross-entropy, batch size `1024`, maximum `50` epochs, patience `5`.
- Early stopping uses training-only validation data.
- Same E1/E2 split manifests.
- Compare its generalization gap against LR, RF, and XGBoost.

## 9. Preprocessing and leakage controls

- The benchmark manifest is created once and versioned.
- Split manifests are created before fitting transformations.
- Scaling is fitted only on training data and applied through a scikit-learn `Pipeline`.
- Logistic Regression and MLP receive standardized features; tree models receive unscaled numerical values.
- No SMOTE, random oversampling, or synthetic data are used in the mandatory scope.
- Any future resampling occurs only inside the training partition.
- Labels, device IDs, source paths, and provenance fields are removed before model fitting.
- Feature selection is not mandatory. If later introduced, it must be fitted separately inside each training fold.
- Test data are used once per locked experiment configuration.

## 10. Metrics and analysis

### Primary endpoint

For each model and device:

`generalization_gap = macro_F1_random_test_for_device - macro_F1_LODO_for_device`

Primary summary: median gap across nine devices with a device-level 95% bootstrap confidence interval.

### Mandatory metrics

- Macro-F1.
- Balanced accuracy.
- Botnet recall.
- Precision.
- False-positive rate.
- PR-AUC and ROC-AUC, with benchmark-prevalence caveat.
- Worst-device macro-F1.
- Training time, inference time per 10,000 rows, serialized model size, and peak memory when measurable.

### Model-selection rule

The recommended model is not the model with the highest random-split accuracy. Models will be ordered by:

1. median LODO macro-F1;
2. worst-device macro-F1;
3. lower false-positive rate;
4. lower inference cost, used only as a tie-breaker.

### Statistical reporting

- Device-level bootstrap confidence intervals.
- Paired device-level differences between E1 and E2.
- Wilcoxon signed-rank result as supporting evidence, not as the only evidence.
- Kendall rank correlation between model rankings under E1 and E2.
- Effect sizes and raw per-device values will be shown alongside p-values.

## 11. Acceptance and kill criteria

### Technical acceptance

- The full ingestion and benchmark-building pipeline completes from documented commands.
- All five mandatory models complete E1 and all nine E2 folds.
- Every run produces configuration, seed, split hash, metrics, timing, and model metadata.
- A clean environment can reproduce the main result table.
- The Streamlit demo loads a frozen model and validates input schema without retraining.

### Research-signal criteria

The empirical story is considered strong if at least one is observed:

- median macro-F1 gap of at least 0.05;
- worst-device macro-F1 is at least 0.10 below the random-split score for a leading model;
- at least two non-dummy models change rank between protocols;
- a model with high mean performance exhibits a clearly important unseen-device failure.

Failure to meet these thresholds does not permit changing the data or metrics after the fact. It weakens publication potential and the paper becomes a carefully reported replication/negative result.

### Feasibility spike and fallback

Before full experiments, run ingestion plus one random split and one held-out-device fold for LR, RF, and XGBoost.

- Target: complete the spike without out-of-memory errors.
- Warning: any single model/fold takes more than 60 minutes or sustained memory exceeds approximately 80% of available RAM.
- Fallback: reduce only the preregistered per-group caps from 30,000/3,000 to 10,000/1,000 and record the change.
- Kill/reframe: device provenance cannot be reconstructed, labels conflict systematically, or a clean device-disjoint split cannot be formed. Current source structure makes these outcomes unlikely but they remain verification items.

## 12. Software architecture

```text
UCI N-BaIoT archives
        |
        v
data ingestion and provenance parser
        |
        v
data-quality audit -> benchmark manifest -> split manifests
        |                                      |
        v                                      v
training pipelines ----------------------> evaluation runner
        |                                      |
        v                                      v
frozen model artifacts                 metrics and figures
        |                                      |
        +------------------+-------------------+
                           v
                    Streamlit demo
```

### Planned repository structure

```text
NetSec/
  README.md
  PROJECT_CHARTER.md
  pyproject.toml
  configs/
  data/
    README.md
    raw/              # ignored by Git
    manifests/
    processed/        # ignored by Git; reproducible
  src/
    data/
    features/
    models/
    evaluation/
    visualization/
  app/
  scripts/
  tests/
  results/
    tables/
    figures/
    run_metadata/
  reports/
    weekly/
    paper/
  models/             # large artifacts ignored or released separately
```

### Technology choices

- Python 3.11.
- Pandas initially; Polars or chunked Pandas only if the spike shows a memory bottleneck.
- Parquet/PyArrow for the reproducible processed benchmark and split manifests.
- NumPy, scikit-learn, XGBoost.
- SciPy for statistical tests.
- Matplotlib/Seaborn for paper figures; Plotly for the demo.
- Streamlit for the interface.
- Joblib for classical model artifacts.
- PyTorch only for the optional MLP.
- Git/GitHub for code; raw dataset files are not committed.
- `pytest` for schema, split, leakage, and inference tests.
- Jupyter notebooks for learning and exploratory analysis only; final results must come from versioned Python scripts.
- Word plus Zotero for the cumulative manuscript and citations; weekly submissions are exported to PDF. The manuscript may be moved to a venue-specific LaTeX/Overleaf template only after a submission venue is selected.
- YAML configuration files plus CSV/JSON run records instead of a heavyweight experiment-tracking service.

No paid API or external LLM service is required.

## 13. Demonstration interface

The interface is a **research demonstrator**, not the paper's contribution and not a live IDS.

### Input

- Upload a CSV containing the exact 115 N-BaIoT feature columns; or
- select a bundled, license-compliant small example record.

Raw PCAP upload is out of scope because reproducing the original 115 rolling traffic features requires a separate packet-feature extractor.

### Pages

1. **Project Overview** — problem, dataset, selected deployment model, and limitations.
2. **Data Explorer** — device/class distributions and data-quality summary.
3. **Batch Detection** — schema validation, benign/botnet prediction, probability/score, downloadable results.
4. **Experiment Comparison** — random versus device-disjoint tables and figures loaded from saved result files.
5. **Model Card** — intended use, unsupported uses, training data, metrics, worst-device behavior, and limitations.

### Interface rules

- The application never trains a model.
- Invalid/missing columns produce an explicit error rather than silent imputation.
- Predictions are described as research outputs, not security guarantees.
- The UI shows which model artifact and schema version produced every prediction.
- Explanation plots are added only if they can be reproduced from the locked pipeline; they are not required for release.

## 14. Assignment-driven manuscript and flexible development plan

The paper and the software progress in two parallel tracks. They do not need to advance at the same speed.

### Track A — Instructor assignments and cumulative manuscript

For every assignment actually given by the instructor:

1. Identify which manuscript section the assignment supports, such as background, related work, method, results, or discussion.
2. Read the assigned and decision-relevant sources and preserve citation notes.
3. Write only from evidence available at that point; never present future experiments as completed work.
4. Submit the section in the instructor's required format and length.
5. Archive the submitted version and instructor feedback under `reports/weekly/`.
6. Revise and merge the section into the cumulative manuscript.

The instructor's assignments determine the writing order. A fixed chronological section schedule is intentionally not imposed.

### Track B — Technical milestones

Implementation may proceed ahead whenever time permits. The milestones have dependency order but no fixed calendar dates.

| Milestone | Technical work | Verifiable output |
|---|---|---|
| M0 — Research setup | Repository, environment, source ledger, research question, hypotheses, and decision log. | Reproducible setup and approved scope. |
| M1 — Data inventory | Download N-BaIoT, verify license/files, map device/family/subtype labels. | Inventory table and provenance mapping. |
| M2 — Data-quality pipeline | Non-finite checks, duplicate/conflict audit, deterministic sampling, benchmark and split manifests. | Audit report, Parquet benchmark, and leakage tests. |
| M3 — Feasibility spike | One random split and one held-out-device fold for LR, RF, and XGBoost. | Runtime/memory report and frozen viable configurations. |
| M4 — Conventional baselines | Dummy, LR, DT, RF, and XGBoost under E1 random split. | Locked E1 table, predictions, timings, and run metadata. |
| M5 — Device-disjoint evaluation | Nine leave-one-device-out folds under E2. | Per-device predictions and metrics with split proofs. |
| M6 — Confirmation and analysis | Repeated seeds for leading models, confidence intervals, model-rank comparison, and failure analysis. | Final core tables, figures, and H1–H3 decisions. |
| M7 — Research demonstrator | Streamlit batch prediction, experiment comparison, model card, and limited alert/response guidance. | Locally runnable tested application. |
| M8 — Optional MLP | Add the preregistered MLP to E1/E2 only after M0–M6 succeed. | Capacity/generalization comparison. |
| M9 — Optional research extension | Select at most one justified extension from the backlog after a fresh novelty/feasibility check. | Separate experiment and documented go/no-go decision. |
| M10 — Finalization | Clean-environment reproduction, cumulative manuscript, repository documentation, and presentation. | Final course/research package. |

### Fixed core and open extension policy

The core remains stable so that the project cannot lose its main scientific question:

- N-BaIoT as the primary dataset;
- benign-versus-botnet classification;
- random versus device-disjoint evaluation;
- Dummy, LR, DT, RF, and XGBoost baselines;
- macro-F1, balanced accuracy, recall, FPR, worst-device performance, runtime, and model size;
- leakage controls, reproducible manifests, and per-device failure analysis.

The design remains extensible. Candidate additions are kept in an extension backlog rather than promised upfront:

- normal MLP capacity probe;
- validation-derived operational alert thresholds and response guidance;
- benign/Mirai/Bashlite three-class task;
- explanation diagnostics where they answer a specific failure question;
- a compatible second dataset for external confirmation;
- device-invariant representation learning;
- a later, separate RAG/LLM incident-analysis study.

An extension is accepted only if it:

1. answers a clear research or operational question;
2. has suitable data and an evaluation method;
3. does not invalidate or delay the core experiments;
4. fits available time and compute;
5. survives a current-literature overlap check;
6. is recorded in the decision log with its reason, cost, and success criterion.

Only one substantial optional extension should be active at a time. New ideas are welcome, but an attractive feature alone is not sufficient reason to expand the paper.

The supplied course-information deck states that assignments, quizzes, and the project together account for 30%, gives penalties based on AI percentage, and assigns zero for plagiarism. Therefore the student must understand and personally author the submitted prose, cite every borrowed idea, preserve source notes, and confirm any ambiguity about permitted AI assistance with the instructor. AI assistance should support planning, explanation, critique, coding help, and verification, not undisclosed authorship.

Owner for all work packages: the student. The supervisor provides scope/methodology review and any submission approval; this involvement is currently unverified.

## 15. Risk register

| Risk | Early warning | Mitigation/fallback |
|---|---|---|
| Full data exceed laptop memory | Ingestion or first fold approaches memory limit | Chunked loading; deterministic reduced cap. |
| XGBoost is too slow | One pilot fold exceeds 60 minutes | Reduce cap; use histogram tree method; retain LR/DT/RF. |
| Random and LODO results are similar | Median gap below 0.02 | Report negative result; emphasize rigorous replication, do not invent a new claim. |
| Device/attack distributions make multiclass invalid | Held-out fold lacks classes | Keep binary task as final scope. |
| Near-perfect results obscure useful comparison | All models saturate both protocols | Focus on worst-device/FPR; publication potential is downgraded if no meaningful failure exists. |
| Feature explanations become a side project | SHAP runtime or interpretation expands | Remove explanations from mandatory scope. |
| UI consumes research time | Core incomplete at week 9 | Use minimal two-page demo or omit optional plots. |
| NN expansion threatens deadline | Core incomplete by end of week 8 | Do not implement NN. |
| Dataset age limits claims | Reviewer questions modern relevance | State limitation; propose CICIoT2023 external validation as post-course work. |
| Random/LODO gap is overinterpreted | Draft claims device memorization as a proven sole cause | Attribute the gap cautiously to possible device, environment, session, temporal, and rolling-window dependencies. |

## 16. Reproducibility and ethics

- Preserve raw-data checksums and source/license metadata.
- Store all sampling and split manifests.
- Version environment and configurations.
- Record software versions, hardware description, seeds, run time, and failures.
- Never upload or execute Mirai/Bashlite malware; only use the published feature dataset.
- Do not include personally identifiable data; the public dataset contains derived traffic statistics.
- Attribute the dataset and original paper under CC BY 4.0.
- Release code without redistributing raw data unless the dataset license and repository policy are rechecked.

## 17. Expected artifacts

- Reproducible Python repository.
- Dataset inventory and deterministic benchmark-building script.
- Split/leakage unit tests.
- Trained baseline artifacts and model card.
- Tables and publication-quality figures.
- Streamlit demonstration interface.
- Weekly course reports feeding into one coherent manuscript.
- Final paper/preprint draft.
- Optional MLP results only if the expansion gate passes.

## 18. Explicitly out of scope

- Live malware, honeypot, or botnet operation.
- Real-time PCAP capture and feature extraction.
- Automatic blocking or remediation.
- Mobile application or cloud deployment.
- LLM/RAG security assistant in the first paper.
- Federated learning, GAN augmentation, reinforcement learning, and blockchain.
- Claiming real-world prevalence or zero-day detection from this benchmark.
- Top-tier publication guarantees.

## 19. Design scores

| Criterion | Score / 10 | Reason | Confidence |
|---|---:|---|---|
| Originality | 5 | Device-disjoint evaluation exists; model-ranking and controlled replication framing may still add evidence but must not be oversold. | Medium |
| Gap-evidence strength | 7 | Security-ML literature strongly documents leakage and unrealistic evaluation risks. | High |
| Technical depth | 7 | Grouped evaluation, leakage controls, statistical analysis, reproducibility, and optional NN are substantial for an individual course project. | High |
| Usefulness | 8 | Helps practitioners and researchers avoid selecting models from optimistic tests. | Medium-high |
| Measurability | 9 | Hypotheses, splits, metrics, and failure criteria are explicit. | High |
| Data readiness | 9 | Public, labeled, device-organized, licensed dataset. | High |
| Feasibility | 8 | Classical tabular ML is aligned with current skills; compute cap and fallback are defined. | Medium-high |
| Reproducibility | 9 | Deterministic manifests, pipelines, artifacts, and tests are central. | High |
| Publication potential | 6 | Credible student/workshop or scoped journal candidate; results and execution determine the ceiling. | Medium |
| Master's-extension potential | 9 | Natural extensions include domain generalization, device-invariant representation learning, external validation, and trustworthy alert explanation. | High |

## 20. Hard-gate decision

| Gate | Decision | Rationale |
|---|---|---|
| Precise gap | CONDITIONAL PASS | The evaluation problem is real, but neighboring 2025–2026 work means novelty must be phrased as a controlled reassessment rather than a first-ever method. |
| Measurable contribution | PASS | Performance inflation, rank instability, and unseen-device failure are measurable. |
| Baselines and metrics | PASS | Simple, strong, and trivial baselines plus deployment-relevant metrics are specified. |
| Data/compute/time feasibility | CONDITIONAL PASS | Data are ready; laptop runtime must pass the feasibility spike. |
| Falsifiable experiment | PASS | H1–H3 can be rejected by the prespecified experiments. |

**DESIGN decision: GO, conditional on the feasibility spike.**

Evidence that could reverse the decision: inability to reconstruct device provenance, unmanageable compute even at the fallback cap, or discovery of an exact recent study matching the same dataset, model family, split comparison, and ranking analysis.

## 21. Next executable tasks

1. Create the repository skeleton and environment.
2. Implement a read-only dataset inventory/downloader and verify source-file/device/class mappings.
3. Run the feasibility spike before building the Streamlit interface or optional NN.
