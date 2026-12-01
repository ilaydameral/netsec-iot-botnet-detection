# NetSec research demonstrator — model card

## Intended use

Local teaching/research demonstration of binary benign/botnet prediction from the exact 115 N-BaIoT numeric features. The interface validates schema, applies saved models and exposes recorded experimental results. It never trains a model or changes thresholds. It is not a live intrusion detection or response system.

## Frozen artifacts

- Default: `CONFIRMATORY-E2-d1-rf-s42`, Random Forest, seed 42, 300 trees, max depth 20, minimum leaf 5, sqrt feature sampling and balanced_subsample class weights.
- Alternative: `CONFIRMATORY-E2-d1-xgb-s42`, XGBoost with the original locked settings.
- Both trained on controlled benchmark devices 2–9 (421,047 observations), holding out device 1 (Danmini Doorbell). Neither is an all-nine-device refit or a newly optimized production model.
- Source records, original schema hash and model SHA-256 are pinned in `artifacts.json`. Each prediction CSV and receipt identifies the actual model, schema and fixed >=0.5 botnet threshold.
- Inference uses the original 115 features, unscaled for these two tree models. Device IDs, labels and provenance are never predictors.

## Input/output

UTF-8, comma-separated CSV; exactly 115 unique original column names, finite numeric values, 1–10,000 rows, at most 20 MB. Permuted columns are restored to model order. Extra/missing columns, nonnumeric/missing/infinite values, malformed rows and float32-overflowing inputs are rejected; no imputation or silent column dropping occurs. Raw PCAP is not supported.

Output: row number, predicted class, model probability/score, run ID, model/schema hashes and threshold. Probabilities are not calibrated security confidence. A research output does not guarantee a record or network is safe.

## Evidence and limitations

The primary comparison uses 9 physical devices and a controlled 481,047-row benchmark from the 2018 N-BaIoT laboratory corpus. E1 random and E2 device-disjoint results remain distinct. Saved seed repetitions do not create more independent devices. Full-held-out sensitivity contains controlled test rows and is exploratory. Feature-selection pilots are exploratory and do not establish a superior new method.

The exact artifact in the interface is one E2 fold. Scores aggregated over nine E2 models are not performance estimates for this single artifact on arbitrary uploads. Data from devices 2–9 may overlap its training distribution. Exact-vector overlap across devices persists; no full temporal/session independence, zero-day guarantee, current-traffic robustness or external deployment validity has been established. False alarms vary by device. Precomputed-feature timing excludes packet feature extraction.

## Data attribution and privacy

N-BaIoT, CC BY 4.0, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot.

Y. Meidan et al., “N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders,” IEEE Pervasive Computing, 17(3), 12–22, 2018. DOI: 10.1109/MPRV.2018.03367731.

The 32-row bundled CSV is an attributed feature-only subset; provenance/true labels are separate. It is a walkthrough example, not a new evaluation dataset. Uploaded CSV bytes and results are held in the running session; the application does not write uploads to the project directory or call external inference services. The server binds to loopback by default and usage telemetry is disabled. Close the app/session to clear its state; do not deploy this local demo publicly without a separate deployment design.
