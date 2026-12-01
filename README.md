# NetSec IoT Botnet Detection

This Network Security course project evaluates machine-learning classifiers for binary IoT botnet detection on N-BaIoT. It compares an 80/20 record-level random split and nine-fold leave-one-device-out evaluation with fixed model settings.

## Run the research demo locally

Python 3.11 and uv are required. Run these commands from the repository root.

```sh
uv venv .venv-app --python 3.11
uv pip sync --python .venv-app/bin/python app/requirements.lock --require-hashes
.venv-app/bin/python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501, select **Toplu tahmin** (batch prediction), then select **Tahminleri üret** (generate predictions). The demo loads the two bundled, frozen model artifacts and includes 32 attributed feature rows. The experiment results page shows saved device-level summaries. See [the demo guide](app/README.md) for the full walkthrough. The included UI tests can be run with `.venv-app/bin/python -m pytest -q tests/test_demo_ui.py`.

## Repository contents

- `src/netsec/`, `configs/` and `scripts/` contain the experimental code and configuration.
- `app/` contains the research demonstrator and its dependency lock.
- `tests/` contains software and demo tests.
- [Experiment protocol](EXPERIMENT_PROTOCOL_V1.md) documents the fixed evaluation design.
- The raw dataset, full prediction logs and extended research archives are needed for broader reproduction. The N-BaIoT source and sample attribution are recorded in [example provenance](app/assets/example_provenance.json).

The demo runs batch inference on precomputed network-traffic features. The experiments address generalization to held-out devices within this dataset.
