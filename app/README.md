# NetSec — local research demonstrator

Five views: overview, data explorer, batch prediction, saved experiment comparison and model card. Implements the existing PROJECT_CHARTER §13 scope. Models and experiments remain frozen; this application performs no training.

## Open on this computer

From the repository root:

```sh
.venv-app/bin/python -m streamlit run app/streamlit_app.py --server.port 8501
```

Open http://127.0.0.1:8501. Alternatively double-click `app/launch.command` in Finder. The launcher expects setup to have completed. Stop the terminal process with Ctrl+C. Keep the process running while using the browser.

## Clean application setup

Requires Python 3.11 and uv. Keep the original `uv.lock` and scientific `.venv` unchanged:

```sh
uv venv .venv-app --python 3.11
uv pip sync --python .venv-app/bin/python app/requirements.lock --require-hashes
.venv-app/bin/python -m streamlit run app/streamlit_app.py
```

`app/core-requirements.txt` is exported from the scientific lock. `app/requirements.lock` adds Streamlit while retaining exact scientific versions. The GitHub demo includes the examples and two frozen fold-1 RF/XGBoost models. Setups missing a file listed in `app/artifacts.json` must restore it before starting. The research workspace can rebuild the examples and manifest by running `.venv-app/bin/python -m scripts.build_demo_assets` with the original processed data, saved models and archived Device 1 predictions available.

## Walkthrough

Start with **Tek kayıt dene** on the overview. Choose a bundled record and a model, then select **Tahmini çalıştır**. The app runs the selected row through the saved model and shows its botnet score, fixed threshold and predicted class. Open **Karar nasıl oluştu?** for the threshold comparison, then use **Gerçek etiketi göster** to compare the prediction with the dataset label.

Select **Modellerin ayrıştığı örnek** and click **İki modeli karşılaştır** to run both saved models on the same held-out Device 1 record. The case was chosen after evaluation to illustrate different decisions. Open the dataset label to check each prediction. **İki modeli karşılaştır** also works with the other bundled single records.

1. Open **Toplu tahmin**, keep **Örnek kayıtlar** and click **Tahminleri üret**.
2. Turn on **Örnek kayıtların gerçek etiketlerini göster** to compare predictions with the known labels for the bundled rows. The prediction CSV and provenance receipt can be downloaded from the same page.
3. Switch to XGBoost and rerun; the prior result is cleared when model/input changes.
4. Download the example CSV, switch to **CSV yükle**, and upload it.
5. A file with a missing feature, an added label column, malformed rows or non-finite values is rejected before inference.
6. Open **Cihaz 8’i incele** from **Genel bakış**. Compare the RF and XGBoost false positives, false positive rates and missed botnet records. **Kontrollü LODO** shows the main result. Switch to **Tüm uygun kayıtlar (keşifsel)** to see how those numbers change on the larger test set.
7. Click **Karışıklık matrislerini aç** on the overview or **Matrisleri göster** on the results page to see both Device 8 matrices and the false-positive count difference. Choose **Satır yüzdesi** to see percentages calculated within each actual class. Changing the test scope refreshes the matrices and their interpretation.
8. In **Ana karşılaştırma**, pick a device and model, then turn on **Karşılaştırma grafiğini göster**. Choose macro-F1, false-positive rate or botnet recall using the three metric buttons. The bars and the interpretation update from the selected E1/E2 results. Hover over a bar to see the metric and test size.
9. **Ana karşılaştırma** also has the five-model table, both protocol matrices, the macro-F1 gap heatmap, bootstrap intervals and the repeated-run table. **Tam test duyarlılığı** shows the full-test summary and device-level false-positive rates.
10. Use the information buttons beside the metrics to see how macro-F1, the bootstrap interval and the false-positive rate were calculated. The false-positive example follows the selected test scope.

CSV: exactly the original 115 feature names, comma-separated UTF-8, no target/ID/provenance fields. Maximum 10,000 rows / 20 MB. Numerical schema validity does not establish that uploaded values come from a valid traffic extractor or the same distribution as N-BaIoT.

## Verification

```sh
.venv-app/bin/python -m pytest -q
.venv-app/bin/python -m scripts.verify_demo
.venv-app/bin/python -m scripts.reproduce_main_table
```

The last command independently reconstructs the primary table from saved initial predictions in this separate environment, compares it with the frozen table and writes a new reproduction record. It does not rerun training or overwrite primary results. Exact tested scope and browser evidence are recorded in `results/run_metadata/demo-validation.json` after verification, not inferred from this setup guide.

Real-browser checks require a local Chrome/Chromium executable and Playwright (set `NETSEC_PLAYWRIGHT_MODULE` if it is outside the default Node module path). Run `node scripts/browser_demo_smoke.cjs` and `node scripts/browser_layout_check.cjs` while the local server is running, then rerun the delivery verifier. The layout check covers all five pages at 390, 556 and 1440 px, including expanded/collapsed desktop navigation, and rejects introductions obscured by the top toolbar. Evidence and screenshots: `results/run_metadata/demo-layout-verification.json`, `results/figures/demo-layout/`.

The functional browser check downloads and reuploads the actual example, runs both models, validates every prediction CSV row and provenance receipt, and checks reordered/BOM inputs, invalid files, 10,000-row handling, upload removal, oversized-file rejection, recovery and independent sessions. Download actions keep the current page/results intact. Software checks additionally compare all 45 model/device views and nine device-count views with the saved source tables, and verify prediction order across all ten batches for both models. Synthetic boundary inputs test software capacity only; they are not new scientific performance results.
