# Fraud in the Haystack — rare-event detection, synthetic fraud, fairness and MLOps

Machine Learning II · RK2 final research project · **Variant 10** · Ablekimov Alisher

> **Thesis:** *Synthetic fraud teaches the detector the generator's mistakes.*
> Verdict after the experiments: **supported in a refined form** — a detector trained on synthetic fraud inherits the
> generator's *systematic* error (the VAE's samples are too narrow, and the detector trained on them loses 0.07 PR-AUC,
> mostly on borderline frauds), while the rare modes the generators drop matter less, because those frauds are easy
> for any detector. Oversampling a real training set with SMOTE, a VAE or a GAN gave no measurable gain.

Data: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB / Worldline):
284,807 transactions, 492 frauds (0.17%). See [`data/README.md`](data/README.md).

## Main results

| Stage | Result (5 seeds where randomness matters) |
|---|---|
| 1. Unsupervised | No stable customer segments (silhouette ≤ 0.18; k-means and GMM disagree, ARI 0.01). A tiny **fraud island** (0.09% of transactions, 80% fraud) holds 41% of all development frauds. **Trap:** a structureless Gaussian blob is split *more* reproducibly (ARI 0.92) than the real data; a silhouette of 0.80 came from a 19-point outlier cluster. Anomaly detectors: ROC-AUC 0.92–0.95 but PR-AUC 0.05–0.11 (supervised: 0.80). |
| 2. Generative | VAE and GAN samples are separated from real frauds by a classifier (C2ST AUC 0.99 / 0.98); both lose rare modes. Real + synthetic vs real only: −0.002 to +0.013 PR-AUC (all 95% CIs include 0). Train on synthetic, test on real: SMOTE 0.785, GAN 0.781, **VAE 0.725** vs real 0.797. SMOTE fails the privacy check (samples 5× closer to training records than new frauds are). |
| 3. Fairness | Honest customers blocked: EUR 10–100 0.07%, < EUR 10 0.16%, > EUR 100 0.13% (test: 0.36%); night 0.22% vs day 0.10%; worst subgroup small payments at night 0.34%. Anonymous features are proxies (night ROC-AUC 0.90). Group thresholds cut the test FPR gap by 30% for +12 false alarms. |
| 4. MLOps | FastAPI service, Docker, 13 pytest tests, GitHub Actions (lint → test → build + smoke test), MLflow tracking, PSI/KS drift study: adapting fraudsters cut recall 0.82 → 0.64 while label-free monitors stayed at PSI ≈ 0. |
| Production model | Gradient boosting, threshold 0.00219 (50 : 1 cost). Test period: PR-AUC 0.801, 61 of 74 frauds caught, 75 false alarms, cost 725 vs 3,700 for approving everything. |

Full write-up: [`reports/report.pdf`](reports/report.pdf) · Model Card: [`MODEL_CARD.md`](MODEL_CARD.md)

## Repository structure

```
├── data/raw/                 creditcard.csv.zip goes here (not committed)
├── notebooks/
│   ├── 01_unsupervised.ipynb       Stage 1: EDA, k-means/GMM, PCA/t-SNE, k criteria, bootstrap ARI, null-model trap,
│   │                                         DBSCAN / Isolation Forest / autoencoder
│   ├── 02_generative.ipynb         Stage 2: VAE, GAN, beta sweep, mode collapse, PRDC + C2ST, TSTR, privacy (DCR)
│   ├── 03_fairness.ipynb           Stage 3: FPR/TPR by group with bootstrap CIs, intersectional, proxies, mitigation
│   └── 04_drift_monitoring.ipynb   Stage 4: PSI/KS, data drift vs concept drift, monitoring rules
├── src/fraud/
│   ├── data.py      load + SHA-256 check + de-duplication + features + time split
│   ├── nn.py        NumPy MLP, autoencoder, VAE, GAN, SMOTE
│   ├── metrics.py   PRDC, C2ST, DCR, cost, group rates + bootstrap, PSI, drift table
│   ├── model.py     production model: train (+ MLflow), save, load, score
│   └── api.py       FastAPI service (/health, /predict, /predict/batch)
├── models/          model.joblib + model_meta.json (threshold, metrics, reference stats)
├── tests/           pytest: API contract + core logic (fixture: 6 public rows)
├── reports/         report.pdf, model_card.pdf, figures/, results/*.json (every number in the report)
├── .github/workflows/ci.yml   lint → test → docker build + smoke test
├── Dockerfile, requirements.txt, requirements-api.txt, MODEL_CARD.md
```

## How to run

Python 3.12 or 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Data:** put `creditcard.csv.zip` into `data/raw/` (download link above).
2. **Notebooks:** open `notebooks/` in Jupyter or VS Code and run 01 → 04 with *Restart & Run All*.
   Run times on 2 CPU cores: about 3, 6, 3 and 1 minutes. Each notebook writes its figures to `reports/figures/` and
   its numbers to `reports/results/stageN.json`.
3. **Train the production model** (also logs the run to MLflow):
   ```bash
   python -m fraud.model            # run from the repo root with src on the path:  set PYTHONPATH=src  (Windows)
   mlflow ui                         # http://127.0.0.1:5000 → experiment "fraud-in-the-haystack"
   ```
4. **API:**
   ```bash
   uvicorn fraud.api:app --app-dir src --port 8000
   # http://127.0.0.1:8000/docs  — try POST /predict with a row from tests/fixtures/sample_transactions.csv
   ```
5. **Tests and lint:** `pytest -v` and `ruff check src tests`.
6. **Docker:**
   ```bash
   docker build -t fraud-api .
   docker run -p 8000:8000 fraud-api
   curl http://127.0.0.1:8000/health
   ```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/fixtures/example_request.json
```

## Reproducibility

* One seed (`SEED = 42`) for splits and models; every result that depends on randomness is repeated over seeds
  0–4 and reported as mean ± standard deviation.
* The raw data file is checked against its SHA-256 and never modified; duplicates are removed in code.
* Every number in the report comes from `reports/results/*.json`, written by the notebooks.
* The ML libraries are pinned exactly (`requirements-api.txt`) because the saved model depends on them. If a newer
  scikit-learn refuses to load `models/model.joblib`, retrain it with `python -m fraud.model` (≈ 30 s).

## CI

`.github/workflows/ci.yml` runs on every push to `main` and every pull request:
**lint** (`ruff`) → **test** (`pytest`, API contract + model + drift statistics) → **build** (Docker image, container
started, `/health` must answer). What it does *not* check: model quality on new data, data drift, fairness, the
notebooks themselves (they need the 150 MB dataset), and security of the container image.

## Monitoring

| Signal | Warn | Act | Action |
|---|---|---|---|
| Input PSI per feature (hour-matched reference) | > 0.10 | > 0.25 | check seasonality and upstream data first |
| Score PSI | > 0.10 | > 0.25 | inspect score histogram and alert volume |
| Alert rate (share blocked) | × 2 | × 3 | likely pipeline bug or attack → **roll back** |
| Recall on confirmed frauds (weekly, labels delayed) | < 0.75 | < 0.65 | concept drift → retrain on recent labels |
| API p95 latency / error rate | 100 ms / 1% | 300 ms / 5% | **roll back** the container image |

## Rollback plan

1. **Every release is versioned:** the image is tagged with the Git commit (`fraud-api:<sha>`), and the model files
   carry `model_version` and the training data hash in `models/model_meta.json`; each training run is logged in
   MLflow with its parameters, metrics and artifacts.
2. **Trigger:** any "roll back" row in the monitoring table, a failed `/health` check after deployment, or recall on
   confirmed frauds below 0.65 that appears right after a release.
3. **Action (minutes):** redeploy the previous image tag, e.g. `docker run -p 8000:8000 fraud-api:<previous-sha>`,
   or `git revert <commit>` and let CI rebuild. No data migration is needed: the API is stateless.
4. **Model-only rollback:** restore the previous `models/model.joblib` + `model_meta.json` (Git history or MLflow
   artifacts of the previous run), rebuild the image.
5. **Verify:** `/health` reports the old `model_version`; alert rate and latency return to their reference levels
   within one hour.
6. **Afterwards:** record the incident, keep the failed model for analysis, add a regression test that would have
   caught the failure.

## Use of AI tools

## Licence and data ethics

Code: MIT. Data: public, anonymised Kaggle dataset; no personal data are stored or processed beyond it. The model is
a research prototype and must not be used for automatic account blocking (see Model Card).
