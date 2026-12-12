# Model Card — Fraud in the Haystack scorer v1.0.0

**Model.** `HistGradientBoostingClassifier` (scikit-learn 1.9.1; 300 trees, learning rate 0.05, 31 leaves,
L2 = 1.0, seed 42) on 30 inputs: `V1`–`V28`, `log(1 + Amount)`, hour of day. Decision: **block** if the fraud
probability is ≥ **0.00219**, chosen to minimise expected cost when a missed fraud costs 50 false alarms (5-fold
out-of-fold scores on the development period). Files: `models/model.joblib`, `models/model_meta.json`.
Served by `src/fraud/api.py` (`POST /predict`).

**Intended use.** A research and teaching prototype that ranks card transactions for **review or step-up
authentication** (for example, an SMS code). **Not intended** for automatic account closure, credit decisions, or any
use on data other than the public ULB dataset without re-validation.

**Data.** Credit Card Fraud Detection (ULB / Worldline, Kaggle `mlg-ulb/creditcardfraud`): 284,807 transactions of
European cardholders over two days in September 2013; 1,081 exact duplicates removed → 283,726 rows, 473 frauds
(0.167%). Features are anonymised PCA components; no names, card numbers or demographics. Training: first 80% in
time (226,980 rows, 399 frauds). Test: last 20% (≈ 16:00–24:00 of day 2; 56,746 rows, 74 frauds), used once.

**Performance** (test period, threshold fixed in advance):

| Metric | Value |
|---|---|
| PR-AUC | 0.801 (out-of-fold on development: 0.849) |
| Frauds caught | 61 of 74 (recall 0.82) |
| False alarms | 75 of 56,672 legitimate (0.13%) |
| Expected cost (50 × missed + false alarms) | 725, versus 3,700 if every transaction is approved |

**Fairness audit** (Stage 3; development out-of-fold, 95% bootstrap intervals; the test period has no night hours).

| Group | Honest customers blocked (FPR) | Frauds caught (TPR) |
|---|---|---|
| < EUR 10 | 0.16% [0.13, 0.19] | 0.87 [0.82, 0.91] |
| EUR 10–100 | 0.07% [0.05, 0.08] | 0.92 [0.86, 0.97] |
| > EUR 100 | 0.13% [0.09, 0.16] (test: 0.36%) | 0.81 [0.73, 0.88] |
| Day / night | 0.10% / 0.22% | 0.83 / 0.93 |
| Worst subgroup: < EUR 10 at night | 0.34% (6 × the best subgroup) | 0.95 |

* **Proxies:** `V1`–`V28` alone predict the amount band with 86% accuracy (majority class 46%) and night with ROC-AUC
  0.90 (`V2`, `V7`, `V5`, `V20` for amount; `V12`, `V9`, `V13` for time). Dropping amount and hour does not reduce the
  FPR gap.
* **Mitigation tested:** per-amount-band thresholds equalising FPR on development data cut the test FPR gap by about
  30% (0.0033 → 0.0023) at +12 false alarms and the same 61 frauds caught. Not enabled by default: the gap partly
  re-opens on new data and the choice is a policy decision.

**Who could be harmed.** Honest customers who are blocked: most often small payments at night and large payments;
their cost is a declined payment and a support call. Fraud victims whose fraud is missed: 13 of 74 test frauds look
legitimate on every available feature. Night-time and low-value shoppers may include shift workers and younger or
lower-income customers — a hypothesis, because the data contain no demographics.

**Limitations.** Two days of data from 2013; one country context; anonymised features that cannot be explained
to a customer; only 74 test frauds (wide intervals for recall); the test window has no night hours. Fraud patterns
adapt: in a simulation, moving frauds halfway towards legitimate values cut recall from 0.82 to 0.64 while
label-free drift monitors stayed silent (Stage 4).

**Monitoring and rollback.** Input and score PSI against an hour-matched reference (warn 0.10, act 0.25); alert rate
(roll back if ×3); recall on confirmed frauds weekly (retrain if < 0.65); API latency and error rate. See README,
"Rollback plan".

**Would I sign it?** Yes, for the intended use: as a ranking tool that triggers a human review or a step-up check,
with the FPR gaps above published and monitored. No, for automatic blocking without appeal, because honest
customers in specific groups would carry most of the errors and could not be told why.

**Version and contact.** v1.0.0, trained on the data file with SHA-256 `d9ade8e5…7cc`. Author: Ablekimov Alisher,
Machine Learning II, RK2 final project (variant 10).
