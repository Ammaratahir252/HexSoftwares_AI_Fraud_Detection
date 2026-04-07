# FraudShield AI

> A production-style AI-powered fraud detection system built with Python, Flask, and scikit-learn.  
> Trains 5 machine learning models on synthetic financial transaction data and serves a full  
> interactive analytics dashboard — all from a single command.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py
```

Browser opens automatically at `http://localhost:5000`.  
Model training begins immediately on the splash screen — no manual steps required.

---

## Project Structure

```
FraudShield/
├── app.py                  ← Backend: Flask server + entire ML pipeline
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
└── templates/
    └── index.html          ← Frontend: single-page dashboard (vanilla JS)
```

There is intentionally no separate scripts directory, no Jupyter notebooks, no model files on disk.  
Everything — data generation, training, inference, and the web UI — runs from these two files.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Flask 3.x |
| ML library | scikit-learn 1.3+ |
| Data processing | NumPy, Pandas |
| Frontend | Vanilla HTML / CSS / JavaScript (no build step) |
| Charts | HTML5 Canvas 2D API (no chart library) |
| Fonts | IBM Plex Mono, DM Sans (Google Fonts) |
| Threading | Python `threading` module |

---

## How the App Works — Full Workflow

### Step 1 — Server Startup

When you run `python app.py`, three things happen simultaneously:

1. Flask starts an HTTP server on `http://127.0.0.1:5000`
2. A background thread waits 1.2 seconds then opens your default browser
3. A global dictionary called `STATE` is initialized in memory to hold training status, the trained model object, the scaler, and all computed metrics

```python
STATE = {
    "status":   "idle",    # idle | training | ready | error
    "progress": 0,         # 0 to 100
    "model":    None,      # best trained classifier (in memory)
    "scaler":   None,      # StandardScaler fitted on training data
    "metrics":  None,      # all model results as a dict
}
```

Nothing is saved to disk. The model lives entirely in RAM for the duration of the session.

---

### Step 2 — Page Load and Auto Training

The browser loads `index.html` from Flask (`GET /`).

On page load, the JavaScript `boot()` function runs:

```
browser loads index.html
        │
        ▼
JS calls GET /api/status
        │
        ├── status == "ready"  →  load metrics, skip training
        └── status == "idle"   →  call POST /api/train automatically
```

So if you restart the app and refresh, training starts again. If you click "Train Models" in the sidebar, it resets state and retrains — useful for re-running experiments.

---

### Step 3 — The ML Pipeline (Backend)

Training runs inside `run_pipeline()` on a **daemon thread**, keeping the Flask server fully responsive during training. The frontend polls `GET /api/status` every 700ms to update the progress bar.

The pipeline has 6 sequential stages:

---

#### Stage 1 — Data Generation (5% → 12%)

```python
generate_dataset(n=12000, fraud_ratio=0.025)
```

Generates **12,000 synthetic credit card transactions** with realistic statistical distributions:

| Feature | Legitimate Distribution | Fraud Distribution |
|---|---|---|
| `amount` | Exponential(90) + Uniform(1, 250) | Exponential(600) + Uniform(100, 3000) |
| `hour` | Uniform(6–22) — daytime | Choice of [0,1,2,3,4,22,23] — night |
| `distance_from_home` | Exponential(18 km) | Exponential(350 km) |
| `transactions_last_24h` | Poisson(λ=2) | Poisson(λ=9) |
| `merchant_risk_score` | Beta(2,8) — mostly low | Beta(5,2) — mostly high |
| `country_match` | Binomial(p=0.96) — usually yes | Binomial(p=0.25) — usually no |
| `new_device` | Binomial(p=0.08) — rarely new | Binomial(p=0.72) — usually new |
| `V1–V5` | Normal(≈0, 1) | Normal(far from 0, 1–2) |

V1–V5 are anonymized behavioral components modelled after the real Kaggle credit card fraud dataset where PCA was applied to protect cardholder identity.

The final dataset has **97.5% legitimate** and **2.5% fraudulent** transactions — a realistic imbalance ratio seen in production systems.

---

#### Stage 2 — Feature Engineering (18%)

```python
engineer_features(df)
```

5 new features are derived from the raw columns:

| Engineered Feature | Formula | Rationale |
|---|---|---|
| `log_amount` | `log(1 + amount)` | Raw amounts are right-skewed; log normalization reduces the effect of extreme values |
| `is_night` | `1 if hour < 6 or hour ≥ 22` | Fraud disproportionately occurs at night when banks have fewer human reviewers |
| `risk_composite` | `mrisk × new_device × (1 − country_match)` | Multiplies three independent risk signals into one composite score |
| `high_freq` | `1 if txns_last_24h > 5` | Rapid repeated transactions is a classic fraud pattern (card testing) |
| `far_from_home` | `1 if distance > 100 km` | Unusually distant transaction from cardholder's home location |

After engineering, the model trains on **16 total features**.

---

#### Stage 3 — Train/Test Split and Class Imbalance Handling (22%)

```python
split_and_balance(df)
```

**Split:** 80% training / 20% test, stratified so both sets maintain the 2.5% fraud ratio.

**Why imbalance is a problem:** With 2.5% fraud, a model that predicts "legitimate" for every transaction achieves 97.5% accuracy while catching zero fraud — completely useless. Standard accuracy is a misleading metric here.

**Solution — Oversampling:** The minority class (fraud) is resampled with replacement in the training set to 25% of the majority class size. The test set is **never touched** — it remains the original imbalanced distribution so metrics reflect real-world performance.

---

#### Stage 4 — Training 4 Supervised Models (28% → 78%)

Each model is trained and evaluated independently:

**Random Forest** (`n_estimators=200, max_depth=12, class_weight='balanced'`)  
Builds 200 decision trees in parallel, each trained on a random subset of features and samples. Final prediction is a majority vote. `class_weight='balanced'` automatically adjusts sample weights inversely proportional to class frequency. Does **not** require feature scaling.

**Gradient Boosting** (`n_estimators=150, learning_rate=0.08, max_depth=5, subsample=0.8`)  
Builds trees sequentially — each new tree focuses on the errors of the previous ones. `learning_rate=0.08` controls how much each tree contributes. `subsample=0.8` randomly uses 80% of data per tree to reduce overfitting. Does **not** require feature scaling.

**Logistic Regression** (`C=0.5, class_weight='balanced', max_iter=1000`)  
Fits a linear decision boundary in the 16-dimensional feature space. `C=0.5` applies moderate L2 regularization. **Requires StandardScaler** — sensitive to feature magnitude.

**SVM** (`C=1.0, kernel='rbf', class_weight='balanced', probability=True`)  
Finds the maximum-margin hyperplane separating fraud from legitimate. RBF kernel maps data into a higher-dimensional space to find non-linear boundaries. `probability=True` enables `predict_proba()` via Platt scaling. **Requires StandardScaler** — very sensitive to feature scale.

For each model, the following metrics are computed on the held-out test set:

| Metric | Description |
|---|---|
| **AUC-ROC** | Area under the ROC curve. Measures class separation across all probability thresholds. 1.0 = perfect, 0.5 = random. |
| **F1 Score** | Harmonic mean of precision and recall. Best single metric for imbalanced datasets. |
| **Average Precision** | Area under the Precision-Recall curve. More informative than ROC for highly imbalanced data. |
| **Confusion Matrix** | Counts of True Positives, True Negatives, False Positives, False Negatives. |
| **ROC Curve Points** | (FPR, TPR) pairs downsampled to 200 points for frontend rendering. |
| **PR Curve Points** | (Precision, Recall) pairs for the Precision-Recall chart. |
| **Classification Report** | Per-class precision, recall, F1, and support. |

The model with the highest AUC-ROC is automatically selected as the best model and stored in `STATE["model"]` for inference.

Feature importance is extracted from the Random Forest's `.feature_importances_` attribute — a measure of how much each feature reduces impurity across all 200 trees.

---

#### Stage 5 — Isolation Forest (85%)

```python
IsolationForest(n_estimators=100, contamination=0.025)
```

An **unsupervised** anomaly detector — it receives no fraud labels during training. It works by randomly partitioning the feature space and measuring how quickly each sample is isolated. Fraud transactions, being statistical outliers, tend to require fewer partitions to isolate (shorter path length).

`contamination=0.025` tells the model to expect 2.5% anomalies, matching the actual fraud ratio. Evaluated with F1 against the true test labels as a benchmark against supervised models.

---

#### Stage 6 — Metrics Serialization (92% → 100%)

All results are assembled into a single JSON-serializable dictionary stored in `STATE["metrics"]`. Trained classifier objects (which are not JSON-serializable) are stripped out — the best model stays in `STATE["model"]` separately for inference.

```python
STATE["metrics"] = {
    "best_model":          "Random Forest",
    "models":              { ...per-model metrics... },
    "feature_importance":  { ...top 12 features... },
    "isolation_forest":    { "f1": 0.xxxx },
    "dataset_stats":       { total, fraud, legit, fraud_pct, avg_amounts, avg_hour },
}
```

---

### Step 4 — Frontend Loads Data

Once `GET /api/status` returns `status == "ready"`, the frontend calls `GET /api/metrics` once to fetch the full metrics JSON. This triggers rendering of all 5 pages.

All charts are drawn using the **HTML5 Canvas 2D API directly** — no Chart.js, no D3, no external chart library. Each curve is computed from the (FPR, TPR) or (Precision, Recall) arrays returned by the backend.

---

### Step 5 — Real-Time Prediction (Simulator Page)

When you fill in the transaction form and click "Analyze Transaction":

```
User fills 8 fields in the form
        │
        ▼
JS collects values → POST /api/predict
{ "amount": 1200, "hour": 3, "distance": 450,
  "freq": 8, "mrisk": 0.8, "country": 0, "device": 1, "v1": -2.1 }
        │
        ▼
Flask applies the same feature engineering as training:
  log_amount     = log(1 + 1200)  =  7.09
  is_night       = 1               (hour 3 < 6)
  risk_composite = 0.8 × 1 × (1-0) = 0.8
  high_freq      = 1               (freq 8 > 5)
  far_from_home  = 1               (450 > 100)
        │
        ▼
Builds a 1-row DataFrame with all 16 feature columns
        │
        ▼
best_model.predict_proba(row)[0][1]  →  fraud probability float
        │
        ├── prob >= 0.65  →  tier = "HIGH"
        ├── prob >= 0.35  →  tier = "MEDIUM"
        └── prob <  0.35  →  tier = "LOW"
        │
        ▼
JSON response: { probability, label, tier, pct }
        │
        ▼
Frontend renders: risk percentage · animated gauge · verdict · factor breakdown
```

**Why feature engineering must match at inference time:** The model was trained on transformed features. If you pass raw `amount` instead of `log_amount`, you are feeding a completely different distribution than what the model learned — predictions would be unreliable. Every transformation applied during training must be re-applied identically at inference time. This is a fundamental ML engineering principle.

---

### Step 6 — Live Feed (Feed Page)

Every 1,200ms the frontend calls `GET /api/simulate_stream`. Flask generates one random transaction server-side with statistically realistic distributions (4% fraud rate), assigns a risk tier, and returns it as JSON. The frontend prepends a new row to the transaction table and updates running counters for total transactions, flagged count, fraud rate, average risk score, and throughput per minute.

This simulates what a real-time monitoring system would look like when connected to a live payment processor stream such as Stripe Radar or a bank's internal transaction API.

---

## API Reference

| Endpoint | Method | Request Body | Response |
|---|---|---|---|
| `/` | GET | — | Serves `index.html` |
| `/api/train` | POST | — | `{ ok: true }` — starts training thread |
| `/api/status` | GET | — | `{ status, progress, msg, error }` |
| `/api/metrics` | GET | — | Full metrics JSON |
| `/api/predict` | POST | `{ amount, hour, distance, freq, mrisk, country, device, v1 }` | `{ probability, label, tier, pct }` |
| `/api/simulate_stream` | GET | — | One random transaction with risk score |

---

## Dashboard Pages

| Page | Contents |
|---|---|
| **Overview** | KPI cards · ROC curves · Precision-Recall curves · Confusion matrix · Dataset statistics |
| **Models** | Leaderboard table with precision, recall, F1, AUC per model · AUC and F1 bar charts |
| **Features** | Animated importance bars · Radar chart of top 8 features · Engineering reference table |
| **Simulator** | Transaction form → live prediction → risk card + gauge + factor-by-factor breakdown |
| **Live Feed** | Streaming transaction table · Fraud rate · Average risk · High-risk alert counter · Throughput |

---

## The 16 Model Features

| # | Feature | Type | Description |
|---|---|---|---|
| 1 | `log_amount` | Engineered | Log-normalized transaction amount |
| 2 | `hour` | Raw | Hour of day (0–23) |
| 3 | `is_night` | Engineered | 1 if hour < 6 or ≥ 22 |
| 4 | `V1` | Behavioral | Anonymized PCA component 1 |
| 5 | `V2` | Behavioral | Anonymized PCA component 2 |
| 6 | `V3` | Behavioral | Anonymized PCA component 3 |
| 7 | `V4` | Behavioral | Anonymized PCA component 4 |
| 8 | `V5` | Behavioral | Anonymized PCA component 5 |
| 9 | `distance_from_home` | Raw | Distance from cardholder's home (km) |
| 10 | `transactions_last_24h` | Raw | Transaction frequency in past 24 hours |
| 11 | `merchant_risk_score` | Raw | Merchant risk rating (0.0–1.0) |
| 12 | `country_match` | Raw | 1 if transaction country matches home country |
| 13 | `new_device` | Raw | 1 if transaction from an unrecognized device |
| 14 | `risk_composite` | Engineered | `mrisk × new_device × (1 − country_match)` |
| 15 | `high_freq` | Engineered | 1 if transactions_last_24h > 5 |
| 16 | `far_from_home` | Engineered | 1 if distance_from_home > 100 km |

---

## Threading Architecture

```
python app.py
│
├── Main Thread
│     └── Flask HTTP server — handles all incoming HTTP requests
│
├── Browser Thread (daemon)
│     └── Sleeps 1.2s → opens http://localhost:5000 → exits
│
└── Training Thread (daemon)
      └── run_pipeline()
            ├── generate_dataset()       [5%  → 12%]
            ├── engineer_features()      [18%]
            ├── split_and_balance()      [22%]
            ├── train_all_models()       [28% → 85%]
            ├── serialize metrics        [92%]
            └── STATE["status"] = "ready" [100%]
```

The training thread and request-handling thread share the `STATE` dictionary. Python's GIL ensures that simple dict reads and writes are atomic, so no locks are needed for this use case.

---

## GitHub Repository Setup

```bash
git init
git add .
git commit -m "feat: AI fraud detection system — HexSoftwares Internship Task 3"
git remote add origin https://github.com/YOUR_USERNAME/HexSoftwares_AI_Fraud_Detection.git
git push -u origin main
```


---

## LinkedIn Post Checklist

- [ ] Share internship status mentioning `@HexSoftwares`
- [ ] Record a screen capture of the dashboard (Overview + Simulator pages recommended)
- [ ] Post completion update with video and GitHub repository link

---

*HexSoftwares Internship Program · Innovate | Connect | Inspire*