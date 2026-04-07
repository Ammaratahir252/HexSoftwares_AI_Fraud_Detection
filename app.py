
import threading
import webbrowser
import time
import json
import pickle
import os
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from flask import Flask, render_template, jsonify, request
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score, f1_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve,
    classification_report
)
from sklearn.utils import resample

app = Flask(__name__)

# ── Global state ──────────────────────────────────────────────────────────────
STATE = {
    "status": "idle",          # idle | training | ready | error
    "progress": 0,
    "progress_msg": "",
    "metrics": None,
    "model": None,
    "scaler": None,
    "feature_cols": None,
    "error": None,
}

FEATURE_COLS = [
    'log_amount', 'hour', 'is_night', 'V1', 'V2', 'V3', 'V4', 'V5',
    'distance_from_home', 'transactions_last_24h', 'merchant_risk_score',
    'country_match', 'new_device', 'risk_composite', 'high_freq', 'far_from_home'
]

# ── ML Pipeline ───────────────────────────────────────────────────────────────

def set_progress(pct, msg):
    STATE["progress"] = pct
    STATE["progress_msg"] = msg
    print(f"[{pct:3d}%] {msg}")


def generate_dataset(n=12000, fraud_ratio=0.025, seed=42):
    set_progress(5, "Generating synthetic transaction dataset…")
    np.random.seed(seed)
    n_fraud = int(n * fraud_ratio)
    n_legit = n - n_fraud

    def make(count, is_fraud):
        if is_fraud:
            return pd.DataFrame({
                'amount':                np.random.exponential(600, count) + np.random.uniform(100, 3000, count),
                'hour':                  np.random.choice([0,1,2,3,4,22,23], count),
                'V1':                    np.random.normal(-3.8, 1.5, count),
                'V2':                    np.random.normal(2.9,  1.2, count),
                'V3':                    np.random.normal(-4.1, 2.0, count),
                'V4':                    np.random.normal(3.6,  1.0, count),
                'V5':                    np.random.normal(-2.7, 1.5, count),
                'distance_from_home':    np.random.exponential(350, count),
                'transactions_last_24h': np.random.poisson(9, count),
                'merchant_risk_score':   np.random.beta(5, 2, count),
                'country_match':         np.random.binomial(1, 0.25, count),
                'new_device':            np.random.binomial(1, 0.72, count),
                'is_fraud':              1,
            })
        else:
            return pd.DataFrame({
                'amount':                np.random.exponential(90, count) + np.random.uniform(1, 250, count),
                'hour':                  np.random.choice(range(6, 23), count),
                'V1':                    np.random.normal(0.2,  1.0, count),
                'V2':                    np.random.normal(-0.1, 0.8, count),
                'V3':                    np.random.normal(0.3,  1.1, count),
                'V4':                    np.random.normal(0.1,  0.9, count),
                'V5':                    np.random.normal(-0.2, 0.7, count),
                'distance_from_home':    np.random.exponential(18, count),
                'transactions_last_24h': np.random.poisson(2, count),
                'merchant_risk_score':   np.random.beta(2, 8, count),
                'country_match':         np.random.binomial(1, 0.96, count),
                'new_device':            np.random.binomial(1, 0.08, count),
                'is_fraud':              0,
            })

    df = pd.concat([make(n_legit, False), make(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    set_progress(12, f"Dataset ready — {len(df):,} transactions, {n_fraud} fraud ({fraud_ratio*100:.1f}%)")
    return df


def engineer_features(df):
    set_progress(18, "Engineering features…")
    df = df.copy()
    df['log_amount']     = np.log1p(df['amount'])
    df['is_night']       = df['hour'].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    df['risk_composite'] = df['merchant_risk_score'] * df['new_device'] * (1 - df['country_match'])
    df['high_freq']      = (df['transactions_last_24h'] > 5).astype(int)
    df['far_from_home']  = (df['distance_from_home'] > 100).astype(int)
    return df


def split_and_balance(df):
    set_progress(22, "Splitting data and handling class imbalance…")
    X, y = df[FEATURE_COLS], df['is_fraud']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    train_df = pd.concat([Xtr, ytr], axis=1)
    maj = train_df[train_df.is_fraud == 0]
    mino = train_df[train_df.is_fraud == 1]
    mino_up = resample(mino, replace=True, n_samples=len(maj)//4, random_state=42)
    bal = pd.concat([maj, mino_up]).sample(frac=1, random_state=42)
    return bal[FEATURE_COLS], Xte, bal['is_fraud'], yte


def train_all_models(Xtr, Xte, ytr, yte):
    scaler = StandardScaler()
    Xtr_sc = scaler.fit_transform(Xtr)
    Xte_sc = scaler.transform(Xte)

    models_cfg = [
        ("Random Forest",       RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1), False),
        ("Gradient Boosting",   GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=5, subsample=0.8, random_state=42), False),
        ("Logistic Regression", LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=42), True),
        ("SVM",                 SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True, random_state=42), True),
    ]

    results = {}
    steps = [28, 45, 62, 78]

    for i, (name, clf, use_scaled) in enumerate(models_cfg):
        set_progress(steps[i], f"Training {name}…")
        Xt = Xtr_sc if use_scaled else Xtr
        Xe = Xte_sc if use_scaled else Xte
        clf.fit(Xt, ytr)
        yp  = clf.predict(Xe)
        ypr = clf.predict_proba(Xe)[:, 1]
        fpr, tpr, _ = roc_curve(yte, ypr)
        pr, rc, _   = precision_recall_curve(yte, ypr)
        cm = confusion_matrix(yte, yp)
        results[name] = {
            "auc":            round(roc_auc_score(yte, ypr), 4),
            "f1":             round(f1_score(yte, yp), 4),
            "avg_precision":  round(average_precision_score(yte, ypr), 4),
            "cm":             cm.tolist(),
            "fpr":            fpr[::max(1, len(fpr)//200)].tolist(),
            "tpr":            tpr[::max(1, len(tpr)//200)].tolist(),
            "pr":             pr[::max(1, len(pr)//200)].tolist(),
            "rc":             rc[::max(1, len(rc)//200)].tolist(),
            "report":         classification_report(yte, yp, output_dict=True),
            "clf":            clf,
        }

    # Feature importance from RF
    rf = results["Random Forest"]["clf"]
    importance = {col: float(v) for col, v in zip(FEATURE_COLS, rf.feature_importances_)}

    # Isolation Forest
    set_progress(85, "Training Isolation Forest anomaly detector…")
    iso = IsolationForest(n_estimators=100, contamination=0.025, random_state=42)
    iso.fit(Xtr)
    iso_pred = (iso.predict(Xte) == -1).astype(int)
    iso_f1   = round(f1_score(yte, iso_pred), 4)

    return results, scaler, importance, iso_f1, yte.tolist()


def run_pipeline():
    try:
        STATE["status"]  = "training"
        STATE["error"]   = None

        df               = generate_dataset()
        df               = engineer_features(df)
        Xtr, Xte, ytr, yte = split_and_balance(df)
        results, scaler, importance, iso_f1, y_test = train_all_models(Xtr, Xte, ytr, yte)

        set_progress(92, "Computing final metrics…")
        best_name = max(results, key=lambda k: results[k]["auc"])

        serializable = {}
        for name, r in results.items():
            serializable[name] = {k: v for k, v in r.items() if k != "clf"}

        dataset_stats = {
            "total":             int(len(df)),
            "fraud":             int(df['is_fraud'].sum()),
            "legit":             int((df['is_fraud'] == 0).sum()),
            "fraud_pct":         round(df['is_fraud'].mean() * 100, 2),
            "avg_fraud_amount":  round(df[df.is_fraud==1]['amount'].mean(), 2),
            "avg_legit_amount":  round(df[df.is_fraud==0]['amount'].mean(), 2),
            "avg_fraud_hour":    round(df[df.is_fraud==1]['hour'].mean(), 1),
        }

        importance_sorted = dict(sorted(importance.items(), key=lambda x: -x[1])[:12])

        STATE["metrics"] = {
            "best_model":        best_name,
            "models":            serializable,
            "feature_importance": importance_sorted,
            "isolation_forest":  {"f1": iso_f1},
            "dataset_stats":     dataset_stats,
            "y_test":            y_test,
        }

        # Store best model
        STATE["model"]        = results[best_name]["clf"]
        STATE["scaler"]       = scaler
        STATE["feature_cols"] = FEATURE_COLS

        set_progress(100, "All models trained and ready.")
        STATE["status"] = "ready"

    except Exception as e:
        import traceback
        STATE["status"] = "error"
        STATE["error"]  = str(e)
        print(traceback.format_exc())


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify({
        "status":   STATE["status"],
        "progress": STATE["progress"],
        "msg":      STATE["progress_msg"],
        "error":    STATE["error"],
    })


@app.route("/api/train", methods=["POST"])
def api_train():
    if STATE["status"] == "training":
        return jsonify({"ok": False, "msg": "Already training"}), 400
    # Reset
    STATE["status"]   = "idle"
    STATE["progress"] = 0
    STATE["metrics"]  = None
    t = threading.Thread(target=run_pipeline, daemon=True)
    t.start()
    return jsonify({"ok": True})


@app.route("/api/metrics")
def api_metrics():
    if STATE["metrics"] is None:
        return jsonify({"error": "Not trained yet"}), 404
    return jsonify(STATE["metrics"])


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if STATE["model"] is None:
        return jsonify({"error": "Model not trained yet"}), 400
    body = request.json
    try:
        amount    = float(body.get("amount", 100))
        hour      = int(body.get("hour", 12))
        dist      = float(body.get("distance", 10))
        freq      = int(body.get("freq", 2))
        mrisk     = float(body.get("mrisk", 0.2))
        country   = int(body.get("country", 1))
        device    = int(body.get("device", 0))
        v1        = float(body.get("v1", 0.0))
        v2        = float(body.get("v2", 0.0))
        v3        = float(body.get("v3", 0.0))

        log_amount     = float(np.log1p(amount))
        is_night       = 1 if hour < 6 or hour >= 22 else 0
        risk_composite = mrisk * device * (1 - country)
        high_freq      = 1 if freq > 5 else 0
        far_from_home  = 1 if dist > 100 else 0

        row = pd.DataFrame([[
            log_amount, hour, is_night, v1, v2, v3, 0.0, 0.0,
            dist, freq, mrisk, country, device,
            risk_composite, high_freq, far_from_home
        ]], columns=FEATURE_COLS)

        prob  = float(STATE["model"].predict_proba(row)[0][1])
        label = int(STATE["model"].predict(row)[0])

        # Risk tier
        if prob >= 0.65:   tier = "HIGH"
        elif prob >= 0.35: tier = "MEDIUM"
        else:              tier = "LOW"

        return jsonify({
            "probability": round(prob, 4),
            "label":       label,
            "tier":        tier,
            "pct":         round(prob * 100, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/simulate_stream")
def api_simulate_stream():
    """Returns one simulated transaction for the live feed."""
    import random
    is_fraud  = random.random() < 0.04
    merchants = ["Stripe Payment","Amazon AWS","PayPal Transfer","Visa Direct","SWIFT Wire",
                 "Coinbase Pro","Revolut","Wise Transfer","Square POS","Adyen Gateway"]
    countries = ["US","UK","DE","FR","PK","NG","BR","RU","CN","SG"]
    amount    = round(np.random.exponential(600 if is_fraud else 90) + (300 if is_fraud else 20), 2)
    hour      = random.choice([0,1,2,3] if is_fraud else list(range(7,22)))
    risk      = round(random.uniform(0.65, 0.98) if is_fraud else random.uniform(0.02, 0.32), 3)
    return jsonify({
        "id":       f"TXN-{''.join([str(random.randint(0,9)) for _ in range(10)])}",
        "merchant": random.choice(merchants),
        "amount":   amount,
        "country":  random.choice(countries),
        "hour":     hour,
        "risk":     risk,
        "tier":     "HIGH" if risk >= 0.65 else ("MEDIUM" if risk >= 0.35 else "LOW"),
        "is_fraud": is_fraud,
        "ts":       time.strftime("%H:%M:%S"),
    })


# ── Entry point ───────────────────────────────────────────────────────────────

def open_browser():
    time.sleep(1.2)
    webbrowser.open("http://localhost:5000")


if __name__ == "__main__":
    print("\n" + "━"*52)
    print("  🛡  FraudShield AI — HexSoftwares Internship #3")
    print("━"*52)
    print("  Starting server at http://localhost:5000")
    print("  Browser will open automatically…")
    print("━"*52 + "\n")
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=False, port=5000, use_reloader=False)
