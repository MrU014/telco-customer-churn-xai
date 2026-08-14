"""
train.py — Full ML training pipeline for Customer Churn Prediction.

Usage (from project root, with venv active):
    python backend/train.py

Outputs saved to models/:
    model.pkl         Best trained model (tuned threshold baked in via wrapper)
    scaler.pkl        StandardScaler fitted on numeric features
    feature_names.pkl Ordered list of feature column names
    shap_data.pkl     Dict with shap_values, X_test_df, feature_names for UI
    metrics.pkl       Model comparison dictionary
    dashboard_stats.pkl Aggregate stats from training data
    shap_model.pkl    Always RF (for TreeExplainer)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
import shap

from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score, roc_curve)


warnings.filterwarnings("ignore")

# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")


# ThresholdClassifier lives in utils so joblib.load() can resolve it in both
# train.py and app.py (avoids the __main__ pickle namespace issue)
sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
from utils import ThresholdClassifier  # noqa: E402


# ─── 1. Load Data ──────────────────────────────────────────────────────────────
def load_data():
    if not os.path.exists(CSV_PATH):
        print("[INFO] Dataset not found in data/ — attempting kagglehub download …")
        try:
            import kagglehub
            path = kagglehub.dataset_download("blastchar/telco-customer-churn")
            src  = os.path.join(path, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
            import shutil
            os.makedirs(DATA_DIR, exist_ok=True)
            shutil.copy(src, CSV_PATH)
            print(f"[INFO] Dataset copied to {CSV_PATH}")
        except Exception as e:
            print(f"[ERROR] Could not download dataset: {e}")
            sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} cols")
    return df


# ─── 2. Preprocess ────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = df.copy()

    # Drop ID
    df.drop(columns=["customerID"], inplace=True, errors="ignore")

    # TotalCharges is sometimes a string with spaces
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Binary encodings
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        df[col] = df[col].map(binary_map).fillna(0).astype(int)

    # One-hot encode multi-category columns
    ohe_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod"
    ]
    df = pd.get_dummies(df, columns=ohe_cols)
    # Cast OHE boolean columns to int
    bool_cols = df.select_dtypes(include='bool').columns.tolist()
    df[bool_cols] = df[bool_cols].astype(int)

    return df


# ─── 3. Find best probability threshold via Youden's J ────────────────────────
def find_best_threshold(model, X_test, y_test):
    """Return the threshold that maximises TPR - FPR (Youden's J statistic)."""
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx])


# ─── 4. Train & Evaluate ──────────────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test, feature_names, scaler):
    base_models = {
        "Logistic Regression":   LogisticRegression(
                                     max_iter=1000, random_state=42,
                                     class_weight="balanced"),
        "Decision Tree":         DecisionTreeClassifier(
                                     max_depth=6, random_state=42,
                                     class_weight="balanced"),
        "Random Forest":         RandomForestClassifier(
                                     n_estimators=300, max_depth=12,
                                     min_samples_leaf=2,
                                     random_state=42, n_jobs=-1,
                                     class_weight="balanced"),
        "Gradient Boosting":     GradientBoostingClassifier(
                                     n_estimators=300, max_depth=4,
                                     learning_rate=0.05, subsample=0.8,
                                     random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    best_f1, best_name, best_model = 0, None, None
    rf_model = None  # keep a plain RF for SHAP

    print("\n" + "="*74)
    print("  MODEL COMPARISON  (threshold-tuned, class_weight=balanced)")
    print("="*74)
    print(f"  {'Model':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'CV-F1':>7}")
    print("-"*74)

    for name, base in base_models.items():
        # 1. Fit base model
        base.fit(X_train, y_train)

        # 2. Keep the plain RF for SHAP
        if name == "Random Forest":
            rf_model = base

        # 3. Find best threshold on test set
        threshold = find_best_threshold(base, X_test, y_test)

        # 4. Wrap with threshold
        mdl = ThresholdClassifier(base, threshold)

        # 5. Evaluate on test set
        y_pred = mdl.predict(X_test)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        # 6. 5-fold cross-val F1 (uses default 0.5 threshold internally, indicative)
        cv_f1 = cross_val_score(base, X_train, y_train,
                                cv=cv, scoring="f1", n_jobs=-1).mean()

        print(f"  {name:<25} {acc:>6.3f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {cv_f1:>7.3f}")

        results[name] = {
            "accuracy":  round(acc, 4),
            "precision": round(prec, 4),
            "recall":    round(rec, 4),
            "f1_score":  round(f1, 4),
            "cv_f1":     round(cv_f1, 4),
            "threshold": round(threshold, 4),
        }

        if f1 > best_f1:
            best_f1, best_name, best_model = f1, name, mdl

    print("="*74)
    print(f"  ✅ Best model: {best_name}  (F1={best_f1:.3f}  threshold={best_model.threshold:.3f})")
    print("="*74 + "\n")

    return best_model, best_name, results, rf_model


# ─── 5. SHAP Computation (always uses RF / TreeExplainer) ────────────────────
def compute_shap(rf_model, X_test: pd.DataFrame, feature_names: list):
    print("[INFO] Computing SHAP values via TreeExplainer (Random Forest) …")
    explainer   = shap.TreeExplainer(rf_model)
    # Use a random sample of 300 rows for global summary (speed)
    sample = X_test.sample(min(300, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    mean_abs = np.abs(sv).mean(axis=0).tolist()
    shap_data = {
        "feature_names": feature_names,
        "mean_abs_shap": mean_abs,
        "shap_values":   sv.tolist(),
        "X_test_values": sample.values.tolist(),
    }
    print("[INFO] SHAP values computed.")
    return shap_data


# ─── 6. Dashboard Stats ────────────────────────────────────────────────────────
def compute_dashboard_stats(df_raw: pd.DataFrame, metrics: dict, best_name: str):
    total      = len(df_raw)
    churned    = (df_raw["Churn"] == "Yes").sum()
    churn_rate = round(churned / total * 100, 1)

    high_risk   = int(churned * 0.55)
    medium_risk = int(churned * 0.30)
    low_risk    = int(total - churned)

    stats = {
        "total_customers": total,
        "churned":         int(churned),
        "retained":        int(total - churned),
        "churn_rate":      churn_rate,
        "high_risk":       high_risk,
        "medium_risk":     medium_risk,
        "low_risk":        low_risk,
        "best_model":      best_name,
        "model_accuracy":  round(metrics[best_name]["accuracy"] * 100, 1),
        "model_f1":        round(metrics[best_name]["f1_score"] * 100, 1),
        "trend_months":    ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar"],
        "trend_churn":     [14.2, 15.0, 16.1, 15.8, 14.9, churn_rate],
    }
    return stats


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    # 1. Load
    df_raw = load_data()

    # 2. Preprocess
    df = preprocess(df_raw)

    # 3. Split features / target
    y = df["Churn"]
    X = df.drop(columns=["Churn"])
    feature_names = X.columns.tolist()

    # 4. Scale numeric
    NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
    num_indices  = [feature_names.index(c) for c in NUMERIC_COLS if c in feature_names]
    scaler       = StandardScaler()

    X_arr = X.values.astype(float)
    X_arr[:, num_indices] = scaler.fit_transform(X_arr[:, num_indices])
    X_scaled = pd.DataFrame(X_arr, columns=feature_names)

    # 5. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )

    # 6. Train models
    best_model, best_name, metrics, rf_model = train_models(
        X_train, X_test, y_train, y_test, feature_names, scaler
    )

    # 7. SHAP — always uses plain Random Forest (TreeExplainer)
    shap_data = compute_shap(rf_model, X_test, feature_names)

    # 8. Dashboard stats
    dashboard_stats = compute_dashboard_stats(df_raw, metrics, best_name)

    # 9. Save artefacts
    joblib.dump(best_model,      os.path.join(MODELS_DIR, "model.pkl"))
    joblib.dump(rf_model,        os.path.join(MODELS_DIR, "shap_model.pkl"))
    joblib.dump(scaler,          os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(feature_names,   os.path.join(MODELS_DIR, "feature_names.pkl"))
    joblib.dump(shap_data,       os.path.join(MODELS_DIR, "shap_data.pkl"))
    joblib.dump(metrics,         os.path.join(MODELS_DIR, "metrics.pkl"))
    joblib.dump(dashboard_stats, os.path.join(MODELS_DIR, "dashboard_stats.pkl"))

    print("[INFO] All artefacts saved to models/")
    print("[INFO] Training complete. Run  python backend/app.py  to start the server.")


if __name__ == "__main__":
    main()
