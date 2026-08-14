"""
visualize.py — Generate all 8 project visualizations.
Run from project root:  python visualize.py
"""

import os, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             precision_recall_curve)
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUT_DIR    = os.path.join(BASE_DIR, "visualizations")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load saved artefacts ───────────────────────────────────────────────────────
model         = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
shap_model    = joblib.load(os.path.join(MODELS_DIR, "shap_model.pkl"))
scaler        = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
shap_data     = joblib.load(os.path.join(MODELS_DIR, "shap_data.pkl"))
metrics       = joblib.load(os.path.join(MODELS_DIR, "metrics.pkl"))

# ── Rebuild full preprocessed dataset (mirrors train.py exactly) ───────────────
df_raw = pd.read_csv(os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
df = df_raw.copy()
df.drop(columns=["customerID"], inplace=True, errors="ignore")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = (df["Churn"] == "Yes").astype(int)

binary_map  = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
for col in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
    df[col] = df[col].map(binary_map).fillna(0).astype(int)

ohe_cols = ["MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
            "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
            "Contract","PaymentMethod"]
df = pd.get_dummies(df, columns=ohe_cols)
df[df.select_dtypes("bool").columns] = df.select_dtypes("bool").astype(int)

y_full = df["Churn"]
X_full = df.drop(columns=["Churn"])

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
num_indices  = [feature_names.index(c) for c in NUMERIC_COLS if c in feature_names]

# Align columns to exact training feature order (fill any missing with 0)
X_aligned = X_full.reindex(columns=feature_names, fill_value=0)
X_arr = X_aligned.values.astype(float)
X_arr[:, num_indices] = scaler.transform(X_arr[:, num_indices])
X_scaled = pd.DataFrame(X_arr, columns=feature_names)

# 80/20 split — same seed as training
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_full, test_size=0.20, random_state=42, stratify=y_full)

# ── Test-set predictions (for confusion matrix, ROC, PR) ─────────────────────
y_pred_test = model.predict(X_test)
y_prob_test = model.predict_proba(X_test)[:, 1]

total   = len(y_full)           # 7043 — full dataset
churned = int(y_full.sum())     # ~1869
n_test  = len(y_test)           # ~1408 — 20% split
print(f"[INFO] Dataset: {total} rows | Test set: {n_test} rows | Churned (test): {int(y_test.sum())}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Confusion Matrix  (test set only — 20% split, ~1408 samples)
# ─────────────────────────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", linewidths=0.5,
            xticklabels=["Predicted: No Churn", "Predicted: Churn"],
            yticklabels=["Actual: No Churn",    "Actual: Churn"], ax=ax,
            annot_kws={"size": 16, "weight": "bold"})
ax.set_title(f"Confusion Matrix  (test set, n={n_test})", fontsize=13, pad=12)
ax.set_xlabel(""); ax.set_ylabel("")
for (r, c), val in np.ndenumerate(cm):
    labels = {(0,0):"True Negative", (0,1):"False Positive",
              (1,0):"False Negative", (1,1):"True Positive"}
    ax.text(c+0.5, r+0.72, labels[(r,c)], ha="center", va="center",
            fontsize=8, color="grey")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("[DONE] confusion_matrix.png")

# ─────────────────────────────────────────────────────────────────────────────
# 2. ROC Curve  (test set only)
# ─────────────────────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob_test)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#6366F1", lw=2.5, label=f"Best Model  AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.08, color="#6366F1")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title(f"ROC Curve  (test set, n={n_test})", fontsize=13)
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_curve.png"), dpi=150)
plt.close()
print("[DONE] roc_curve.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Precision-Recall Curve  (test set only)
# ─────────────────────────────────────────────────────────────────────────────
prec, rec, _ = precision_recall_curve(y_test, y_prob_test)
pr_auc = auc(rec, prec)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(rec, prec, color="#F59E0B", lw=2.5, label=f"AUC = {pr_auc:.3f}")
ax.fill_between(rec, prec, alpha=0.08, color="#F59E0B")
baseline = int(y_test.sum()) / n_test
ax.axhline(baseline, color="grey", linestyle="--", lw=1,
           label=f"Baseline (churn rate {baseline:.2f})")
ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title(f"Precision-Recall Curve  (test set, n={n_test})", fontsize=13)
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "precision_recall.png"), dpi=150)
plt.close()
print("[DONE] precision_recall.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature Importance — Random Forest (top 15)
# ─────────────────────────────────────────────────────────────────────────────
importances = shap_model.feature_importances_
idx = np.argsort(importances)[::-1][:15]
labels = [feature_names[i].replace("_", " ") for i in idx[::-1]]
vals   = importances[idx[::-1]]

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.barh(labels, vals, color="#10B981", edgecolor="white", height=0.65)
for bar, v in zip(bars, vals):
    ax.text(v + 0.001, bar.get_y() + bar.get_height()/2,
            f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("Gini Importance", fontsize=11)
ax.set_title("Top 15 Feature Importances — Random Forest", fontsize=13)
ax.grid(axis="x", alpha=0.3); ax.set_xlim(0, vals.max() + 0.025)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=150)
plt.close()
print("[DONE] feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Model Comparison Chart
# ─────────────────────────────────────────────────────────────────────────────
model_names = list(metrics.keys())
metric_keys = ["accuracy", "precision", "recall", "f1_score"]
colors      = ["#6366F1", "#F59E0B", "#10B981", "#EF4444"]
x = np.arange(len(model_names)); width = 0.18

fig, ax = plt.subplots(figsize=(9, 5))
for i, (mk, col) in enumerate(zip(metric_keys, colors)):
    vals_m = [metrics[m][mk] for m in model_names]
    rects  = ax.bar(x + i * width, vals_m, width,
                    label=mk.replace("_", " ").title(), color=col, edgecolor="white")
    for rect, v in zip(rects, vals_m):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.005,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("Model Comparison — Logistic Regression vs Decision Tree vs Random Forest",
             fontsize=11)
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=150)
plt.close()
print("[DONE] model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. SHAP Summary (Global mean |SHAP| — top 15)
# ─────────────────────────────────────────────────────────────────────────────
mean_abs   = np.array(shap_data["mean_abs_shap"])
feat_names = shap_data["feature_names"]
idx = np.argsort(mean_abs)[::-1][:15]
s_labels = [feat_names[i].replace("_", " ") for i in idx[::-1]]
s_vals   = mean_abs[idx[::-1]]

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.barh(s_labels, s_vals, color="#6366F1", edgecolor="white", height=0.65)
for bar, v in zip(bars, s_vals):
    ax.text(v + 0.0005, bar.get_y() + bar.get_height()/2,
            f"{v:.4f}", va="center", fontsize=8)
ax.set_xlabel("Mean |SHAP value|  (impact on churn probability)", fontsize=11)
ax.set_title("Global SHAP Feature Importance — Random Forest\n"
             f"(based on {min(300, len(y_test))} test samples)", fontsize=12)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=150)
plt.close()
print("[DONE] shap_summary.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. Churn Distribution — full 7043 customers
# ─────────────────────────────────────────────────────────────────────────────
retained = total - churned
fig, ax = plt.subplots(figsize=(5, 5))
wedges, texts, autotexts = ax.pie(
    [retained, churned],
    labels=[f"Retained\n({retained:,})", f"Churned\n({churned:,})"],
    autopct="%1.1f%%",
    colors=["#10B981", "#EF4444"],
    startangle=90,
    wedgeprops=dict(width=0.6, edgecolor="white", linewidth=2),
    textprops={"fontsize": 11}
)
for at in autotexts:
    at.set_fontsize(11); at.set_color("white"); at.set_fontweight("bold")
ax.set_title(f"Churn Distribution  (n={total:,} customers)", fontsize=13, pad=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "churn_distribution.png"), dpi=150)
plt.close()
print("[DONE] churn_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. Correlation Heatmap — numeric features on full dataset
# ─────────────────────────────────────────────────────────────────────────────
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]
corr_df  = df[num_cols].copy()
corr_df.columns = ["Tenure", "Monthly Charges", "Total Charges", "Senior Citizen", "Churn"]

fig, ax = plt.subplots(figsize=(6, 5))
mask = np.triu(np.ones_like(corr_df.corr(), dtype=bool), k=1)  # show full matrix
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            square=True, linewidths=0.5, ax=ax,
            annot_kws={"size": 10},
            vmin=-1, vmax=1)
ax.set_title(f"Correlation Heatmap — Numeric Features  (n={total:,})", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()
print("[DONE] correlation_heatmap.png")

print(f"\n✅  All 8 visualizations saved to: {OUT_DIR}")
