"""
utils.py — Shared preprocessing and business logic helpers.

Also defines ThresholdClassifier here so that joblib.load() can always
resolve the class from `backend.utils` regardless of which script saved
or loads the model.pkl artefact.
"""

import numpy as np
import joblib
import os
from sklearn.base import BaseEstimator, ClassifierMixin


# ─── Threshold wrapper ─────────────────────────────────────────────────────────
class ThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a probabilistic classifier and applies a custom decision threshold."""
    def __init__(self, estimator, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.classes_ = self.estimator.classes_
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def predict(self, X):
        proba = self.estimator.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")

# ─── Column definitions (must match training) ──────────────────────────────────
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# ─── Binary yes/no and known categories ───────────────────────────────────────
BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}

MULTI_CATEGORIES = {
    "MultipleLines":      ["No phone service", "No", "Yes"],
    "InternetService":    ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":     ["No internet service", "No", "Yes"],
    "OnlineBackup":       ["No internet service", "No", "Yes"],
    "DeviceProtection":   ["No internet service", "No", "Yes"],
    "TechSupport":        ["No internet service", "No", "Yes"],
    "StreamingTV":        ["No internet service", "No", "Yes"],
    "StreamingMovies":    ["No internet service", "No", "Yes"],
    "Contract":           ["Month-to-month", "One year", "Two year"],
    "PaymentMethod":      ["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"],
}


def load_artifacts():
    """Load and return (model, scaler, feature_names) from models/ directory."""
    model        = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
    scaler       = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    return model, scaler, feature_names


def preprocess_input(data: dict, scaler, feature_names: list) -> np.ndarray:
    """
    Convert a raw JSON dict (from the frontend form) into a scaled numpy array
    that matches the training feature order.
    """
    row = {}

    # Numeric
    for col in NUMERIC_COLS:
        row[col] = float(data.get(col, 0))

    # Binary categorical
    for col in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        val = data.get(col, "No")
        row[col] = BINARY_MAP.get(val, 0)

    # SeniorCitizen already 0/1
    row["SeniorCitizen"] = int(data.get("SeniorCitizen", 0))

    # One-hot encode multi-category columns
    for col, categories in MULTI_CATEGORIES.items():
        val = data.get(col, categories[0])
        for cat in categories:
            key = f"{col}_{cat}"
            row[key] = 1 if val == cat else 0

    # Build array in exact feature order
    vec = [row.get(f, 0) for f in feature_names]
    arr = np.array(vec, dtype=float).reshape(1, -1)

    # Scale numeric columns by position
    num_indices = [feature_names.index(c) for c in NUMERIC_COLS if c in feature_names]
    arr[:, num_indices] = scaler.transform(arr[:, num_indices])

    return arr


def get_risk_tier(probability: float) -> dict:
    """Map churn probability to a risk tier with a business recommendation."""
    if probability >= 0.70:
        return {
            "tier":   "High",
            "color":  "#EF4444",
            "icon":   "🔴",
            "action": "Reach out now — don't wait",
            "recommendation": (
                "This one's urgent. They're very likely to leave, so the sooner you "
                "reach out, the better. A personal call, a discount on a longer contract, "
                "or even just asking how things are going can make a real difference at this stage."
            ),
        }
    elif probability >= 0.40:
        return {
            "tier":   "Medium",
            "color":  "#F59E0B",
            "icon":   "🟡",
            "action": "Keep them engaged",
            "recommendation": (
                "They're not in crisis mode yet, but worth keeping an eye on. "
                "A well-timed email showing them features they haven't tried, "
                "or a short survey asking for feedback, can go a long way before they start shopping around."
            ),
        }
    else:
        return {
            "tier":   "Low",
            "color":  "#10B981",
            "icon":   "🟢",
            "action": "They're happy — keep it that way",
            "recommendation": (
                "Good news — this customer looks solid. They're not going anywhere anytime soon. "
                "That said, it's worth the occasional check-in. Happy customers also make great "
                "referrers, so consider inviting them into a loyalty or referral programme."
            ),
        }


def generate_text_explanation(shap_values: list, feature_names: list) -> str:
    """Return a plain-English summary of the top SHAP drivers."""
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    top = pairs[:3]

    push_up   = [fname.replace("_", " ").replace("  ", " ").title() for fname, fval in top if fval > 0]
    push_down = [fname.replace("_", " ").replace("  ", " ").title() for fname, fval in top if fval < 0]

    parts = []
    if push_up:
        joined = ", ".join(f"**{f}**" for f in push_up)
        parts.append(f"The biggest things pushing the risk up are {joined}.")
    if push_down:
        joined = ", ".join(f"**{f}**" for f in push_down)
        parts.append(f"On the other hand, {joined} {'are' if len(push_down) > 1 else 'is'} working in their favour.")
    if not parts:
        parts.append("The model didn't find one clear driver — several small factors are all adding up.")

    return " ".join(parts)
