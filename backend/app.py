"""
app.py — Flask API for Explainable AI Customer Churn Prediction.

Start with:
    python backend/app.py

Then open:  http://localhost:5000
"""

import os
import sys
import json
import numpy as np
import joblib
import shap

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ─── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODELS_DIR   = os.path.join(BASE_DIR, "models")

sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
from utils import preprocess_input, get_risk_tier, generate_text_explanation

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="/static")
CORS(app)

# ─── Load artefacts at startup ─────────────────────────────────────────────────
print("[INFO] Loading model artefacts …")
model         = joblib.load(os.path.join(MODELS_DIR, "model.pkl"))
shap_model    = joblib.load(os.path.join(MODELS_DIR, "shap_model.pkl"))  # always RF
scaler        = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
shap_data     = joblib.load(os.path.join(MODELS_DIR, "shap_data.pkl"))
metrics       = joblib.load(os.path.join(MODELS_DIR, "metrics.pkl"))
dashboard_stats = joblib.load(os.path.join(MODELS_DIR, "dashboard_stats.pkl"))
explainer     = shap.TreeExplainer(shap_model)
print("[INFO] Artefacts loaded — server ready.")


# ─── Serve Frontend ────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


# ─── API: /predict ────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Preprocess
        X = preprocess_input(data, scaler, feature_names)

        # Predict
        probability = float(model.predict_proba(X)[0][1])
        prediction  = int(model.predict(X)[0])

        # Risk tier + recommendation
        risk_info = get_risk_tier(probability)

        # Local SHAP explanation — handle multiple return formats
        sv = explainer.shap_values(X)
        # Newer shap: returns Explanation object or ndarray (1, n_features, n_classes)
        # Older shap: returns list [class0_arr, class1_arr]
        if hasattr(sv, 'values'):
            sv = sv.values   # unwrap Explanation object
        sv = np.array(sv)
        if sv.ndim == 3:
            local_shap = sv[0, :, 1].tolist()   # (1, n_feat, n_class) → class 1
        elif isinstance(sv, list) or (sv.ndim == 1 and not np.isscalar(sv[0])):
            local_shap = np.array(sv[1])[0].tolist()
        elif sv.ndim == 2:
            local_shap = sv[0].tolist()         # single sample, use as-is
        else:
            local_shap = sv.flatten().tolist()

        # Text explanation (top 3 drivers)
        text_explanation = generate_text_explanation(local_shap, feature_names)

        # Return top 15 features for the bar chart
        pairs = sorted(zip(feature_names, local_shap),
                       key=lambda x: abs(x[1]), reverse=True)[:15]
        chart_features = [p[0].replace("_", " ") for p in pairs]
        chart_values   = [round(float(p[1]), 4) for p in pairs]

        return jsonify({
            "success":          True,
            "probability":      round(probability, 4),
            "prediction":       prediction,
            "risk_tier":        risk_info["tier"],
            "risk_color":       risk_info["color"],
            "risk_icon":        risk_info["icon"],
            "action":           risk_info["action"],
            "recommendation":   risk_info["recommendation"],
            "text_explanation": text_explanation,
            "shap_features":    chart_features,
            "shap_values":      chart_values,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── API: /explain ────────────────────────────────────────────────────────────
@app.route("/explain", methods=["GET"])
def explain():
    """Return global SHAP feature importance (mean |SHAP|)."""
    try:
        names    = shap_data["feature_names"]
        mean_abs = shap_data["mean_abs_shap"]

        # Sort descending, take top 20
        pairs = sorted(zip(names, mean_abs), key=lambda x: x[1], reverse=True)[:20]
        return jsonify({
            "success":       True,
            "feature_names": [p[0].replace("_", " ") for p in pairs],
            "shap_values":   [round(p[1], 4) for p in pairs],
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── API: /metrics ────────────────────────────────────────────────────────────
@app.route("/metrics", methods=["GET"])
def get_metrics():
    """Return model comparison table."""
    try:
        return jsonify({"success": True, "metrics": metrics})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── API: /dashboard-data ─────────────────────────────────────────────────────
@app.route("/dashboard-data", methods=["GET"])
def dashboard_data():
    """Return aggregate stats for the dashboard page."""
    try:
        return jsonify({"success": True, **dashboard_stats})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5001)
