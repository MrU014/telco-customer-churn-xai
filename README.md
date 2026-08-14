# 📊 Telco Customer Churn Prediction & Explainable AI (XAI) Dashboard

An end-to-end Machine Learning web application designed to predict customer churn in telecommunications using the Telco Customer Churn dataset. Built with **Flask**, **Scikit-Learn**, **SHAP (SHapley Additive exPlanations)**, and a responsive frontend interface.

---

## ✨ Features

- 🔮 **Real-time Churn Prediction**: Predict customer churn risk percentage based on customer demographics, account information, and subscribed services.
- 💡 **Explainable AI (XAI) with SHAP**: Instant local feature attribution showing exactly *why* a specific customer is predicted to churn or stay.
- 🎯 **Risk Tier Categorization**: Automatically categorizes predictions into risk tiers (Low, Medium, High, Critical) with automated retention recommendations.
- 📈 **Model Performance Metrics**: Compare multiple ML models evaluated across accuracy, precision, recall, F1 score, and ROC-AUC.
- 📊 **Rich Visualizations**: Auto-generated publication-ready charts (ROC curves, confusion matrix, SHAP summary plots, correlation heatmaps).
- 🌐 **Interactive Web UI**: Modern, glassmorphism dashboard built with responsive HTML5, CSS3, and JavaScript.

---

## 📁 Repository Structure

```
.
├── backend/
│   ├── app.py              # Flask API server & static file host
│   ├── train.py            # Model training & SHAP explainer generator
│   └── utils.py            # Preprocessing pipelines & risk decision engine
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
├── frontend/
│   ├── index.html          # Interactive prediction tool
│   ├── insights.html       # Global analytics & model comparison dashboard
│   ├── predict.html        # Batch prediction view
│   └── style.css           # Styling & UI theme
├── models/                 # Saved model artefacts (.pkl)
├── visualizations/         # Generated evaluation plots (.png)
├── import.py               # Dataset fetcher script
├── visualize.py            # Automated chart generator script
└── requirements.txt        # Python dependency specifications
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip package manager

### 1. Clone the Repository
```bash
git clone https://github.com/MrU014/telco-customer-churn-xai.git
cd telco-customer-churn-xai
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Application
Start the Flask web server:
```bash
python backend/app.py
```
Open your browser and navigate to:
`http://localhost:5001`

---

## 🛠️ Model Training & Evaluation

To re-train the models and regenerate model artefacts:
```bash
python backend/train.py
```

To regenerate model comparison charts and SHAP summary plots:
```bash
python visualize.py
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/predict` | `POST` | Calculates churn probability, risk tier, and local SHAP feature attributions. |
| `/explain` | `GET` | Returns global mean SHAP feature importance for the dataset. |
| `/metrics` | `GET` | Returns model comparison performance metrics. |
| `/dashboard-data` | `GET` | Provides dataset-level aggregate metrics for the dashboard view. |

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
