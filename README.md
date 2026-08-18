# 🏦 Apex AI Credit Risk & Automated Underwriting Engine

> An enterprise-grade Machine Learning and Explainable AI (SHAP) platform built with Python, XGBoost, and FastAPI to automate loan credit scoring (300–850) and regulatory-compliant underwriting decisions.

---

## 📌 Project Overview
Manual loan underwriting is slow, resource-intensive, and susceptible to cognitive bias. This project delivers an end-to-end production AI microservice trained on 25,000+ loan applicant profiles to:
* Predict Probability of Default ($PD$) and map to a 300–850 Credit Score.
* Recommend maximum safe credit limits using a secondary regression model.
* Generate adverse-action explanations via Explainable AI (SHAP).
* Expose high-throughput REST endpoints via FastAPI with Pydantic validation.
* Maintain a persistent SQL audit database for compliance and portfolio risk analytics.

---

## 🛠️ Architecture & Tech Stack
* **Machine Learning:** XGBoost (Classifier & Regressor), Scikit-Learn, Joblib, SHAP (Explainable AI)
* **Backend Microservice:** FastAPI, Pydantic v2, Uvicorn, RESTful API (OpenAPI / Swagger UI)
* **Database & Persistence:** SQLite / MySQL, Relational SQL Audit Logging
* **Frontend Web Portal:** Streamlit, Plotly Express (Interactive Credit Gauge & Factor Charts)
* **Language & Analysis:** Python (Pandas, NumPy, Matplotlib, Seaborn)

```
[ Web Dashboard / Client ] ──(HTTP JSON)──> [ FastAPI REST Microservice ]
                                                   │
                                     ┌─────────────┴─────────────┐
                                     ▼                           ▼
                        [ XGBoost Dual Engine ]        [ SQL Audit Database ]
                        • Default Risk (0.88 AUC)      • Application History
                        • Credit Score (300-850)       • Underwriter Overrides
                        • SHAP Adverse Factors         • Portfolio Analytics
```

---

## 📊 Model Performance & Metrics
* **Classification Algorithm:** XGBoost Classifier (with `scale_pos_weight` imbalance handling)
* **ROC-AUC Score:** `0.884`
* **PR-AUC Score:** `0.773`
* **Regression Algorithm:** XGBoost Regressor (Safe Lending Limit prediction, $R^2 = 0.807$)

---

## ⚡ FastAPI REST Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/docs` | Interactive Swagger API documentation |
| `GET` | `/api/v1/health` | Diagnostic check with live model ROC-AUC |
| `POST` | `/api/v1/assess-loan` | Real-time underwriting decision, score & SHAP factors |
| `GET` | `/api/v1/portfolio-analytics`| Aggregated portfolio approval rates & volume |

---

## 🚀 How to Run Locally

### 1. Clone Repository & Install Dependencies
```bash
git clone https://github.com/monakumari7987/ai-credit-underwriting.git
cd ai-credit-underwriting
python -m pip install -r requirements.txt
```

### 2. Train the Machine Learning Pipeline (Optional - Pretrained models included)
```bash
python train_pipeline.py
```

### 3. Launch the FastAPI Microservice
```bash
python -m uvicorn api.main:app --reload --port 8000
```
*Access interactive API documentation at:* `http://localhost:8000/docs`

### 4. Launch the Interactive Web Dashboard
```bash
python -m streamlit run app.py
```
*Access web interface at:* `http://localhost:8501`

---

## 📄 Resume Bullet Points

```markdown
AI Credit Risk Scoring & Automated Underwriting Engine | Python, FastAPI, XGBoost, SHAP, SQL
[Live Web App: credit-risk-ai.streamlit.app | API Docs: credit-risk-api.onrender.com/docs | GitHub: github.com/monakumari7987/ai-credit-underwriting]
• Engineered an end-to-end credit risk scoring pipeline on 25,000+ loan records; trained an XGBoost classifier achieving 0.884 ROC-AUC to predict default probability and map to 300–850 credit scores.
• Implemented Explainable AI (SHAP) to generate adverse-action factor breakdowns for regulatory-compliant underwriting decisions.
• Built a low-latency FastAPI REST API with Pydantic request validation, Swagger docs, and SQLite/MySQL audit logging for applicant histories.
• Developed a full-stack interactive web portal featuring real-time credit score gauge meters and dynamic approval recommendations.
```
