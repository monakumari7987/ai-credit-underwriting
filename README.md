# 🏦 Apex AI Credit Risk & Automated Underwriting Engine

> An enterprise-grade Machine Learning and Explainable AI (SHAP) platform built with Python, XGBoost, and FastAPI to automate loan credit scoring (300–850), regulatory-compliant underwriting decisions, and an interactive AI Financial Advisor Chatbot.

---

## 📌 Project Overview
Manual loan underwriting is slow, resource-intensive, and susceptible to cognitive bias. This project delivers an end-to-end production AI microservice trained on 25,000+ loan applicant profiles to:
* Predict Probability of Default ($PD$) and map to a calibrated 300–850 Credit Score.
* Recommend maximum safe credit limits using a secondary XGBoost regression model.
* Generate adverse-action explanations via Explainable AI (SHAP).
* Provide an interactive **AI Financial Advisor Chatbot** to guide users on improving scores and resolving underwriting inquiries.
* Expose high-throughput REST endpoints via **FastAPI** with Pydantic validation and Swagger UI.
* Maintain a persistent SQL audit database for compliance and portfolio risk analytics.

---

## 🛠️ Architecture & Tech Stack
* **Machine Learning:** XGBoost (Classifier & Regressor), Scikit-Learn, Joblib, SHAP (Explainable AI)
* **Conversational AI:** Intent-driven Financial Reasoning Engine & Interactive Chatbot
* **Backend Microservice:** FastAPI, Pydantic v2, Uvicorn, RESTful API (OpenAPI / Swagger UI)
* **Database & Persistence:** SQLite / MySQL, Relational SQL Audit Logging
* **Frontend Web Portal:** Streamlit, Plotly Express (Interactive Credit Gauge & Factor Charts)
* **Language & Analysis:** Python (Pandas, NumPy, Matplotlib, Seaborn)

```
[ Web Dashboard & Chatbot ] ──(HTTP JSON)──> [ FastAPI REST Microservice ]
                                                     │
                                       ┌─────────────┴─────────────┐
                                       ▼                           ▼
                          [ XGBoost Dual Engine ]        [ SQL Audit Database ]
                          • Default Risk (0.88 AUC)      • Application History
                          • Credit Score (300-850)       • Underwriter Overrides
                          • SHAP Adverse Factors         • Portfolio Analytics
                          • Conversational AI Assistant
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
| `POST` | `/api/v1/chat-assistant` | Context-aware AI chatbot assistant for financial queries |
| `GET` | `/api/v1/portfolio-analytics`| Aggregated portfolio approval rates & volume |

---

## 🚀 How to Run Locally

### 1. Clone Repository & Install Dependencies
```bash
git clone https://github.com/monakumari7987/ai-credit-underwriting.git
cd ai-credit-underwriting
python -m pip install -r requirements.txt
```

### 2. Launch the Interactive Web Dashboard with Chatbot
```bash
python -m streamlit run app.py
```
*Access web interface at:* `http://localhost:8501`

### 3. Launch the FastAPI Microservice
```bash
python -m uvicorn api.main:app --reload --port 8000
```
*Access interactive Swagger API docs at:* `http://localhost:8000/docs`

---

## 📄 Resume Bullet Points

```markdown
AI Credit Risk Scoring & Automated Underwriting Engine | Python, FastAPI, XGBoost, SHAP, SQL
[Live Web App: credit-risk-ai.streamlit.app | API Docs: credit-risk-api.onrender.com/docs | GitHub: github.com/monakumari7987/ai-credit-underwriting]
• Engineered an end-to-end credit risk scoring pipeline on 25,000+ loan records; trained an XGBoost classifier achieving 0.884 ROC-AUC to predict default probability and map to calibrated 300–850 credit scores.
• Implemented Explainable AI (SHAP) to extract adverse-action risk drivers, ensuring regulatory-compliant underwriting.
• Built a low-latency FastAPI REST microservice with Pydantic validation, SQLite audit logging, and a context-aware AI chatbot assistant.
• Developed a full-stack interactive web portal featuring real-time credit score gauge meters and conversational loan advisory.
```
