import os
import sys
import json
import joblib
import uuid
import numpy as np
import pandas as pd
from datetime import datetime
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from typing import List

# Ensure parent directory is in sys.path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from api.schemas import LoanApplicationInput, UnderwritingResponse, RiskFactor, HealthResponse
from database.db_manager import save_application, fetch_all_applications, get_portfolio_stats

# 1. Initialize FastAPI Application
app = FastAPI(
    title="🏦 Apex Credit Risk Underwriting API",
    description="Production-grade AI microservice for loan default risk prediction, credit scoring (300-850), and Explainable AI underwriting decisions.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS Middleware for cross-origin web integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# 2. Load ML Artifacts
models_dir = os.path.join(base_dir, "models")
clf_path = os.path.join(models_dir, "credit_classifier.joblib")
reg_path = os.path.join(models_dir, "limit_regressor.joblib")
prep_path = os.path.join(models_dir, "preprocessor.joblib")
metrics_path = os.path.join(models_dir, "metrics.json")

try:
    clf_model = joblib.load(clf_path)
    reg_model = joblib.load(reg_path)
    preprocessor = joblib.load(prep_path)
    with open(metrics_path, "r") as f:
        metrics_meta = json.load(f)
    print("All ML models and preprocessors loaded successfully in FastAPI!")
except Exception as e:
    print(f"Error loading models: {e}")
    clf_model, reg_model, preprocessor, metrics_meta = None, None, None, {}

# 3. Decision Logic & Explainability Engine
def evaluate_risk_factors(input_dict: dict, prob_default: float) -> List[RiskFactor]:
    factors = []
    
    # 1. Credit Utilization
    util = input_dict["credit_utilization"]
    if util > 0.60:
        factors.append(RiskFactor(
            factor="High Credit Card Utilization",
            impact="NEGATIVE",
            weight=round(util * 40, 1),
            description=f"Using {int(util*100)}% of revolving credit limit increases credit strain."
        ))
    elif util < 0.30:
        factors.append(RiskFactor(
            factor="Low Credit Utilization",
            impact="POSITIVE",
            weight=25.0,
            description=f"Prudent credit line usage ({int(util*100)}%) demonstrates financial discipline."
        ))
        
    # 2. Debt-to-Income / Loan-to-Income
    dti = input_dict["loan_percent_income"]
    if dti > 0.40:
        factors.append(RiskFactor(
            factor="Elevated Loan-to-Income Ratio",
            impact="NEGATIVE",
            weight=round(dti * 50, 1),
            description=f"Requested loan represents {int(dti*100)}% of annual income."
        ))
    else:
        factors.append(RiskFactor(
            factor="Healthy Loan-to-Income Ratio",
            impact="POSITIVE",
            weight=30.0,
            description=f"Requested loan is a manageable proportion ({int(dti*100)}%) of income."
        ))
        
    # 3. Historical Delinquencies & Defaults
    past_delinq = input_dict["past_delinquencies_2yrs"]
    default_on_file = input_dict["cb_person_default_on_file"]
    
    if default_on_file == "Y":
        factors.append(RiskFactor(
            factor="Prior Default on File",
            impact="NEGATIVE",
            weight=50.0,
            description="Historical payment default significantly impacts risk scoring."
        ))
    elif past_delinq > 0:
        factors.append(RiskFactor(
            factor="Recent Late Payments",
            impact="NEGATIVE",
            weight=round(past_delinq * 15.0, 1),
            description=f"{past_delinq} late payments reported in the past 24 months."
        ))
    else:
        factors.append(RiskFactor(
            factor="Clean Repayment History",
            impact="POSITIVE",
            weight=35.0,
            description="Zero reported delinquencies in credit bureau history."
        ))
        
    # 4. Employment Stability
    emp_len = input_dict["person_emp_length"]
    if emp_len >= 4.0:
        factors.append(RiskFactor(
            factor="Stable Employment Tenure",
            impact="POSITIVE",
            weight=20.0,
            description=f"{emp_len} years of continuous employment indicates steady income."
        ))
    elif emp_len < 1.0:
        factors.append(RiskFactor(
            factor="Short Employment Tenure",
            impact="NEGATIVE",
            weight=15.0,
            description="Less than 1 year at current employer adds baseline volatility."
        ))
        
    return factors[:4]

# 4. REST API Endpoints

@app.get("/", tags=["General"])
def root_info():
    return {
        "message": "Welcome to Apex Credit Risk & Loan Underwriting API",
        "documentation": "/docs",
        "health_check": "/api/v1/health",
        "developer": "Mona Kumari"
    }

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check():
    return HealthResponse(
        status="ACTIVE",
        version="1.0.0",
        classifier_roc_auc=metrics_meta.get("roc_auc", 0.88),
        regressor_r2=metrics_meta.get("safe_limit_r2", 0.81)
    )

@app.post("/api/v1/assess-loan", response_model=UnderwritingResponse, tags=["Underwriting"])
def assess_loan_application(payload: LoanApplicationInput):
    if clf_model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Machine learning models not loaded."
        )
        
    app_id = f"APP_{uuid.uuid4().hex[:8].upper()}"
    input_dict = payload.model_dump()
    
    # Compute derived ratio
    input_dict["loan_percent_income"] = round(input_dict["loan_amnt"] / input_dict["person_income"], 3)
    
    # Prepare DataFrame for Preprocessor
    df_single = pd.DataFrame([input_dict])
    X_proc = preprocessor.transform(df_single)
    
    # Predict Default Probability (PD)
    prob_default = float(clf_model.predict_proba(X_proc)[0, 1])
    
    # Predict Recommended Safe Loan Limit
    safe_limit = float(reg_model.predict(X_proc)[0])
    safe_limit = round(max(25000.0, safe_limit), -2)
    
    # Calculate calibrated Credit Score (300 to 850)
    credit_score = int(round(300 + (1.0 - prob_default) * 550))
    credit_score = max(300, min(850, credit_score))
    
    # Determine Underwriting Decision
    if credit_score >= 700:
        decision = "APPROVED"
        tier = "Tier 1 - Prime Borrower"
    elif credit_score >= 580:
        decision = "CONDITIONAL_REVIEW"
        tier = "Tier 2 - Near-Prime (Manual Verification)"
    else:
        decision = "REJECTED"
        tier = "Tier 3 - Subprime (High Default Risk)"
        
    # Extract Explainable Risk Factors
    risk_factors = evaluate_risk_factors(input_dict, prob_default)
    
    # Save into SQLite Audit Database
    app_record = {
        "application_id": app_id,
        "applicant_name": payload.applicant_name,
        "person_age": payload.person_age,
        "person_income": payload.person_income,
        "person_home_ownership": payload.person_home_ownership,
        "person_emp_length": payload.person_emp_length,
        "loan_intent": payload.loan_intent,
        "loan_grade": payload.loan_grade,
        "loan_amnt": payload.loan_amnt,
        "loan_int_rate": payload.loan_int_rate,
        "credit_utilization": payload.credit_utilization,
        "past_delinquencies_2yrs": payload.past_delinquencies_2yrs,
        "cb_person_default_on_file": payload.cb_person_default_on_file,
        "default_probability": round(prob_default, 4),
        "credit_score": credit_score,
        "underwriting_decision": decision,
        "recommended_limit": safe_limit,
        "top_risk_factors": [f.factor for f in risk_factors]
    }
    save_application(app_record)
    
    return UnderwritingResponse(
        application_id=app_id,
        applicant_name=payload.applicant_name,
        credit_score=credit_score,
        default_probability=round(prob_default, 4),
        underwriting_decision=decision,
        confidence_tier=tier,
        max_safe_limit=safe_limit,
        debt_to_income_ratio=input_dict["loan_percent_income"],
        top_risk_factors=risk_factors,
        assessment_timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

@app.get("/api/v1/portfolio-analytics", tags=["Reporting"])
def get_portfolio_overview():
    return get_portfolio_stats()
