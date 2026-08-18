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
from typing import List, Optional

# Ensure parent directory is in sys.path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from api.schemas import (
    LoanApplicationInput,
    UnderwritingResponse,
    RiskFactor,
    HealthResponse,
    ChatMessageInput,
    ChatMessageResponse
)
from database.db_manager import save_application, fetch_all_applications, get_portfolio_stats

# 1. Initialize FastAPI Application
app = FastAPI(
    title="🏦 Apex Credit Risk Underwriting API",
    description="Production-grade AI microservice for loan default risk prediction, credit scoring (300-850), Explainable AI underwriting decisions, and Conversational Financial AI.",
    version="1.1.0",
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

# 4. Chatbot Response Engine
def process_chat_query(query: str, ctx: Optional[dict] = None) -> ChatMessageResponse:
    q = query.lower()
    ctx = ctx or {}
    
    score = ctx.get("credit_score", 720)
    decision = ctx.get("underwriting_decision", "APPROVED")
    util = ctx.get("credit_utilization", 0.30)
    dti = ctx.get("loan_percent_income", 0.35)
    income = ctx.get("person_income", 800000)
    max_safe = ctx.get("recommended_limit", 450000)
    
    # 1. Score Improvement
    if any(w in q for w in ["improve", "increase", "boost", "better score", "raise"]):
        reply = (
            f"📈 **Action Plan to Boost Your Credit Score (Current: {score}/850):**\n\n"
            f"1. **Lower Credit Card Utilization:** Your current utilization is **{int(util*100)}%**. Bringing this below **30%** can add +30 to +50 points within 60 days.\n"
            f"2. **Maintain On-Time Payments:** Ensure 100% on-time EMI and bill clearance. Delinquency history causes the steepest score drop.\n"
            f"3. **Avoid Multiple Hard Inquiries:** Do not apply for multiple loans simultaneously across different apps.\n"
            f"4. **Keep Older Credit Accounts Active:** Credit history length positively influences 15% of your score."
        )
        actions = ["How does credit utilization work?", "What documents are required?", "Calculate ideal loan amount"]
        intent = "score_improvement"

    # 2. Rejection / Review Explanation
    elif any(w in q for w in ["why rejected", "rejection", "decline", "why review", "reason"]):
        if decision == "REJECTED":
            reply = (
                f"❌ **Understanding Your Rejection Reasons (Credit Score: {score}):**\n\n"
                f"Your application did not meet the automated threshold (700+). The main contributing factors were:\n"
                f"• **High Debt/Loan Ratio:** Your requested loan ratio is **{int(dti*100)}%** of annual income.\n"
                f"• **Credit Utilization:** Operating at **{int(util*100)}%** revolving credit usage.\n\n"
                f"💡 **Recommended Next Step:** Consider applying for a lower amount (e.g., up to ₹{max_safe:,.0f}) or adding a creditworthy co-applicant."
            )
        elif decision == "CONDITIONAL_REVIEW":
            reply = (
                f"⚠️ **Why is Your Application in Manual Review? (Score: {score}):**\n\n"
                f"You are in our Near-Prime tier (580–699). While your profile is promising, our underwriting policy requires:\n"
                f"1. Recent 6 months bank account statement verifying monthly salary credits.\n"
                f"2. Form 16 / ITR acknowledgement.\n"
                f"3. Verification of current employer stability."
            )
        else:
            reply = f"✅ Good news! Your current application profile is **APPROVED** with a prime credit score of **{score}**."
        actions = ["How to improve my score?", "What is maximum safe limit?", "Contact loan officer"]
        intent = "decision_explanation"

    # 3. DTI and Financial Ratios
    elif any(w in q for w in ["dti", "debt to income", "ratio", "utilization"]):
        reply = (
            f"📊 **Financial Metric Breakdown:**\n\n"
            f"• **Debt-to-Income (DTI):** The percentage of your monthly income dedicated to debt payments. "
            f"Lenders prefer DTI under **35-40%**. Your current application DTI is **{int(dti*100)}%**.\n"
            f"• **Credit Utilization:** The proportion of your credit card limit in use. Keeping it under **30%** signals disciplined credit management."
        )
        actions = ["How can I reduce my DTI?", "How to boost credit score?"]
        intent = "metric_explanation"

    # 4. Safe Loan Limit & Salary Query
    elif any(w in q for w in ["how much loan", "eligibility", "maximum limit", "safe amount", "limit"]):
        reply = (
            f"💰 **Estimated Loan Eligibility on ₹{income:,.0f} Annual Salary:**\n\n"
            f"Based on our dual-stage XGBoost regression engine, your **Maximum Recommended Safe Loan Amount is ₹{max_safe:,.0f}**.\n\n"
            f"Borrowing within this limit keeps your monthly EMI under 20% of your take-home pay, ensuring zero default risk."
        )
        actions = ["Calculate monthly EMI", "Check approval status", "How to increase limit?"]
        intent = "loan_eligibility"

    # 5. Documents & Application Steps
    elif any(w in q for w in ["document", "kyc", "papers", "apply", "requirement"]):
        reply = (
            f"📋 **Mandatory Documents for Instant Loan Disbursal:**\n\n"
            f"1. **Identity Proof:** Aadhaar Card / Passport / Voter ID.\n"
            f"2. **Income Verification:** Last 3 months payslips or 2 years ITR for self-employed.\n"
            f"3. **Bank Records:** Last 6 months bank statement in PDF.\n"
            f"4. **Current Address Proof:** Utility bill / Rental agreement."
        )
        actions = ["What is the interest rate?", "How long does approval take?"]
        intent = "documents_needed"

    # 6. Default Fallback
    else:
        reply = (
            f"👋 Hello! I am the **Apex AI Financial Underwriting Assistant**.\n\n"
            f"I can help you understand your loan assessment, explain credit scores, or optimize your approval chances. "
            f"You can ask me:\n"
            f"• *'Why was my loan application flagged for review?'*\n"
            f"• *'How can I improve my credit score from {score} to 800?'*\n"
            f"• *'What is the maximum loan I can get on my salary?'*\n"
            f"• *'What is Debt-to-Income (DTI) ratio?'*"
        )
        actions = ["Why was I reviewed/rejected?", "How to improve my score?", "What is my maximum safe loan?"]
        intent = "general_faq"
        
    return ChatMessageResponse(
        reply=reply,
        suggested_actions=actions,
        intent_detected=intent
    )

# 5. REST API Endpoints

@app.get("/", tags=["General"])
def root_info():
    return {
        "message": "Welcome to Apex Credit Risk & Loan Underwriting API",
        "documentation": "/docs",
        "health_check": "/api/v1/health",
        "chat_assistant": "/api/v1/chat-assistant",
        "developer": "Mona Kumari"
    }

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check():
    return HealthResponse(
        status="ACTIVE",
        version="1.1.0",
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

@app.post("/api/v1/chat-assistant", response_model=ChatMessageResponse, tags=["Conversational AI"])
def chat_assistant_endpoint(payload: ChatMessageInput):
    """Context-aware conversational assistant to answer financial, score, and rejection queries."""
    return process_chat_query(payload.user_query, payload.applicant_context)

@app.get("/api/v1/portfolio-analytics", tags=["Reporting"])
def get_portfolio_overview():
    return get_portfolio_stats()
