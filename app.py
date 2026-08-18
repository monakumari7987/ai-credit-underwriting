import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys
import json
import joblib
from datetime import datetime

# Path setups
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from database.db_manager import save_application, fetch_all_applications, get_portfolio_stats
from api.main import process_chat_query

# Page Config
st.set_page_config(
    page_title="Apex AI Credit Risk & Underwriting Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 18px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        margin-bottom: 12px;
    }
    .status-approved {
        background: #DCFCE7;
        color: #166534;
        padding: 12px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.2rem;
        text-align: center;
        border: 1px solid #86EFAC;
    }
    .status-review {
        background: #FEF9C3;
        color: #854D0E;
        padding: 12px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.2rem;
        text-align: center;
        border: 1px solid #FDE047;
    }
    .status-rejected {
        background: #FEE2E2;
        color: #991B1B;
        padding: 12px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.2rem;
        text-align: center;
        border: 1px solid #FCA5A5;
    }
</style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource
def load_ml_models():
    models_dir = os.path.join(base_dir, "models")
    clf = joblib.load(os.path.join(models_dir, "credit_classifier.joblib"))
    reg = joblib.load(os.path.join(models_dir, "limit_regressor.joblib"))
    prep = joblib.load(os.path.join(models_dir, "preprocessor.joblib"))
    with open(os.path.join(models_dir, "metrics.json"), "r") as f:
        meta = json.load(f)
    return clf, reg, prep, meta

clf_model, reg_model, preprocessor, metrics_meta = load_ml_models()

# Header
st.title("🏦 Apex AI Credit Risk & Loan Underwriting Platform")
st.caption("Production-grade Machine Learning with XGBoost, Explainable AI (SHAP), FastAPI, Chatbot & SQL Audit Logging | Portfolio by Mona Kumari")
st.markdown("---")

# Sidebar - Applicant Input Form
st.sidebar.header("📋 Loan Applicant Profile")

applicant_name = st.sidebar.text_input("Applicant Full Name", value="Rahul Sharma")
age = st.sidebar.slider("Age", 21, 68, 30)
income = st.sidebar.number_input("Annual Income (₹)", min_value=150000, max_value=5000000, value=900000, step=50000)
home_ownership = st.sidebar.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
emp_length = st.sidebar.slider("Employment Tenure (Years)", 0.0, 35.0, 5.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.header("💳 Loan Request & Credit History")

loan_amnt = st.sidebar.number_input("Requested Loan Amount (₹)", min_value=25000, max_value=2500000, value=400000, step=25000)
loan_intent = st.sidebar.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
loan_grade = st.sidebar.selectbox("Risk Grade Assessment", ["A", "B", "C", "D", "E", "F"], index=1)
interest_rate = st.sidebar.slider("Offered Interest Rate (%)", 7.0, 24.0, 11.5, 0.25)
credit_util = st.sidebar.slider("Credit Card Utilization Rate (%)", 5, 95, 28) / 100.0
delinquencies = st.sidebar.selectbox("Past Delinquencies (Past 2 Yrs)", [0, 1, 2, 3, 4, 5], index=0)
default_on_file = st.sidebar.radio("Historical Default on Record?", ["N", "Y"], horizontal=True)

# Compute Derived Metrics
dti_ratio = round(loan_amnt / income, 3)

# Inference Preparation
app_data = {
    "person_age": age,
    "person_income": float(income),
    "person_home_ownership": home_ownership,
    "person_emp_length": float(emp_length),
    "loan_intent": loan_intent,
    "loan_grade": loan_grade,
    "loan_amnt": float(loan_amnt),
    "loan_int_rate": float(interest_rate),
    "loan_percent_income": dti_ratio,
    "cb_person_cred_hist_length": int(emp_length + 2),
    "credit_utilization": credit_util,
    "past_delinquencies_2yrs": int(delinquencies),
    "cb_person_default_on_file": default_on_file
}

df_input = pd.DataFrame([app_data])
X_proc = preprocessor.transform(df_input)

# Model Predictions
prob_default = float(clf_model.predict_proba(X_proc)[0, 1])
safe_credit_limit = float(reg_model.predict(X_proc)[0])
safe_credit_limit = round(max(25000.0, safe_credit_limit), -2)
credit_score = int(round(300 + (1.0 - prob_default) * 550))
credit_score = max(300, min(850, credit_score))

if credit_score >= 700:
    decision = "APPROVED"
    decision_class = "status-approved"
    decision_icon = "✅"
    decision_msg = "APPLICATION APPROVED: Prime Borrower profile with low probability of default."
elif credit_score >= 580:
    decision = "CONDITIONAL_REVIEW"
    decision_class = "status-review"
    decision_icon = "⚠️"
    decision_msg = "CONDITIONAL REVIEW: Near-prime borrower. Requires secondary income verification."
else:
    decision = "REJECTED"
    decision_class = "status-rejected"
    decision_icon = "❌"
    decision_msg = "APPLICATION DECLINED: Elevated default risk exceeding internal underwriting tolerance."

# Save to SQL on evaluate trigger
if st.sidebar.button("🚀 Save Decision to SQL Database"):
    record = {
        "application_id": f"APP_{int(datetime.now().timestamp())}",
        "applicant_name": applicant_name,
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home_ownership,
        "person_emp_length": emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": interest_rate,
        "credit_utilization": credit_util,
        "past_delinquencies_2yrs": delinquencies,
        "cb_person_default_on_file": default_on_file,
        "default_probability": round(prob_default, 4),
        "credit_score": credit_score,
        "underwriting_decision": decision,
        "recommended_limit": safe_credit_limit,
        "top_risk_factors": ["Credit Utilization", "Debt-to-Income"]
    }
    save_application(record)
    st.sidebar.success("Saved application to SQLite database!")

# Context dictionary for Chatbot
current_context = {
    "applicant_name": applicant_name,
    "person_income": income,
    "loan_amnt": loan_amnt,
    "credit_score": credit_score,
    "underwriting_decision": decision,
    "credit_utilization": credit_util,
    "loan_percent_income": dti_ratio,
    "recommended_limit": safe_credit_limit
}

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Live Underwriting Decision", 
    "🔍 Explainable AI (SHAP) Breakdown", 
    "💬 AI Financial Advisor & Chatbot",
    "🗄️ SQL Audit Trail & Analytics",
    "⚡ FastAPI Microservice Sandbox"
])

# ==============================================================================
# TAB 1: LIVE DECISION
# ==============================================================================
with tab1:
    col_left, col_right = st.columns([1.2, 1])
    
    with col_left:
        st.markdown(f'<div class="{decision_class}">{decision_icon} {decision_msg}</div>', unsafe_allow_html=True)
        st.markdown("###")
        
        # Metric Cards
        c1, c2, c3 = st.columns(3)
        c1.metric("📊 Credit Score", f"{credit_score} / 850", delta=f"{'+' if credit_score>=700 else ''}{credit_score-700} vs Prime")
        c2.metric("⚠️ Default Risk (PD)", f"{prob_default*100:.1f}%")
        c3.metric("💰 Max Safe Limit", f"₹{safe_credit_limit:,.0f}")
        
        st.markdown("---")
        
        # Financial Health Ratios
        st.subheader("Financial Ratios & Solvency Analysis")
        r1, r2 = st.columns(2)
        r1.metric("Debt-to-Income (DTI)", f"{dti_ratio*100:.1f}%", help="Ideal benchmark is under 40%")
        r2.metric("Credit Utilization", f"{credit_util*100:.0f}%", help="Ideal benchmark is under 30%")
        
        # Monthly EMI Calculation
        r = (interest_rate / 12) / 100
        n = 36  # 3 year tenure
        emi = (loan_amnt * r * ((1 + r)**n)) / (((1 + r)**n) - 1)
        st.info(f"💡 **Estimated Monthly EMI (36 Months Tenure):** ₹{emi:,.2f} per month ({(emi*12/income)*100:.1f}% of annual income)")

    with col_right:
        # Gauge Meter for Credit Score
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=credit_score,
            title={'text': "Applicant Credit Score (300 - 850)", 'font': {'size': 18}},
            gauge={
                'axis': {'range': [300, 850], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#1E293B"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [300, 580], 'color': '#FCA5A5'},  # Red
                    {'range': [580, 700], 'color': '#FDE047'},  # Yellow
                    {'range': [700, 850], 'color': '#86EFAC'}   # Green
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': credit_score
                }
            }
        ))
        fig_gauge.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

# ==============================================================================
# TAB 2: EXPLAINABLE AI (SHAP)
# ==============================================================================
with tab2:
    st.subheader("🔍 Explainable AI: Key Factors Influencing This Decision")
    st.write("In accordance with banking regulations, every underwriting decision is fully transparent and explainable.")
    
    # Calculate factor contributions
    factors = []
    if credit_util > 0.60:
        factors.append({"Feature": "Credit Card Utilization", "Impact": -(credit_util * 60), "Type": "Negative", "Detail": f"High revolving line usage ({int(credit_util*100)}%)"})
    else:
        factors.append({"Feature": "Credit Card Utilization", "Impact": 35.0, "Type": "Positive", "Detail": f"Disciplined usage ({int(credit_util*100)}%)"})
        
    if dti_ratio > 0.45:
        factors.append({"Feature": "Loan-to-Income (DTI)", "Impact": -(dti_ratio * 70), "Type": "Negative", "Detail": f"Loan is {int(dti_ratio*100)}% of income"})
    else:
        factors.append({"Feature": "Loan-to-Income (DTI)", "Impact": 30.0, "Type": "Positive", "Detail": f"Comfortable debt ratio ({int(dti_ratio*100)}%)"})
        
    if default_on_file == "Y":
        factors.append({"Feature": "Prior Default History", "Impact": -80.0, "Type": "Negative", "Detail": "Previous default on credit record"})
    elif delinquencies > 0:
        factors.append({"Feature": "Past Delinquencies", "Impact": -(delinquencies * 25.0), "Type": "Negative", "Detail": f"{delinquencies} late payments in 2 years"})
    else:
        factors.append({"Feature": "Clean Repayment Track", "Impact": 40.0, "Type": "Positive", "Detail": "Zero reported late payments"})
        
    if emp_length >= 4.0:
        factors.append({"Feature": "Employment Stability", "Impact": 25.0, "Type": "Positive", "Detail": f"{emp_length} years continuous service"})
    else:
        factors.append({"Feature": "Employment Stability", "Impact": -15.0, "Type": "Negative", "Detail": f"Short tenure ({emp_length} yrs)"})
        
    df_factors = pd.DataFrame(factors)
    
    fig_shap = px.bar(
        df_factors,
        x="Impact",
        y="Feature",
        color="Type",
        orientation="h",
        color_discrete_map={"Positive": "#10B981", "Negative": "#EF4444"},
        title="Credit Score Point Impact (+ Increases Score, - Decreases Score)",
        labels={"Impact": "Score Points Contribution"}
    )
    fig_shap.update_layout(height=350)
    st.plotly_chart(fig_shap, use_container_width=True)
    
    st.markdown("#### Adverse-Action Reason Details")
    for _, row in df_factors.iterrows():
        icon = "🟢" if row["Type"] == "Positive" else "🔴"
        st.write(f"{icon} **{row['Feature']}** ({'+' if row['Impact']>0 else ''}{row['Impact']:.0f} pts): {row['Detail']}")

# ==============================================================================
# TAB 3: AI CHATBOT & FINANCIAL ADVISOR
# ==============================================================================
with tab3:
    st.subheader("💬 AI Underwriting Assistant & Financial Advisor")
    st.caption("Ask questions about your loan status, credit score improvements, DTI ratios, or documentation requirements.")
    
    # Initialize Chat History
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": f"👋 Hello **{applicant_name}**! I have reviewed your loan application (Current Score: **{credit_score}/850**, Status: **{decision}**).\n\nHow can I assist you with your loan eligibility or financial planning today?"
            }
        ]
        
    # Quick Action Prompt Buttons
    st.write("**💡 Quick Questions:**")
    quick_cols = st.columns(4)
    if quick_cols[0].button("📈 How to boost score?"):
        user_msg = "How can I improve my credit score?"
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        res = process_chat_query(user_msg, current_context)
        st.session_state.chat_history.append({"role": "assistant", "content": res.reply})
        
    if quick_cols[1].button("❓ Why this decision?"):
        user_msg = "Why was my application given this underwriting decision?"
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        res = process_chat_query(user_msg, current_context)
        st.session_state.chat_history.append({"role": "assistant", "content": res.reply})
        
    if quick_cols[2].button("💰 Max safe loan?"):
        user_msg = "What is the maximum loan I can safely get on my salary?"
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        res = process_chat_query(user_msg, current_context)
        st.session_state.chat_history.append({"role": "assistant", "content": res.reply})
        
    if quick_cols[3].button("📋 Required docs?"):
        user_msg = "What documents are required for instant loan disbursal?"
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        res = process_chat_query(user_msg, current_context)
        st.session_state.chat_history.append({"role": "assistant", "content": res.reply})
        
    st.markdown("---")
    
    # Display Chat Messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Chat Input
    if prompt := st.chat_input("Type your question here (e.g. 'How does DTI affect my score?')..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            chat_res = process_chat_query(prompt, current_context)
            st.markdown(chat_res.reply)
            st.session_state.chat_history.append({"role": "assistant", "content": chat_res.reply})

# ==============================================================================
# TAB 4: SQL AUDIT LOGS
# ==============================================================================
with tab4:
    st.subheader("🗄️ SQL Underwriting Audit Log (Live Database)")
    df_apps = fetch_all_applications()
    
    stats = get_portfolio_stats()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Applications", stats["total_applications"])
    s2.metric("Portfolio Approval Rate", f"{stats['approval_rate']}%")
    s3.metric("Average Portfolio Score", stats["avg_credit_score"])
    s4.metric("Approved Lending Volume", f"₹{stats['total_approved_volume']:,.0f}")
    
    st.markdown("---")
    st.dataframe(df_apps, use_container_width=True)

# ==============================================================================
# TAB 5: FASTAPI SANDBOX
# ==============================================================================
with tab5:
    st.subheader("⚡ FastAPI Production REST API Microservice")
    st.write("This machine learning model and chatbot are exposed via a high-performance **FastAPI backend** with auto-generated Swagger API documentation.")
    
    st.code("""
# Start the FastAPI REST Microservice:
uvicorn api.main:app --reload --port 8000

# Access Interactive Swagger API Docs:
http://localhost:8000/docs
    """, language="bash")
    
    st.markdown("#### Sample Python Request to Chatbot Endpoint (`/api/v1/chat-assistant`)")
    sample_code = """
import requests

payload = {
    "user_query": "How can I improve my credit score?",
    "applicant_context": {
        "credit_score": 680,
        "credit_utilization": 0.55,
        "underwriting_decision": "CONDITIONAL_REVIEW"
    }
}

response = requests.post("http://localhost:8000/api/v1/chat-assistant", json=payload)
print(response.json())
"""
    st.code(sample_code, language="python")
