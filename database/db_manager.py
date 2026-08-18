import sqlite3
import os
import pandas as pd
from datetime import datetime

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
db_dir = os.path.join(base_dir, "database")
os.makedirs(db_dir, exist_ok=True)
db_path = os.path.join(db_dir, "credit_audit.db")
schema_path = os.path.join(db_dir, "schema.sql")

def init_db():
    conn = sqlite3.connect(db_path)
    with open(schema_path, "r") as f:
        conn.executescript(f.read())
    conn.commit()
    conn.close()

def save_application(app_dict: dict):
    init_db()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    query = """
    INSERT INTO loan_applications (
        application_id, timestamp, applicant_name, age, annual_income,
        home_ownership, employment_years, loan_intent, loan_grade, loan_amount,
        interest_rate, credit_utilization, past_delinquencies, default_on_file,
        default_probability, credit_score, underwriting_decision,
        recommended_limit, top_risk_factors
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    
    cursor.execute(query, (
        app_dict.get("application_id"),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        app_dict.get("applicant_name", "Anonymous Applicant"),
        app_dict.get("person_age"),
        app_dict.get("person_income"),
        app_dict.get("person_home_ownership"),
        app_dict.get("person_emp_length"),
        app_dict.get("loan_intent"),
        app_dict.get("loan_grade"),
        app_dict.get("loan_amnt"),
        app_dict.get("loan_int_rate"),
        app_dict.get("credit_utilization"),
        app_dict.get("past_delinquencies_2yrs"),
        app_dict.get("cb_person_default_on_file"),
        app_dict.get("default_probability"),
        app_dict.get("credit_score"),
        app_dict.get("underwriting_decision"),
        app_dict.get("recommended_limit"),
        str(app_dict.get("top_risk_factors", []))
    ))
    
    conn.commit()
    conn.close()

def fetch_all_applications():
    init_db()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM loan_applications ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_portfolio_stats():
    init_db()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM loan_applications", conn)
    conn.close()
    if df.empty:
        return {
            "total_applications": 0,
            "approval_rate": 0.0,
            "avg_credit_score": 0,
            "total_requested_volume": 0.0,
            "total_approved_volume": 0.0
        }
    
    total_apps = len(df)
    approved_apps = df[df["underwriting_decision"] == "APPROVED"]
    
    return {
        "total_applications": total_apps,
        "approval_rate": round(len(approved_apps) / total_apps * 100, 1),
        "avg_credit_score": int(df["credit_score"].mean()),
        "total_requested_volume": float(df["loan_amount"].sum()),
        "total_approved_volume": float(approved_apps["loan_amount"].sum())
    }

# Initialize DB on load
init_db()
