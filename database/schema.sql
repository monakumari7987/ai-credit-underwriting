-- ==============================================================================
-- PROJECT: AI CREDIT RISK & LOAN UNDERWRITING AUDIT DATABASE
-- ==============================================================================

CREATE TABLE IF NOT EXISTS loan_applications (
    application_id VARCHAR(50) PRIMARY KEY,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    applicant_name VARCHAR(100),
    age INT,
    annual_income DECIMAL(12, 2),
    home_ownership VARCHAR(30),
    employment_years FLOAT,
    loan_intent VARCHAR(50),
    loan_grade VARCHAR(10),
    loan_amount DECIMAL(12, 2),
    interest_rate FLOAT,
    credit_utilization FLOAT,
    past_delinquencies INT,
    default_on_file VARCHAR(5),
    
    -- ML Engine Predictions & Decision
    default_probability FLOAT,
    credit_score INT,
    underwriting_decision VARCHAR(30),
    recommended_limit DECIMAL(12, 2),
    top_risk_factors TEXT
);

CREATE TABLE IF NOT EXISTS underwriting_audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    application_id VARCHAR(50),
    action VARCHAR(50),
    officer_notes TEXT,
    FOREIGN KEY (application_id) REFERENCES loan_applications(application_id)
);
