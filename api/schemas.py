from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class LoanApplicationInput(BaseModel):
    applicant_name: Optional[str] = Field("Rahul Sharma", description="Name of applicant")
    person_age: int = Field(28, ge=18, le=99, description="Applicant Age in years")
    person_income: float = Field(850000.0, ge=50000.0, description="Annual Income in INR")
    person_home_ownership: str = Field("RENT", description="RENT, MORTGAGE, OWN, OTHER")
    person_emp_length: float = Field(4.5, ge=0.0, le=60.0, description="Employment length in years")
    loan_intent: str = Field("PERSONAL", description="EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT")
    loan_grade: str = Field("B", description="Loan Grade A to F")
    loan_amnt: float = Field(350000.0, ge=10000.0, description="Requested Loan Amount in INR")
    loan_int_rate: float = Field(11.5, ge=5.0, le=35.0, description="Interest Rate percentage")
    cb_person_cred_hist_length: int = Field(5, ge=0, le=50, description="Credit history length in years")
    credit_utilization: float = Field(0.28, ge=0.0, le=1.0, description="Credit card utilization ratio (0 to 1)")
    past_delinquencies_2yrs: int = Field(0, ge=0, description="Number of 30+ day late payments in past 2 years")
    cb_person_default_on_file: str = Field("N", description="Y if previous default on file, N otherwise")

class RiskFactor(BaseModel):
    factor: str
    impact: str  # POSITIVE or NEGATIVE
    weight: float
    description: str

class UnderwritingResponse(BaseModel):
    application_id: str
    applicant_name: str
    credit_score: int
    default_probability: float
    underwriting_decision: str  # APPROVED, CONDITIONAL_REVIEW, REJECTED
    confidence_tier: str
    max_safe_limit: float
    debt_to_income_ratio: float
    top_risk_factors: List[RiskFactor]
    assessment_timestamp: str

class HealthResponse(BaseModel):
    status: str
    version: str
    classifier_roc_auc: float
    regressor_r2: float

# Chatbot Request / Response Schemas
class ChatMessageInput(BaseModel):
    user_query: str
    applicant_context: Optional[Dict[str, Any]] = None

class ChatMessageResponse(BaseModel):
    reply: str
    suggested_actions: List[str]
    intent_detected: str
