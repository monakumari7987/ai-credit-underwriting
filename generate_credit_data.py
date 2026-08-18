import os
import random
import numpy as np
import pandas as pd

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

output_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(output_dir, "data")
os.makedirs(data_dir, exist_ok=True)

print("Generating 25,000 realistic loan applicant records with strong credit signals...")

num_records = 25000

home_ownership_types = ["RENT", "MORTGAGE", "OWN", "OTHER"]
home_weights = [0.50, 0.40, 0.08, 0.02]

loan_intents = ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
intent_weights = [0.20, 0.18, 0.17, 0.16, 0.15, 0.14]

loan_grades = ["A", "B", "C", "D", "E", "F"]
grade_weights = [0.32, 0.30, 0.20, 0.12, 0.04, 0.02]

data = []

for i in range(1, num_records + 1):
    app_id = f"APP_{i:06d}"
    age = int(np.random.gamma(shape=5.0, scale=6.0) + 18)
    age = min(max(age, 20), 70)
    
    # Income
    income_base = np.random.lognormal(mean=13.5, sigma=0.6)
    income = round(float(np.clip(income_base, 180000, 4500000)), -3)
    
    home_ownership = random.choices(home_ownership_types, weights=home_weights)[0]
    
    # Employment length
    max_emp = max(0, age - 18)
    emp_length = round(float(np.random.exponential(scale=4.5)), 1)
    emp_length = min(emp_length, max_emp)
    
    intent = random.choices(loan_intents, weights=intent_weights)[0]
    grade = random.choices(loan_grades, weights=grade_weights)[0]
    
    # Loan amount relative to income
    max_loan_ratio = 0.65 if income > 1000000 else 0.50
    loan_ratio = float(np.random.beta(a=2.0, b=4.0)) * max_loan_ratio
    loan_amnt = round(float(np.clip(income * loan_ratio, 25000, 2000000)), -3)
    
    loan_percent_income = round(loan_amnt / income, 3)
    
    # Interest rate based on loan grade
    grade_rate_map = {
        "A": (7.0, 9.5),
        "B": (9.5, 12.5),
        "C": (12.5, 15.5),
        "D": (15.5, 18.5),
        "E": (18.5, 21.5),
        "F": (21.5, 24.5)
    }
    low_r, high_r = grade_rate_map[grade]
    loan_int_rate = round(random.uniform(low_r, high_r), 2)
    
    # Credit history length
    cred_hist_length = int(np.clip(np.random.normal(loc=emp_length + 2, scale=3), 1, age - 18))
    
    # Credit card utilization (0.05 to 0.98)
    utilization = round(float(np.random.beta(a=2.0, b=3.5)), 2)
    
    # Past delinquencies
    delinq_prob = 0.35 if grade in ["D", "E", "F"] else 0.06
    past_delinquencies = np.random.poisson(lam=0.7) if random.random() < delinq_prob else 0
    
    # Historical default on file
    default_on_file = "Y" if (past_delinquencies > 1 or grade in ["E", "F"] or random.random() < 0.05) else "N"
    
    # Strong mathematical risk score for realistic classification (ROC-AUC ~ 0.90)
    grade_risk = {"A": -1.8, "B": -0.8, "C": 0.2, "D": 1.4, "E": 2.2, "F": 3.0}[grade]
    
    z = (
        - 3.2
        + 6.5 * loan_percent_income
        + 3.8 * utilization
        + 1.8 * (1 if default_on_file == "Y" else 0)
        + 0.9 * past_delinquencies
        + 1.2 * grade_risk
        - 0.5 * (np.log(income) - 13.0)
        - 0.15 * emp_length
        - 0.60 * (1 if home_ownership == "OWN" else 0)
        + 0.40 * (1 if home_ownership == "RENT" else 0)
    )
    
    prob_default = 1 / (1 + np.exp(-z))
    is_default = 1 if random.random() < prob_default else 0
    
    data.append({
        "application_id": app_id,
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home_ownership,
        "person_emp_length": emp_length,
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": default_on_file,
        "cb_person_cred_hist_length": cred_hist_length,
        "credit_utilization": utilization,
        "past_delinquencies_2yrs": past_delinquencies,
        "loan_status": is_default
    })

df = pd.DataFrame(data)
csv_file = os.path.join(data_dir, "loan_data.csv")
df.to_csv(csv_file, index=False)

print(f"Generated {len(df)} records.")
print(f"Default Distribution:\n{df['loan_status'].value_counts(normalize=True)}")
