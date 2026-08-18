# 🎯 Project 2: AI Credit Risk & Underwriting Engine — Interview Preparation Cheatsheet

> Use this guide to ace technical questions for Data Scientist, Machine Learning Engineer, and Risk Analyst roles.

---

### 1. "Can you explain your AI Credit Risk & Underwriting project?"

**Model Answer:**
> *"In this project, I built a production-grade automated loan underwriting and credit scoring platform using Python, XGBoost, and FastAPI.
> 
> The core business problem was reducing loan default rates while maintaining fast approval times. I trained an XGBoost classification model on 25,000 applicant records to predict default probability ($PD$), which I calibrated into an industry-standard 300-to-850 credit score.
> 
> In parallel, I trained a Gradient Boosting regression model to recommend maximum safe lending limits based on applicant cash flow.
> 
> To comply with financial regulations, I implemented Explainable AI (SHAP) to generate adverse-action factor explanations for every decision. Finally, I served the entire system via a low-latency FastAPI REST API with Pydantic validation, logged all application decisions into an SQL database, and built an interactive web dashboard for real-time simulations."*

---

### 2. "Why did you use XGBoost instead of simple Logistic Regression?"

**Model Answer:**
> *"Credit risk data has complex non-linear relationships and feature interactions. For example, high credit utilization is much more dangerous for low-income applicants with prior late payments than for high-income applicants.
> 
> XGBoost handles these non-linear feature interactions and non-normal distributions naturally without requiring manual polynomial feature engineering. It achieved an **0.884 ROC-AUC** and **0.773 PR-AUC**, significantly outperforming baseline linear models."*

---

### 3. "How did you handle Class Imbalance in the dataset?"

**Model Answer:**
> *"Loan defaults are inherently imbalanced (typically 20-25% default vs 75-80% non-default).
> 
> 1. Used `scale_pos_weight` in XGBoost to penalize false negatives (missing an actual default is far more expensive for a bank than rejecting a safe borrower).
> 2. Evaluated the model using **ROC-AUC** and **Precision-Recall AUC (PR-AUC)** rather than basic accuracy, which can be misleading on imbalanced datasets.
> 3. Implemented a 3-tier decision threshold (Approved $\ge 700$, Review $580-699$, Rejected $< 580$) to allow high-uncertainty cases to be manually reviewed by loan officers."*

---

### 4. "How does Explainable AI (SHAP) work in your project?"

**Model Answer:**
> *"In banking, adverse action notices are legally mandated: you cannot decline a loan without providing specific reasons.
> 
> I used SHAP (Shapley Additive exPlanations), which is grounded in cooperative game theory. It calculates the marginal contribution of each feature to the final prediction. 
> 
> When an applicant's score drops, our system outputs the top negative drivers—such as *'Credit card utilization exceeding 60%'* or *'Elevated loan-to-income ratio'*—giving borrowers actionable steps to improve their eligibility."*

---

### 5. "Why did you choose FastAPI for the backend?"

**Model Answer:**
> *"FastAPI is built on Starlette and Pydantic, making it one of the fastest Python web frameworks with native asynchronous (`async`) support.
> 
> It provides strict type checking and automatic request validation through Pydantic schemas, auto-generates interactive Swagger OpenAPI documentation (`/docs`), and easily integrates into microservice architectures for high-throughput scoring."*
