import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    r2_score,
    mean_absolute_error
)
from xgboost import XGBClassifier, XGBRegressor

base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "loan_data.csv")
models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)

print("Starting Machine Learning Training Pipeline...")

# 1. Load Data
df = pd.read_csv(data_path)
print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")

# Define Feature Sets
numeric_features = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_utilization",
    "past_delinquencies_2yrs"
]

categorical_features = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

feature_cols = numeric_features + categorical_features
X = df[feature_cols]
y_class = df["loan_status"]

# Safe loan limit target for regression (conservative lending heuristic for training)
safe_limit_target = np.where(
    df["loan_status"] == 0,
    np.clip(df["person_income"] * 0.45 * (1 - df["credit_utilization"] * 0.4), 50000, 2500000),
    np.clip(df["person_income"] * 0.15 * (1 - df["credit_utilization"]), 25000, 300000)
)

# 2. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test, y_lim_train, y_lim_test = train_test_split(
    X, y_class, safe_limit_target, test_size=0.20, random_state=42, stratify=y_class
)

print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

# 3. Build Preprocessor Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# 4. Train Stage 1: XGBoost Classification Model (Default Risk)
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

clf = XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.06,
    scale_pos_weight=scale_pos_weight,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    eval_metric="logloss"
)

clf.fit(X_train_proc, y_train)

# Evaluation
y_pred_proba = clf.predict_proba(X_test_proc)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

roc_auc = roc_auc_score(y_test, y_pred_proba)
pr_auc = average_precision_score(y_test, y_pred_proba)

print(f"\n==========================================")
print(f"STAGE 1: CLASSIFIER EVALUATION")
print(f"==========================================")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"PR-AUC Score:  {pr_auc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 5. Train Stage 2: XGBoost Regressor (Max Safe Credit Limit)
reg = XGBRegressor(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.08,
    random_state=42
)
reg.fit(X_train_proc, y_lim_train)

y_lim_pred = reg.predict(X_test_proc)
r2 = r2_score(y_lim_test, y_lim_pred)
mae = mean_absolute_error(y_lim_test, y_lim_pred)

print(f"\n==========================================")
print(f"STAGE 2: REGRESSOR EVALUATION")
print(f"==========================================")
print(f"Safe Limit R2 Score: {r2:.4f}")
print(f"Safe Limit MAE:      Rs. {mae:,.2f}")

# 6. Extract Feature Names and Feature Importance
cat_encoder = preprocessor.named_transformers_["cat"]
encoded_cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
all_feature_names = numeric_features + encoded_cat_names

feature_importances = dict(zip(all_feature_names, clf.feature_importances_.astype(float)))
sorted_importance = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)

print("\nTop 5 Most Important Features for Underwriting:")
for f_name, imp in sorted_importance[:5]:
    print(f" * {f_name}: {imp*100:.2f}%")

# 7. Save Artifacts
joblib.dump(clf, os.path.join(models_dir, "credit_classifier.joblib"))
joblib.dump(reg, os.path.join(models_dir, "limit_regressor.joblib"))
joblib.dump(preprocessor, os.path.join(models_dir, "preprocessor.joblib"))

metrics_data = {
    "roc_auc": round(float(roc_auc), 4),
    "pr_auc": round(float(pr_auc), 4),
    "safe_limit_r2": round(float(r2), 4),
    "safe_limit_mae": round(float(mae), 2),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "all_feature_names": all_feature_names,
    "feature_importances": dict(sorted_importance[:15])
}

with open(os.path.join(models_dir, "metrics.json"), "w") as f:
    json.dump(metrics_data, f, indent=4)

print(f"\nAll models and preprocessors serialized successfully to: {models_dir}")
