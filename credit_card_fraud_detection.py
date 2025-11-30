# starter_credit_card_fraud_detection.py
# Full runnable starter notebook/script for Credit Card Fraud Detection

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, auc, accuracy_score
)

# try to import imbalanced-learn and xgboost if available (optional)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

# -------------------------
# 1. Load dataset
# -------------------------
# Expect creditcard.csv (Kaggle's popular dataset) in same directory
DATA_PATH = "creditcard.csv"
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Place 'creditcard.csv' in the working directory. Not found at: {os.path.abspath(DATA_PATH)}")

df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print(df.head())

# -------------------------
# 2. Quick EDA
# -------------------------
print("\n--- Info ---")
print(df.info())

print("\n--- Summary statistics ---")
print(df.describe().T)

# Check class imbalance
print("\nClass distribution:")
print(df['Class'].value_counts(normalize=False))
print(df['Class'].value_counts(normalize=True))

plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title("Class distribution (0 = legitimate, 1 = fraud)")
plt.show()

# Fraud rate
fraud_rate = df['Class'].mean()
print(f"\nFraud rate: {fraud_rate:.6f} ({fraud_rate*100:.4f}%)")

# -------------------------
# 3. Preprocessing
# -------------------------
# The Kaggle dataset already has V1..V28 PCA features and 'Amount' and 'Time'.
# We'll use all V* plus 'Amount' (scale Amount).
features = [c for c in df.columns if c not in ['Class', 'Time']]
X = df[features].copy()
y = df['Class'].copy()

# Scale 'Amount' (and optionally 'Time' if used)
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

# If you want to include Time, uncomment:
# X['Time'] = scaler.fit_transform(X[['Time']])

# -------------------------
# 4. Train/test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# -------------------------
# 5. Handle imbalance (optional)
# -------------------------
# Approach: try SMOTE to upsample minority in training set if imblearn available
if IMBLEARN_AVAILABLE:
    print("\nImblearn detected: using SMOTE to oversample training set...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print("After SMOTE, counts:", np.bincount(y_res))
    X_train_used, y_train_used = X_res, y_res
else:
    # fallback: use original training data and use class_weight in models
    print("\nImblearn not available: using original training set and class_weight='balanced' in models.")
    X_train_used, y_train_used = X_train, y_train

# -------------------------
# 6. Baseline model: Logistic Regression
# -------------------------
print("\n--- Training Logistic Regression ---")
log_clf = LogisticRegression(max_iter=1000, class_weight='balanced' if not IMBLEARN_AVAILABLE else None, random_state=42)
log_clf.fit(X_train_used, y_train_used)
y_pred_proba = log_clf.predict_proba(X_test)[:,1]
y_pred = log_clf.predict(X_test)

print("\nLogistic Regression performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred_proba))
print(classification_report(y_test, y_pred, digits=4))

# -------------------------
# 7. Random Forest
# -------------------------
print("\n--- Training Random Forest ---")
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                            class_weight='balanced' if not IMBLEARN_AVAILABLE else None,
                            random_state=42)
rf.fit(X_train_used, y_train_used)
y_pred_proba_rf = rf.predict_proba(X_test)[:,1]
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("ROC AUC:", roc_auc_score(y_test, y_pred_proba_rf))
print(classification_report(y_test, y_pred_rf, digits=4))

# -------------------------
# 8. XGBoost (optional)
# -------------------------
if XGBOOST_AVAILABLE:
    print("\n--- Training XGBoost ---")
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    if IMBLEARN_AVAILABLE:
        xgb.fit(X_train_used, y_train_used)
    else:
        # use scale_pos_weight as imbalance heuristic
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb.set_params(scale_pos_weight=scale_pos_weight)
        xgb.fit(X_train_used, y_train_used)
    y_pred_proba_xgb = xgb.predict_proba(X_test)[:,1]
    y_pred_xgb = xgb.predict(X_test)
    print("\nXGBoost performance:")
    print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
    print("ROC AUC:", roc_auc_score(y_test, y_pred_proba_xgb))
    print(classification_report(y_test, y_pred_xgb, digits=4))
else:
    print("\nXGBoost not available — skipping.")

# -------------------------
# 9. Model comparison (ROC)
# -------------------------
plt.figure(figsize=(8,6))
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.plot(fpr, tpr, label=f'Logistic (AUC = {roc_auc_score(y_test,y_pred_proba):.4f})')
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
plt.plot(fpr_rf, tpr_rf, label=f'RandomForest (AUC = {roc_auc_score(y_test,y_pred_proba_rf):.4f})')
if XGBOOST_AVAILABLE:
    fpr_x, tpr_x, _ = roc_curve(y_test, y_pred_proba_xgb)
    plt.plot(fpr_x, tpr_x, label=f'XGBoost (AUC = {roc_auc_score(y_test,y_pred_proba_xgb):.4f})')
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------
# 10. Confusion matrix for best model (example: Random Forest)
# -------------------------
best_model = rf  # change if you prefer xgboost or logistic
y_hat = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_hat)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (Random Forest)")
plt.show()

# -------------------------
# 11. Save best model and scaler
# -------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model_rf.pkl")
joblib.dump(scaler, "models/amount_scaler.pkl")
print("\nSaved best model and scaler to 'models/' directory.")

# -------------------------
# 12. Example: Predict on new sample(s)
# -------------------------
# Create a dummy sample from test set or a custom vector (use X.columns order)
sample = X_test.sample(3, random_state=42)
print("\nSample rows from test set to predict:")
print(sample)

probs = best_model.predict_proba(sample)[:,1]
preds = best_model.predict(sample)
print("\nPredicted probabilities:", probs)
print("Predicted classes:", preds)

# -------------------------
# 13. (Optional) Simple hyperparameter tuning example (Random Forest)
# -------------------------
print("\nStarting a small grid search for RandomForest (this may take a while)...")
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [6, 10],
}
gs = GridSearchCV(RandomForestClassifier(n_jobs=-1, class_weight='balanced' if not IMBLEARN_AVAILABLE else None, random_state=42),
                  param_grid, scoring='roc_auc', cv=3, verbose=1)
gs.fit(X_train_used, y_train_used)
print("Best params:", gs.best_params_)
print("Best CV AUC:", gs.best_score_)
joblib.dump(gs.best_estimator_, "models/best_model_rf_tuned.pkl")
print("Saved tuned RF model.")

# -------------------------
# End of script
# -------------------------
