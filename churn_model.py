# ============================================================
#  Customer Churn Prediction — ML Pipeline
#  Author  : DIGBEU Marcel
#  Stack   : Python · Scikit-learn · Pandas · Matplotlib
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score #Splitting the dataset into training and testing sets
from sklearn.preprocessing import LabelEncoder, StandardScaler #LabelEncoder for encoding categorical variables
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier #Random Forest and Gradient Boosting models
from sklearn.linear_model import LogisticRegression #Logistic Regression model
from sklearn.metrics import ( #Metrics for evaluating the model
    classification_report, confusion_matrix, #Classification report and confusion matrix
    roc_auc_score, roc_curve, ConfusionMatrixDisplay #Metrics for evaluating the model
)
import warnings
warnings.filterwarnings("ignore") #Ignoring warnings

# ─────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATASET
# ─────────────────────────────────────────
np.random.seed(42) #Seed for reproducibility
N = 1000      #Numbers of customers

data = pd.DataFrame({       #Creating the dataset
    "age":             np.random.randint(18, 70, N),     #Age of customers
    "tenure_months":   np.random.randint(1, 72, N),     #Tenure of customers in months
    "monthly_charges": np.round(np.random.uniform(20, 120, N), 2),#Monthly charges of customers
    "num_products":    np.random.randint(1, 5, N),  #Number of products purchased by customers
    "support_calls":   np.random.randint(0, 10, N), #Number of support calls made by customers
    "contract_type":   np.random.choice(["Month-to-Month", "One Year", "Two Year"], N),#Type of contract
    "payment_method":  np.random.choice(["Credit Card", "Bank Transfer", "Electronic Check"], N),#Payment method
})

# Churn logic: short tenure + high support calls + month-to-month contract → higher churn probability
churn_prob = (
    0.4 * (data["tenure_months"] < 12).astype(int) + #Churn probability based on tenure
    0.3 * (data["support_calls"] > 5).astype(int) + #Churn probability based on support calls
    0.3 * (data["contract_type"] == "Month-to-Month").astype(int) #Churn probability based on contract type
 ) / 1.0 #Churn probability based on payment method
# Generate the binary target variable 'churn'
# We use the calculated churn_prob as a likelihood and introduce noise using np.random.rand
# The 0.7 factor is used to adjust the overall churn rate to a realistic level

data["churn"] = (np.random.rand(N) < churn_prob * 0.7).astype(int) #Churn probability based on payment method

print(f"Dataset shape  : {data.shape}") #Shape of the dataset
print(f"Churn rate     : {data['churn'].mean():.1%}\n") #Churn rate of the dataset

# ─────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────
le = LabelEncoder() #LabelEncoder for encoding categorical variables
data["contract_type_enc"]  = le.fit_transform(data["contract_type"]) #Encoding the contract type
data["payment_method_enc"] = le.fit_transform(data["payment_method"]) #Encoding the payment method

FEATURES = [ #Features for the model
    "age", "tenure_months", "monthly_charges", #Numerical features
    "num_products", "support_calls", #Numerical features
    "contract_type_enc", "payment_method_enc" #Categorical features
]
TARGET = "churn" #Target variable

X = data[FEATURES] #Features for the model
y = data[TARGET] #Target variable

scaler = StandardScaler() #StandardScaler for scaling numerical features
X_scaled = scaler.fit_transform(X) #Scaling the features

X_train, X_test, y_train, y_test = train_test_split( #Splitting the dataset into training and testing sets
    X_scaled, y, test_size=0.2, random_state=42, stratify=y #Splitting the dataset into training and testing sets
)

print(f"Train size : {len(X_train)} | Test size : {len(X_test)}\n") #Size of the training and testing sets

# ─────────────────────────────────────────
# 3. TRAIN & COMPARE MODELS
# ─────────────────────────────────────────
models = {
    "Logistic Regression":    LogisticRegression(max_iter=500), #Logistic Regression model
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42),#Random Forest model
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=100, random_state=42),#Gradient Boosting model
}

results = {}
for name, model in models.items(): #Iterating through the models
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc") #Cross-validation scores
    model.fit(X_train, y_train) #Training the model
    y_pred  = model.predict(X_test) #Predictions
    y_proba = model.predict_proba(X_test)[:, 1] #Probabilities
    auc     = roc_auc_score(y_test, y_proba) #AUC score
    results[name] = {"model": model, "auc": auc, "cv_mean": cv_scores.mean(), "y_pred": y_pred, "y_proba": y_proba} #Storing the results
    print(f"[{name}]  CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}  |  Test AUC: {auc:.3f}") #Printing the results

# Best model
best_name = max(results, key=lambda k: results[k]["auc"])
best      = results[best_name]
print(f"\n✅ Best model : {best_name}  (AUC = {best['auc']:.3f})\n") 
print(classification_report(y_test, best["y_pred"], target_names=["No Churn", "Churn"])) #Classification report

# ─────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5)) #Visualisations
fig.suptitle(f"Customer Churn Prediction — {best_name}", fontsize=14, fontweight="bold")

# (a) Confusion Matrix
cm = confusion_matrix(y_test, best["y_pred"]) #Confusion matrix
ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"]).plot(ax=axes[0], colorbar=False) #Confusion matrix display
axes[0].set_title("Confusion Matrix")

# (b) ROC Curves
for name, res in results.items(): 
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"]) 
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.2f})")
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curves")
axes[1].legend(fontsize=8)

# (c) Feature Importance (Random Forest)
rf = results["Random Forest"]["model"] #
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
importances.plot(kind="barh", ax=axes[2], color="steelblue")
axes[2].set_title("Feature Importance (Random Forest)")
axes[2].set_xlabel("Importance")

plt.tight_layout() #Adjusting the layout
plt.savefig("churn_results.png", dpi=150, bbox_inches="tight") #Saving the visualisations
plt.show()#Showing the visualisations
print("\n📊 Visualization saved → churn_results.png") #Saving the visualisations
