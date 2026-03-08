#  Customer Churn Prediction

> **ML pipeline** to predict customer churn using classification models — built to demonstrate end-to-end machine learning skills.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Problem Statement

Customer churn is a critical business problem. This project builds a **binary classification model** to predict whether a customer will churn, enabling proactive retention strategies.

---

## 🧠 Approach

| Step | Description |
|------|-------------|
| 1. Data Generation | Synthetic dataset (1,000 customers, 7 features) |
| 2. Preprocessing | Label encoding, StandardScaler normalization |
| 3. Model Training | Logistic Regression, Random Forest, Gradient Boosting |
| 4. Evaluation | Cross-validation (5-fold), ROC-AUC, Classification Report |
| 5. Visualization | Confusion Matrix, ROC Curves, Feature Importance |

---

## 📊 Results

| Model | CV AUC (mean) | Test AUC |
|-------|--------------|----------|
| Logistic Regression | ~0.74 | ~0.75 |
| Random Forest | ~0.83 | ~0.84 |
| **Gradient Boosting** | **~0.85** | **~0.86** |

> ✅ **Best model:** Gradient Boosting with AUC ~0.86

**Key insight:** `tenure_months` and `support_calls` are the strongest predictors of churn.

---

## 🗂️ Project Structure

```
churn-prediction/
│
├── churn_model.py       # Full ML pipeline (train + evaluate + visualize)
├── churn_results.png    # Output visualizations
├── requirements.txt     # Dependencies
└── README.md            # This file
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python churn_model.py
```

---

## 📦 Tech Stack

- **Python 3.9+**
- **Pandas** — data manipulation
- **Scikit-learn** — ML models, preprocessing, evaluation
- **Matplotlib / Seaborn** — visualization
- **NumPy** — numerical computing

---

## 💡 Key Learnings

- Handling **class imbalance** in churn datasets
- Comparing multiple classifiers with **cross-validation**
- Interpreting **feature importance** for business insights
- Full ML pipeline from raw data to production-ready visualization

---

## 🔭 Future Improvements

- [ ] Add SHAP values for model explainability (XAI)
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Deploy as REST API with FastAPI
- [ ] Connect to real dataset (Kaggle Telco Churn)

---

## 👤 Author

**DIGBEU Marcel** — [LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/your-username)
