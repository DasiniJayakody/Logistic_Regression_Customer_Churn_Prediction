# Telco Customer Churn Prediction

## Overview

This project uses Logistic Regression to predict customer churn for a telecom provider. It is part of a Machine Learning series and demonstrates end-to-end data preparation, modeling, evaluation, and interpretation for a binary classification problem.

## Dataset

- File: `Telco-Customer-Churn.csv`
- Contains customer demographics, account information, and service details required to predict churn.

## Quick Start

Requirements

- Python 3.8+
- See `requirements.txt` for package dependencies.

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

- Open and run the notebook: `Logistic_Regression_Customer_Churn_Prediction.ipynb` in Jupyter or Google Colab.

## Project Workflow

1. Import libraries (pandas, numpy, matplotlib, seaborn, scikit-learn).
2. Load data using `pd.read_csv()` and inspect initial rows.
3. Data cleaning:
   - Drop `customerID`.
   - Remove any constant columns.
4. Exploratory data analysis:
   - Visualize churn distribution and basic feature relationships.
5. Preprocessing:
   - Convert categorical variables to numeric (One-Hot Encoding).
   - Split into features (X) and target (y).
   - Train-test split (80% train, 20% test).
   - Scale features with `StandardScaler`.
6. Modeling:
   - Train `LogisticRegression()` on the training set.
7. Evaluation:
   - Confusion matrix and classification report.
   - ROC curve and AUC (reported AUC ≈ 0.82).
8. Interpretation:
   - Inspect model coefficients to determine influential features.

## Results & Evaluation

- Reported AUC: ~0.82 (good discrimination).
- Reported accuracy: ~78% (approximate; see notebook for exact figures and full classification metrics).
- Evaluation includes confusion matrix, precision/recall/F1, and ROC visualization.

## Key Insights

- Customers with shorter tenure and higher monthly charges are more likely to churn.
- Certain service-related indicators (e.g., no internet service) correlate with higher churn.
- Logistic Regression is effective as a baseline for binary churn prediction and is interpretable via coefficients.

## File Structure

- `Logistic_Regression_Customer_Churn_Prediction.ipynb` — Jupyter Notebook with full pipeline.
- `Telco-Customer-Churn.csv` — Dataset used for training and evaluation.
- `requirements.txt` — Python package dependencies.
- `README.md` — Project overview and instructions.

## Reproducibility Notes

- Ensure categorical encoding and scaling steps are executed in order before model training.
- To change model behavior, set hyperparameters in the notebook (e.g., `LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)`).

## Future Work

- Compare performance with models like Random Forest and XGBoost.
- Add feature selection and automated hyperparameter tuning (GridSearchCV / RandomizedSearchCV).
- Address class imbalance (if present) via resampling or class weighting.

## Author

Dasini Jayakody  
AI/ML Enthusiast | Undergraduate at Sabaragamuwa University of Sri Lanka
