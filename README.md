# Coil Classification Machine Learning Project

## Project Overview

This project is focused on solving an imbalanced binary classification problem using machine learning techniques.

The goal is to predict whether a coil belongs to a defective class (`1`) or non-defective class (`0`) using multiple sensor/input features.

---

# Dataset Information

The dataset contains:

- `CoilID` → Unique identifier
- `X1` to `X49` → Input features
- `Y` → Target variable

Target Classes:
- `0` → Non-defective
- `1` → Defective

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Imbalanced-learn (SMOTE)

---

# Workflow

## 1. Data Loading
- Loaded training and test datasets using pandas.

## 2. Exploratory Data Analysis
- Checked missing values
- Analyzed class imbalance
- Inspected feature distributions

## 3. Data Preprocessing
- Handled missing values using mean imputation
- Split features and target variables

## 4. Handling Imbalanced Data
- Applied SMOTE to balance minority class samples

## 5. Model Building
Models used:
- Random Forest
- XGBoost

Final model:
- XGBoost Classifier

## 6. Threshold Tuning
Adjusted prediction threshold from:
- 0.5 → 0.3

to improve recall for minority class detection.

## 7. Feature Importance Analysis
Identified important features using XGBoost feature importance scores.

Top important features:
- X13
- X39
- X41
- X36
- X14

## 8. Feature Selection
Removed weak features with very low importance values.

---

# Evaluation Metrics

Metrics used:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Best Results:
- Accuracy: ~93%
- Recall (Class 1): ~54%
- F1-score (Class 1): ~42%

---

# Key Learnings

- Handling imbalanced datasets
- SMOTE oversampling
- Threshold tuning
- Feature engineering
- XGBoost optimization
- Feature importance analysis

---

# Output

The model generates:
- `submission.csv`

containing final predictions for test data.

---

# Future Improvements

- Cross-validation
- Hyperparameter tuning
- ROC-AUC analysis
- SHAP explainability
- Ensemble learning

---

# Author

Machine Learning Project by Joshi