import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")

train.fillna(train.mean(), inplace=True)
test.fillna(test.mean(), inplace=True)

X = train.drop(
    [
        "CoilID",
        "Y",
        "X32",
        "X8",
        "X27",
        "X35",
        "X30",
        "X24"
    ],
    axis=1
)
y = train["Y"]

X_test = test.drop(
    [
        "CoilID",
        "X32",
        "X8",
        "X27",
        "X35",
        "X30",
        "X24"
    ],
    axis=1
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\nAFTER SMOTE")
print(y_train_smote.value_counts())

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=8,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.2,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train_smote, y_train_smote)

probabilities = model.predict_proba(X_valid)[:, 1]

pred = (probabilities > 0.3).astype(int)

print("\nACCURACY SCORE")
print(accuracy_score(y_valid, pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_valid, pred))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_valid, pred))

X_smote, y_smote = smote.fit_resample(X, y)

model.fit(X_smote, y_smote)

test_predictions = model.predict(X_test)

submission = pd.DataFrame({
    "CoilID": test["CoilID"],
    "Y": test_predictions
})

submission.to_csv("submission.csv", index=False)

print("\nsubmission.csv created successfully!")

import matplotlib.pyplot as plt

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")
print(feature_importance.head(10))

print(feature_importance)

plt.figure(figsize=(10,6))

plt.bar(
    feature_importance["Feature"][:10],
    feature_importance["Importance"][:10]
)

plt.title("Top 10 Important Features")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()