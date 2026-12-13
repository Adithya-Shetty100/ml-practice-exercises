"""Answers for Q1-Q3 (breast cancer / logistic regression) and Q4-Q5 (diabetes / linear,
lasso, ridge regression) using the scikit-learn toy datasets."""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

RANDOM_STATE = 9001
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def banner(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


# ---------------------------------------------------------------- Q1 - Q3
banner("Q1-Q3  Breast cancer -> Logistic regression (default solver, lbfgs)")

cancer = load_breast_cancer()
X, y = cancer.data, cancer.target
print(f"X shape: {X.shape}   target names: {list(cancer.target_names)}")
print(f"class balance (0=malignant, 1=benign): {np.bincount(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logreg = LogisticRegression()
logreg.fit(X_train_s, y_train)
y_pred = logreg.predict(X_test_s)

print("\nConfusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report (test set):")
print(classification_report(y_test, y_pred, target_names=cancer.target_names, digits=4))
print(f"Train accuracy: {logreg.score(X_train_s, y_train):.4f}")
print(f"Test  accuracy: {logreg.score(X_test_s, y_test):.4f}")

# ---------------------------------------------------------------- Q4 - Q5
banner("Q4-Q5  Diabetes -> Linear / Lasso(alpha=1) / Ridge(alpha=1)")

diabetes = load_diabetes()
Xd, yd = diabetes.data, diabetes.target
print(f"X shape: {Xd.shape}   features: {list(diabetes.feature_names)}")

Xd_train, Xd_test, yd_train, yd_test = train_test_split(
    Xd, yd, test_size=0.2, random_state=RANDOM_STATE
)

dscaler = MinMaxScaler()
Xd_train_s = dscaler.fit_transform(Xd_train)
Xd_test_s = dscaler.transform(Xd_test)

models = {
    "Linear (no reg.)": LinearRegression(),
    "Lasso (L1, alpha=1)": Lasso(alpha=1),
    "Ridge (L2, alpha=1)": Ridge(alpha=1),
}

coef_table = {}
summary = []
for name, model in models.items():
    model.fit(Xd_train_s, yd_train)
    pred_test = model.predict(Xd_test_s)
    pred_train = model.predict(Xd_train_s)
    coef_table[name] = model.coef_
    summary.append(
        {
            "model": name,
            "train MSE": mean_squared_error(yd_train, pred_train),
            "test MSE": mean_squared_error(yd_test, pred_test),
            "test R2": model.score(Xd_test_s, yd_test),
            "intercept": model.intercept_,
            "n non-zero coefs": int(np.sum(model.coef_ != 0)),
        }
    )

print("\nMSE summary:")
print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\nCoefficients (.coef_) per feature:")
coefs = pd.DataFrame(coef_table, index=diabetes.feature_names)
print(coefs.to_string(float_format=lambda v: f"{v:.4f}"))

print("\nFeatures zeroed out by Lasso:")
zeroed = coefs.index[coefs["Lasso (L1, alpha=1)"] == 0].tolist()
print(zeroed if zeroed else "none")
