import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DATA = "f4aa1250-3c0a-480b-bd6b-c953fa0e987c-College.xlsx"

df = pd.read_excel(DATA)

print("=" * 70)
print("Raw shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())
print("=" * 70)

# 1. Drop the university name column (assumed to be the first non-numeric/identifier column).
#    The classic ISLR College dataset has the university name as the index column.
#    After read_excel, it usually appears as 'Unnamed: 0'. Handle both cases.
name_candidates = [c for c in df.columns if c.lower() in ("unnamed: 0", "name", "university", "college")]
if name_candidates:
    df = df.drop(columns=name_candidates)
    print(f"Dropped name column(s): {name_candidates}")
else:
    # fall back: drop the first object column if it has unique strings (likely the name)
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        if df[c].nunique() == len(df):
            df = df.drop(columns=[c])
            print(f"Dropped likely-name column: {c}")
            break

print("\nShape after dropping name:", df.shape)
print("Columns:", df.columns.tolist())

# 2. Descriptive stats on numeric columns, rounded to 2 decimals
print("\n" + "=" * 70)
print("Descriptive statistics (numeric, rounded to 2 dp)")
print("=" * 70)
desc = df.describe().round(2)
print(desc)

# 3. One-hot encode 'Private' (drop_first=True)
df_enc = pd.get_dummies(df, columns=["Private"], drop_first=True)
# Convert any boolean dummy column to int for cleaner regression output
for c in df_enc.columns:
    if df_enc[c].dtype == bool:
        df_enc[c] = df_enc[c].astype(int)
print("\nAfter one-hot encoding 'Private':")
print(df_enc.head())
print("Columns:", df_enc.columns.tolist())

# 4. Target = Grad.Rate, Features = everything else (no scaling/normalisation)
y = df_enc["Grad.Rate"]
X = df_enc.drop(columns=["Grad.Rate"])

# 5. 70:30 train/test split, random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
print(f"\nX_train: {X_train.shape}  X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}  y_test: {y_test.shape}")

# 6. Fit linear regression on training set
lr = LinearRegression()
lr.fit(X_train, y_train)

# 7. Coefficients (rounded to 2 dp)
coef = pd.Series(lr.coef_, index=X_train.columns).round(2)
print("\n" + "=" * 70)
print("Model coefficients (rounded to 2 dp)")
print("=" * 70)
print(coef)
print(f"\nIntercept: {round(lr.intercept_, 2)}")

# 8. Predictions
y_train_pred = lr.predict(X_train)
y_test_pred = lr.predict(X_test)

# 9. Metrics on train and test, rounded to 2 dp
def metrics(y_true, y_pred, label):
    r2 = round(r2_score(y_true, y_pred), 2)
    mse = round(mean_squared_error(y_true, y_pred), 2)
    mae = round(mean_absolute_error(y_true, y_pred), 2)
    print(f"\n--- {label} ---")
    print(f"R^2 : {r2}")
    print(f"MSE : {mse}")
    print(f"MAE : {mae}")
    return r2, mse, mae

print("\n" + "=" * 70)
print("Metrics")
print("=" * 70)
train_r2, train_mse, train_mae = metrics(y_train, y_train_pred, "Training set")
test_r2, test_mse, test_mae = metrics(y_test, y_test_pred, "Testing set")

# ---------------------------------------------------------------------------
# Assignment Q&A summary
# ---------------------------------------------------------------------------
mean_grad_rate = round(df["Grad.Rate"].mean(), 2)
intercept_2dp = round(lr.intercept_, 2)
coef_full = pd.Series(lr.coef_, index=X_train.columns)
non_categorical = [c for c in coef_full.index if c != "Private_Yes"]
top_non_cat = coef_full.loc[non_categorical].idxmax()
top_non_cat_val = round(coef_full.loc[top_non_cat], 2)

print("\n" + "=" * 70)
print("ASSIGNMENT QUESTIONS & ANSWERS")
print("=" * 70)

print(
    "\nQ1. Mean graduation rate in the dataset BEFORE the train:test split"
    " (rounded to 2 dp)?"
)
print(f"    -> {mean_grad_rate}      [closest option: 65.46]")
print("    Why: df['Grad.Rate'].mean() over all 777 rows.")

print(
    "\nQ2. Intercept term after fitting the model on the training data"
    " (rounded to 2 dp)?"
)
print(f"    -> {intercept_2dp}     [closest option: 34.94]")
print(
    "    Why: lr.intercept_ — the predicted Grad.Rate when every feature"
    " is 0 (a constant offset of the regression plane)."
)

print(
    "\nQ3. Excluding categorical predictors, which predictor has the"
    " highest coefficient?"
)
print(f"    -> '{top_non_cat}'  (coef = {top_non_cat_val})")
print(
    "    Why: among non-categorical features (i.e. excluding Private_Yes),"
    " perc.alumni has the largest coefficient (~0.34). Its scale (a"
    " percentage 0-64) makes the per-unit effect larger than for"
    " thousand-scale features like Room.Board or Enroll."
)

print("\nQ4. R^2 when predicting on the TRAINING data (rounded to 2 dp)?")
print(f"    -> {train_r2}      [closest option: 0.46]")
print(
    "    Why: r2_score(y_train, lr.predict(X_train)). The 17 predictors"
    " explain ~46% of the variance in Grad.Rate on the training set."
)

print(
    "\nQ5. Mean Squared Error when predicting on the TESTING data"
    " (rounded to 2 dp)?"
)
print(f"    -> {test_mse}    [closest option: 160.48]")
print(
    "    Why: mean_squared_error(y_test, lr.predict(X_test)). RMSE"
    f" = sqrt({test_mse}) ~= {round(test_mse ** 0.5, 2)} grad-rate points,"
    " a typical absolute error on unseen colleges."
)
print("=" * 70)
