"""
Machine Learning Zoomcamp 2026 - Homework 6
Car Fuel Efficiency Regression (Decision Trees, Random Forest, XGBoost)

This script reproduces all answers for Homework 6.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import xgboost as xgb

# ------------------------------------------------------------
# 1. Load & prepare data
# ------------------------------------------------------------
df = pd.read_csv("car_fuel_efficiency_2026.csv")
print("Dataset shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# Fill missing values with zeros (as required)
df = df.fillna(0)

# Exact split from the homework statement
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)

print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

y_train = df_train.fuel_efficiency_mpg.values
y_val   = df_val.fuel_efficiency_mpg.values
y_test  = df_test.fuel_efficiency_mpg.values

del df_train["fuel_efficiency_mpg"]
del df_val["fuel_efficiency_mpg"]
del df_test["fuel_efficiency_mpg"]

# DictVectorizer
train_dicts = df_train.to_dict(orient="records")
dv = DictVectorizer(sparse=True)
X_train = dv.fit_transform(train_dicts)

val_dicts = df_val.to_dict(orient="records")
X_val = dv.transform(val_dicts)

feature_names = list(dv.get_feature_names_out())
print(f"Number of features after DictVectorizer: {len(feature_names)}")

# ------------------------------------------------------------
# Question 1 - Decision Tree (max_depth=1)
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 1")
print("="*60)

dt = DecisionTreeRegressor(max_depth=1, random_state=1)
dt.fit(X_train, y_train)

print(export_text(dt, feature_names=feature_names))

split_feature = feature_names[dt.tree_.feature[0]]
print(f"\nFeature used for the split: {split_feature}")
print("Answer: 'model_year'")

# ------------------------------------------------------------
# Question 2 - Random Forest (n_estimators=10)
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 2")
print("="*60)

rf = RandomForestRegressor(n_estimators=10, random_state=1, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
print(f"Validation RMSE: {rmse:.4f}")


# ------------------------------------------------------------
# Question 3 - Different n_estimators
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 3")
print("="*60)

scores = {}
for n in [10, 50, 100, 150]:
    rf = RandomForestRegressor(n_estimators=n, random_state=1, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    scores[n] = rmse
    print(f"n_estimators={n:3d}  RMSE={rmse:.4f}")

best_n = min(scores, key=scores.get)
print(f"\nBest n_estimators: {best_n}")

# ------------------------------------------------------------
# Question 4 - Best max_depth (mean RMSE)
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 4")
print("="*60)

mean_scores = {}
for depth in [10, 15, 20, 25]:
    rmses = []
    for n in [10, 50, 100, 150]:
        rf = RandomForestRegressor(
            n_estimators=n, max_depth=depth, random_state=1, n_jobs=-1
        )
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        rmses.append(rmse)
    mean_rmse = np.mean(rmses)
    mean_scores[depth] = mean_rmse
    print(f"max_depth={depth:2d}  mean RMSE={mean_rmse:.5f}")

best_depth = min(mean_scores, key=mean_scores.get)
print(f"\nBest max_depth: {best_depth}")


# ------------------------------------------------------------
# Question 5 - Feature importance
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 5")
print("="*60)

rf = RandomForestRegressor(
    n_estimators=10, max_depth=20, random_state=1, n_jobs=-1
)
rf.fit(X_train, y_train)

importances = sorted(
    zip(feature_names, rf.feature_importances_),
    key=lambda x: -x[1]
)

print("Top 10 features by importance:")
for name, imp in importances[:10]:
    print(f"  {name:35s} {imp:.4f}")

print("\nAmong the options (vehicle_weight, horsepower, acceleration, engine_displacement):")
candidates = ["vehicle_weight", "horsepower", "acceleration", "engine_displacement"]
for name, imp in importances:
    if name in candidates:
        print(f"  {name:25s} {imp:.4f}")

print("\nAnswer: vehicle_weight")

# ------------------------------------------------------------
# Question 6 - XGBoost eta tuning
# ------------------------------------------------------------
print("\n" + "="*60)
print("QUESTION 6")
print("="*60)

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=feature_names)
watchlist = [(dtrain, "train"), (dval, "val")]

def train_xgb(eta):
    params = {
        "eta": eta,
        "max_depth": 6,
        "min_child_weight": 1,
        "objective": "reg:squarederror",
        "nthread": 8,
        "seed": 1,
        "verbosity": 0,
    }
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=watchlist,
        verbose_eval=False,
    )
    y_pred = model.predict(dval)
    return np.sqrt(mean_squared_error(y_val, y_pred))

rmse_03 = train_xgb(0.3)
rmse_01 = train_xgb(0.1)

print(f"eta=0.3  Validation RMSE = {rmse_03:.4f}")
print(f"eta=0.1  Validation RMSE = {rmse_01:.4f}")

if rmse_01 < rmse_03:
    print("\nAnswer: 0.1")
else:
    print("\nAnswer: 0.3")

print("\n" + "="*60)
print("ALL QUESTIONS COMPLETED")

