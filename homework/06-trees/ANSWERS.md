# Machine Learning Zoomcamp 2026 – Homework 6 Answers

**Dataset:** car_fuel_efficiency_2026.csv  
**Target:** `fuel_efficiency_mpg`

---

### Question 1
**Which original feature is used for splitting the data? (DecisionTreeRegressor, max_depth=1)**

**Answer:** `model_year`

---

### Question 2
**What's the RMSE of the Random Forest (n_estimators=10, random_state=1) on the validation data?**

**Answer:** `1.837`

---

### Question 3
**Which value of `n_estimators` gives the lowest validation RMSE?**  
Tried: [10, 50, 100, 150]

**Answer:** `150`

---

### Question 4
**What's the best `max_depth` using the mean RMSE?**  
Tried depths: [10, 15, 20, 25]  
For each depth, average RMSE over n_estimators ∈ {10, 50, 100, 150}

**Answer:** `10`

---

### Question 5
**What's the most important feature (among the four options)?**  
Model: RandomForestRegressor(n_estimators=10, max_depth=20, random_state=1)

Options:
- vehicle_weight
- horsepower
- acceleration
- engine_displacement

**Answer:** `vehicle_weight`

---

### Question 6
**Which `eta` leads to the best RMSE score on the validation dataset?**  
XGBoost, 100 rounds, max_depth=6

- eta = 0.3
- eta = 0.1

**Answer:** `0.1`

---

### How to reproduce
```bash
pip install pandas numpy scikit-learn xgboost
python homework06_solution.py
```
