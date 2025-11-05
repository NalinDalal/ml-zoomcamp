import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import xgboost as xgb

# ========== DATA PREP ==========

# 1. Load dataset
df = pd.read_csv('https://raw.githubusercontent.com/alexeygrigorev/datasets/master/car_fuel_efficiency.csv')

# 2. Fill missing values with 0
df = df.fillna(0)

# 3. Define target and features
y = df['fuel_efficiency_mpg']
X = df.drop('fuel_efficiency_mpg', axis=1)

# 4. Train/val/test split 60/20/20
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.25, random_state=1)  # 0.25 * 0.8 = 0.2

# 5. DictVectorizer
dv = DictVectorizer(sparse=True)
train_dicts = X_train.to_dict(orient='records')
val_dicts = X_val.to_dict(orient='records')

X_train_dv = dv.fit_transform(train_dicts)
X_val_dv = dv.transform(val_dicts)

# ========== Q1. Decision Tree (max_depth=1) ==========

dt = DecisionTreeRegressor(max_depth=1, random_state=1)
dt.fit(X_train_dv, y_train)

feature_idx = dt.tree_.feature[0]
split_feature = dv.feature_names_[feature_idx]
print(f"Q1 - Feature used for split: {split_feature}")

# ========== Q2. Random Forest (n_estimators=10) ==========

rf = RandomForestRegressor(n_estimators=10, random_state=1, n_jobs=-1)
rf.fit(X_train_dv, y_train)
y_pred = rf.predict(X_val_dv)
mse = mean_squared_error(y_val, y_pred)
rmse = np.sqrt(mse)
print(f"Q2 - RMSE (n_estimators=10): {rmse:.3f}")

# ========== Q3. RMSE vs n_estimators ==========

scores = []
for n in range(10, 210, 10):
    rf = RandomForestRegressor(n_estimators=n, random_state=1, n_jobs=-1)
    rf.fit(X_train_dv, y_train)
    y_pred = rf.predict(X_val_dv)
    mse = mean_squared_error(y_val, y_pred)
    rmse=np.sqrt(mse)
    scores.append((n, rmse))

scores_df = pd.DataFrame(scores, columns=['n_estimators', 'rmse'])
best_point = scores_df.loc[scores_df['rmse'].idxmin()]
print(f"Q3 - RMSE stops improving after n_estimators={best_point['n_estimators']} (min RMSE={best_point['rmse']:.3f})")

# ========== Q4. Best max_depth by mean RMSE ==========

results = []
for depth in [10, 15, 20, 25]:
    rmses = []
    for n in range(10, 210, 10):
        rf = RandomForestRegressor(max_depth=depth, n_estimators=n, random_state=1, n_jobs=-1)
        rf.fit(X_train_dv, y_train)
        y_pred = rf.predict(X_val_dv)
        mse = mean_squared_error(y_val, y_pred) 
        rmse=np.sqrt(mse)
        rmses.append(rmse)
    results.append((depth, np.mean(rmses)))

results_df = pd.DataFrame(results, columns=['max_depth', 'mean_rmse'])
best_depth = results_df.loc[results_df['mean_rmse'].idxmin()]
print(f"Q4 - Best max_depth={best_depth['max_depth']} (mean RMSE={best_depth['mean_rmse']:.3f})")

# ========== Q5. Feature Importance ==========

rf = RandomForestRegressor(n_estimators=10, max_depth=20, random_state=1, n_jobs=-1)
rf.fit(X_train_dv, y_train)
importances = rf.feature_importances_
feature_names = dv.get_feature_names_out()

fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("Q5 - Top 5 important features:")
print(fi.head(5))
print(f"Q5 - Most important feature: {fi.idxmax()}")

# ========== Q6. XGBoost eta comparison ==========

dtrain = xgb.DMatrix(X_train_dv, label=y_train)
dval = xgb.DMatrix(X_val_dv, label=y_val)
watchlist = [(dtrain, 'train'), (dval, 'val')]

xgb_params = {
    'max_depth': 6,
    'min_child_weight': 1,
    'objective': 'reg:squarederror',
    'nthread': 8,
    'seed': 1,
    'verbosity': 0,
}

for eta in [0.3, 0.1]:
    params = dict(xgb_params)
    params['eta'] = eta
    model = xgb.train(params, dtrain, num_boost_round=100, evals=watchlist, verbose_eval=False)
    y_pred = model.predict(dval)
    mse = mean_squared_error(y_val, y_pred) 
    rmse=np.sqrt(mse)
    #rmse = mean_squared_error(y_val, y_pred, squared=False)
    print(f"Q6 - eta={eta}: RMSE={rmse:.3f}")

