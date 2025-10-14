# course_lead_scoring_analysis.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# -------------------------
# Load data
# -------------------------
df = pd.read_csv('course_lead_scoring.csv')

# -------------------------
# Identify categorical & numerical features
# -------------------------
target = 'converted'
categorical = df.select_dtypes(include=['object']).columns.tolist()
numerical = df.select_dtypes(include=['int64','float64']).columns.tolist()
if target in numerical:
    numerical.remove(target)

# -------------------------
# Fill missing values
# -------------------------
df[categorical] = df[categorical].fillna('NA')
df[numerical] = df[numerical].fillna(0.0)

# -------------------------
# Split data: train/val/test 60/20/20
# -------------------------
df_train_full, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_train_full, test_size=0.25, random_state=1)

# -------------------------
# Question 1: ROC AUC for numerical features
# -------------------------
print("=== ROC AUC Feature Importance ===")
for col in numerical:
    auc = roc_auc_score(df_train[target], df_train[col])
    if auc < 0.5:
        auc = roc_auc_score(df_train[target], -df_train[col])
    print(f"{col}: {round(auc,3)}")

# -------------------------
# Question 2: Logistic Regression AUC
# -------------------------
dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(df_train.to_dict(orient='records'))
X_val = dv.transform(df_val.to_dict(orient='records'))
y_train = df_train[target].values
y_val = df_val[target].values

model = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000)
model.fit(X_train, y_train)

y_val_pred = model.predict_proba(X_val)[:,1]
auc_val = roc_auc_score(y_val, y_val_pred)
print(f"\nValidation AUC: {round(auc_val,3)}")

# -------------------------
# Question 3: Precision-Recall curves & intersection
# -------------------------
thresholds = np.arange(0.0, 1.01, 0.01)
precisions, recalls = [], []

for t in thresholds:
    y_pred = (y_val_pred >= t).astype(int)
    tp = ((y_pred==1) & (y_val==1)).sum()
    fp = ((y_pred==1) & (y_val==0)).sum()
    fn = ((y_pred==0) & (y_val==1)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    precisions.append(precision)
    recalls.append(recall)

plt.plot(thresholds, precisions, label='Precision')
plt.plot(thresholds, recalls, label='Recall')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.legend()
plt.title('Precision-Recall vs Threshold')
plt.show()

intersection = thresholds[np.argmin(np.abs(np.array(precisions)-np.array(recalls)))]
print(f"Precision-Recall Intersection Threshold: {round(intersection,3)}")

# -------------------------
# Question 4: F1 score
# -------------------------
prec_arr = np.array(precisions)
rec_arr = np.array(recalls)
f1_scores = 2 * prec_arr * rec_arr / (prec_arr + rec_arr + 1e-10)
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Threshold with maximal F1: {round(best_threshold,2)}")

# -------------------------
# Question 5: 5-Fold CV
# -------------------------
X_full_train = dv.fit_transform(df_train_full.to_dict(orient='records'))
y_full_train = df_train_full[target].values
kf = KFold(n_splits=5, shuffle=True, random_state=1)

auc_scores = []
for train_idx, val_idx in kf.split(X_full_train):
    X_tr, X_v = X_full_train[train_idx], X_full_train[val_idx]
    y_tr, y_v = y_full_train[train_idx], y_full_train[val_idx]
    
    model = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000)
    model.fit(X_tr, y_tr)
    y_pred = model.predict_proba(X_v)[:,1]
    auc_scores.append(roc_auc_score(y_v, y_pred))

print(f"5-Fold CV AUC Std: {round(np.std(auc_scores),3)}")

# -------------------------
# Question 6: Hyperparameter tuning
# -------------------------
C_values = [0.000001, 0.001, 1]
results = []

for C in C_values:
    aucs = []
    for train_idx, val_idx in kf.split(X_full_train):
        X_tr, X_v = X_full_train[train_idx], X_full_train[val_idx]
        y_tr, y_v = y_full_train[train_idx], y_full_train[val_idx]
        
        model = LogisticRegression(solver='liblinear', C=C, max_iter=1000)
        model.fit(X_tr, y_tr)
        y_pred = model.predict_proba(X_v)[:,1]
        aucs.append(roc_auc_score(y_v, y_pred))
    
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    results.append((C, round(mean_auc,3), round(std_auc,3)))

print("\nHyperparameter Tuning Results (C, mean AUC, std):")
for r in results:
    print(r)

