import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --------------------------
# Load dataset
# --------------------------
df = pd.read_csv("course_lead_scoring.csv")

# --------------------------
# Data Preparation
# --------------------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna("NA")
    else:
        df[col] = df[col].fillna(0.0)

# --------------------------
# Q1: Most frequent industry
# --------------------------
industry_mode = df['industry'].mode()[0]
print("Q1 - Most frequent industry:", industry_mode)

# --------------------------
# Q2: Correlation matrix
# --------------------------
numeric_cols = df.select_dtypes(include=np.number).columns
corr_matrix = df[numeric_cols].corr()
print("Q2 - Correlation matrix:\n", corr_matrix)

pairs = [
    ('interaction_count', 'lead_score'),
    ('number_of_courses_viewed', 'lead_score'),
    ('number_of_courses_viewed', 'interaction_count'),
    ('annual_income', 'interaction_count')
]

max_corr = None
max_pair = None
for a, b in pairs:
    c = corr_matrix.loc[a, b]
    if max_corr is None or abs(c) > abs(max_corr):
        max_corr = c
        max_pair = (a, b)
print("Q2 - Pair with highest correlation:", max_pair)

# --------------------------
# Split data
# --------------------------
y = df['converted']
X = df.drop(columns=['converted'])

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# --------------------------
# Q3: Mutual Information
# --------------------------
categorical_cols = X_train.select_dtypes(include='object').columns
X_train_cat = X_train[categorical_cols].copy()

# Encode categorical features as numbers
encoder = OrdinalEncoder()
X_train_encoded = encoder.fit_transform(X_train_cat)

mi_scores = mutual_info_classif(X_train_encoded, y_train, discrete_features=True)
mi_dict = dict(zip(categorical_cols, mi_scores))
mi_sorted = sorted(mi_dict.items(), key=lambda x: x[1], reverse=True)
print("Q3 - Mutual Information scores:", {k: round(v, 2) for k, v in mi_sorted})
print("Q3 - Highest MI:", mi_sorted[0][0])

# --------------------------
# Q4: Logistic Regression
# --------------------------
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_enc = ohe.fit_transform(X_train)
X_val_enc = ohe.transform(X_val)

model = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000, random_state=42)
model.fit(X_train_enc, y_train)
y_val_pred = model.predict(X_val_enc)
acc_val = round(accuracy_score(y_val, y_val_pred), 2)
print("Q4 - Validation accuracy:", acc_val)

# --------------------------
# Q5: Feature elimination
# --------------------------
feature_names = ohe.get_feature_names_out(X_train.columns)
original_acc = accuracy_score(y_val, model.predict(X_val_enc))

diffs = {}
for i, f in enumerate(feature_names):
    mask = [j for j in range(len(feature_names)) if j != i]
    model_tmp = LogisticRegression(solver='liblinear', C=1.0, max_iter=1000, random_state=42)
    model_tmp.fit(X_train_enc[:, mask], y_train)
    acc_tmp = accuracy_score(y_val, model_tmp.predict(X_val_enc[:, mask]))
    diffs[f] = original_acc - acc_tmp

# Sum differences per original feature
feature_diff = {col: 0 for col in X_train.columns}
for f_enc, diff in diffs.items():
    for col in X_train.columns:
        if f_enc.startswith(col + "_"):
            feature_diff[col] += diff
            break

min_diff_feature = min(feature_diff, key=lambda k: abs(feature_diff[k]))
print("Q5 - Least useful feature:", min_diff_feature)

# --------------------------
# Q6: Regularized Logistic Regression
# --------------------------
C_values = [0.01, 0.1, 1, 10, 100]
best_acc = 0
best_C = None

for C in C_values:
    model = LogisticRegression(solver='liblinear', C=C, max_iter=1000, random_state=42)
    model.fit(X_train_enc, y_train)
    acc = round(accuracy_score(y_val, model.predict(X_val_enc)), 3)
    print(f"C={C}, Validation accuracy={acc}")
    if acc > best_acc:
        best_acc = acc
        best_C = C

print("Q6 - Best C:", best_C)

