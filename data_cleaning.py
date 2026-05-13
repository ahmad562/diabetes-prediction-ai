# ============================================================
# NAVTTC AI Project — Disease Prediction System
# Step 2: Data Cleaning & Preprocessing
# ============================================================

import pandas as pd
import numpy as np

# ── LOAD RAW DATA ────────────────────────────────────────────
df = pd.read_csv('data/diabetes.csv')
print(f"✅ Raw data loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── STEP 1: REPLACE INVALID ZEROS WITH NaN ───────────────────
# These columns cannot have 0 as a real value medically
invalid_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

df[invalid_zero_cols] = df[invalid_zero_cols].replace(0, np.nan)

print("\n📊 Missing values AFTER replacing zeros with NaN:")
print(df.isnull().sum())

# ── STEP 2: FILL NaN WITH COLUMN MEDIAN ──────────────────────
# We use MEDIAN (not mean) because median is not affected
# by extreme outlier values in medical data
for col in invalid_zero_cols:
    median_val = df[col].median()
    df[col]    = df[col].fillna(median_val)
    print(f"   ✅ {col:<18} → filled with median = {median_val:.2f}")

# ── STEP 3: VERIFY NO MISSING VALUES REMAIN ──────────────────
print(f"\n✅ Missing values after cleaning: {df.isnull().sum().sum()}")

# ── STEP 4: FEATURE SCALING ──────────────────────────────────
# Some ML models (like Logistic Regression) work better
# when all features are on the same scale (0 to 1)
from sklearn.preprocessing import StandardScaler

feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# Split features (X) and target (y) BEFORE scaling
X = df[feature_cols]
y = df['Outcome']

print(f"\n📐 Feature matrix X shape : {X.shape}")
print(f"📐 Target vector  y shape : {y.shape}")
print(f"📐 Diabetic cases          : {y.sum()} / {len(y)}")

# Scale features
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert back to DataFrame so columns have names
X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

print("\n📊 Scaled feature sample (first 3 rows):")
print(X_scaled.head(3).round(3))

# ── STEP 5: SAVE CLEANED DATA ────────────────────────────────
# Save cleaned (unscaled) version for EDA visualizations
df.to_csv('data/diabetes_cleaned.csv', index=False)

# Save scaled X and y for model training later
X_scaled['Outcome'] = y.values
X_scaled.to_csv('data/diabetes_scaled.csv', index=False)

print("\n✅ Saved: data/diabetes_cleaned.csv  (for visualizations)")
print("✅ Saved: data/diabetes_scaled.csv   (for model training)")
print("\n🎉 Data cleaning complete! Ready for EDA.")