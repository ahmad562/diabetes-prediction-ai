# ============================================================
# NAVTTC AI Project — Disease Prediction System
# Step 1: Data Loading & Exploration
# ============================================================

import pandas as pd
import numpy as np

# ── LOAD DATA ────────────────────────────────────────────────
df = pd.read_csv('data/diabetes.csv')

print("=" * 55)
print("   DIABETES DATASET — FIRST LOOK")
print("=" * 55)

# Shape
print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")

# First 5 rows
print("\n📋 First 5 Rows:")
print(df.head())

# Column names
print("\n📝 Column Names:")
for col in df.columns:
    print(f"   → {col}")

# Data types
print("\n🔢 Data Types:")
print(df.dtypes)

# ── STATISTICAL SUMMARY ──────────────────────────────────────
print("\n" + "=" * 55)
print("   STATISTICAL SUMMARY")
print("=" * 55)
print(df.describe().round(2))

# ── MISSING VALUES CHECK ─────────────────────────────────────
print("\n" + "=" * 55)
print("   MISSING VALUES CHECK")
print("=" * 55)
missing = df.isnull().sum()
print(missing)
print(f"\n✅ Total missing values: {missing.sum()}")

# ── TARGET COLUMN ANALYSIS ───────────────────────────────────
print("\n" + "=" * 55)
print("   TARGET COLUMN — Outcome")
print("=" * 55)
counts = df['Outcome'].value_counts()
total  = len(df)
print(f"   Not Diabetic (0): {counts[0]} patients ({counts[0]/total*100:.1f}%)")
print(f"   Diabetic     (1): {counts[1]} patients ({counts[1]/total*100:.1f}%)")

# ── ZERO VALUES CHECK ────────────────────────────────────────
print("\n" + "=" * 55)
print("   ZERO VALUES (Possible Missing Data)")
print("=" * 55)
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    zeros = (df[col] == 0).sum()
    pct   = zeros / total * 100
    print(f"   {col:<18}: {zeros} zeros ({pct:.1f}%)")

print("\n⚠️  These zeros are INVALID — a patient cannot have")
print("   0 glucose or 0 blood pressure. We will fix this next.")
print("\n✅ Data exploration complete!")