# ============================================================
# NAVTTC AI Project — Disease Prediction System
# Step 3: Data Visualization & EDA
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── LOAD CLEANED DATA ────────────────────────────────────────
df = pd.read_csv('data/diabetes_cleaned.csv')
print("✅ Cleaned data loaded for visualization")

# Style
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'Segoe UI'

# Separate diabetic / non-diabetic for comparison plots
diabetic     = df[df['Outcome'] == 1]
non_diabetic = df[df['Outcome'] == 0]

feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# ============================================================
# CHART 1 — Target Distribution (Pie + Bar)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Chart 1 — Target Variable Distribution', fontsize=15, fontweight='bold', y=1.02)

# Pie chart
labels  = ['Not Diabetic', 'Diabetic']
sizes   = [500, 268]
colors  = ['#0D9488', '#6366F1']
explode = (0, 0.07)
axes[0].pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors,
            explode=explode, startangle=90,
            textprops={'fontsize': 12})
axes[0].set_title('Patient Distribution', fontweight='bold')

# Bar chart
counts = df['Outcome'].value_counts()
bars   = axes[1].bar(['Not Diabetic (0)', 'Diabetic (1)'],
                     [counts[0], counts[1]],
                     color=['#0D9488', '#6366F1'], width=0.5, edgecolor='white')
axes[1].set_title('Patient Count', fontweight='bold')
axes[1].set_ylabel('Number of Patients')
for bar in bars:
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 8,
                 str(int(bar.get_height())),
                 ha='center', fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 600)
axes[1].grid(axis='y', alpha=0.4)

plt.tight_layout()
plt.savefig('data/chart1_target_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 1 saved")

# ============================================================
# CHART 2 — Correlation Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle('Chart 2 — Feature Correlation Heatmap', fontsize=15, fontweight='bold')

corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, ax=ax, linewidths=0.5,
            annot_kws={'size': 10}, vmin=-1, vmax=1,
            cbar_kws={'label': 'Correlation Coefficient'})
ax.set_title('Stronger color = stronger relationship', fontsize=11,
             color='gray', pad=10)

plt.tight_layout()
plt.savefig('data/chart2_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 2 saved")

# ============================================================
# CHART 3 — Feature Distributions (Diabetic vs Not)
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Chart 3 — Feature Distributions: Diabetic vs Non-Diabetic',
             fontsize=15, fontweight='bold')
axes = axes.flatten()

for i, col in enumerate(feature_cols):
    axes[i].hist(non_diabetic[col], bins=25, alpha=0.6,
                 color='#0D9488', label='Not Diabetic', edgecolor='white')
    axes[i].hist(diabetic[col],     bins=25, alpha=0.6,
                 color='#6366F1', label='Diabetic',     edgecolor='white')
    axes[i].set_title(col, fontweight='bold', fontsize=11)
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Count')
    axes[i].legend(fontsize=8)
    axes[i].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('data/chart3_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 3 saved")

# ============================================================
# CHART 4 — Box Plots (Outlier Detection)
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Chart 4 — Box Plots by Diabetes Outcome',
             fontsize=15, fontweight='bold')
axes = axes.flatten()

for i, col in enumerate(feature_cols):
    sns.boxplot(x='Outcome', y=col, data=df,
                palette={'0': '#0D9488', '1': '#6366F1'},
                ax=axes[i], width=0.5)
    axes[i].set_title(col, fontweight='bold', fontsize=11)
    axes[i].set_xticklabels(['Not Diabetic', 'Diabetic'], fontsize=9)
    axes[i].set_xlabel('')
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('data/chart4_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 4 saved")

# ============================================================
# CHART 5 — Top Correlations with Outcome (Bar)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
fig.suptitle('Chart 5 — Feature Correlation with Diabetes Outcome',
             fontsize=15, fontweight='bold')

outcome_corr = df.corr()['Outcome'].drop('Outcome').sort_values(ascending=False)
colors_bar   = ['#6366F1' if v > 0 else '#0D9488' for v in outcome_corr]
bars = ax.barh(outcome_corr.index, outcome_corr.values,
               color=colors_bar, edgecolor='white', height=0.55)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Correlation Coefficient', fontsize=12)
ax.set_title('Purple = positive correlation with diabetes', color='gray', fontsize=10)
ax.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, outcome_corr.values):
    ax.text(val + 0.005 if val >= 0 else val - 0.005,
            bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center',
            ha='left' if val >= 0 else 'right', fontsize=10)

plt.tight_layout()
plt.savefig('data/chart5_outcome_correlations.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 5 saved")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 55)
print("   EDA INSIGHTS SUMMARY")
print("=" * 55)
print(f"\n🔑 Top 3 features correlated with diabetes:")
top3 = outcome_corr.abs().sort_values(ascending=False).head(3)
for feat, val in top3.items():
    print(f"   → {feat:<28} correlation = {val:.3f}")
print("\n📁 All 5 charts saved in data/ folder")
print("✅ Visualization complete! Ready for model training.")