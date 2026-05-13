# ============================================================
# NAVTTC AI Project — Disease Prediction System
# Step 4: Model Training & Evaluation
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      confusion_matrix, roc_auc_score,
                                      roc_curve, classification_report)
import pickle

# ── LOAD SCALED DATA ─────────────────────────────────────────
df     = pd.read_csv('data/diabetes_scaled.csv')
X      = df.drop('Outcome', axis=1)
y      = df['Outcome']
print(f"✅ Scaled data loaded: {X.shape[0]} rows × {X.shape[1]} features")

# ── TRAIN / TEST SPLIT ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✅ Training set : {X_train.shape[0]} rows")
print(f"✅ Testing set  : {X_test.shape[0]} rows")

# ── DEFINE 3 MODELS ──────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree':       DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest':       RandomForestClassifier(random_state=42,
                                                  n_estimators=100, max_depth=6),
}

# ── TRAIN & EVALUATE ALL MODELS ──────────────────────────────
print("\n" + "=" * 60)
print("   TRAINING & EVALUATING ALL 3 MODELS")
print("=" * 60)

results     = {}
predictions = {}

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc  = accuracy_score (y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score   (y_test, y_pred)
    f1   = f1_score       (y_test, y_pred)
    auc  = roc_auc_score  (y_test, y_proba)

    # Cross-validation (5-fold) — more reliable than single split
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

    results[name] = {
        'Accuracy':  acc,  'Precision': prec,
        'Recall':    rec,  'F1-Score':  f1,
        'ROC-AUC':   auc,
        'CV Mean':   cv_scores.mean(),
        'CV Std':    cv_scores.std()
    }
    predictions[name] = (y_pred, y_proba)

    print(f"\n🤖 {name}")
    print(f"   Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"   F1-Score  : {f1:.4f}")
    print(f"   ROC-AUC   : {auc:.4f}")
    print(f"   CV Score  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── COMPARISON TABLE ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   MODEL COMPARISON TABLE")
print("=" * 60)
results_df = pd.DataFrame(results).T
results_df = results_df.round(4)
print(results_df.to_string())

best_model_name = results_df['Accuracy'].idxmax()
best_accuracy   = results_df['Accuracy'].max()
print(f"\n🏆 Best Model : {best_model_name}")
print(f"🏆 Accuracy   : {best_accuracy*100:.1f}%")

# ── CONFUSION MATRICES ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices — All 3 Models', fontsize=14, fontweight='bold')

colors = ['#0D9488', '#6366F1', '#34D399']
for i, (name, model) in enumerate(models.items()):
    y_pred = predictions[name][0]
    cm     = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                cmap=sns.light_palette(colors[i], as_cmap=True),
                xticklabels=['Not Diabetic', 'Diabetic'],
                yticklabels=['Not Diabetic', 'Diabetic'],
                linewidths=1)
    acc = results[name]['Accuracy']
    axes[i].set_title(f'{name}\nAccuracy: {acc*100:.1f}%', fontweight='bold')
    axes[i].set_ylabel('Actual')
    axes[i].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('data/chart6_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 6 saved — Confusion Matrices")

# ── ROC CURVES ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
line_colors = ['#0D9488', '#6366F1', '#34D399']

for i, (name, model) in enumerate(models.items()):
    y_proba  = predictions[name][1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc      = results[name]['ROC-AUC']
    ax.plot(fpr, tpr, color=line_colors[i], lw=2,
            label=f'{name} (AUC = {auc:.3f})')

ax.plot([0,1], [0,1], 'k--', lw=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('data/chart7_roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 7 saved — ROC Curves")

# ── FEATURE IMPORTANCE (Random Forest) ──────────────────────
rf_model    = models['Random Forest']
importances = rf_model.feature_importances_
feat_df     = pd.DataFrame({
    'Feature':    X.columns,
    'Importance': importances
}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(feat_df['Feature'], feat_df['Importance'],
               color='#0D9488', edgecolor='white', height=0.6)
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Feature Importance — Random Forest', fontsize=14, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, feat_df['Importance']):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig('data/chart8_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Chart 8 saved — Feature Importance")

# ── SAVE BEST MODEL ──────────────────────────────────────────
best_model = models[best_model_name]
with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save scaler too — needed for the Streamlit app
from sklearn.preprocessing import StandardScaler
raw_df  = pd.read_csv('data/diabetes_cleaned.csv')
X_raw   = raw_df.drop('Outcome', axis=1)
scaler  = StandardScaler()
scaler.fit(X_raw)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n✅ Best model saved  → model.pkl  ({best_model_name})")
print(f"✅ Scaler saved      → scaler.pkl")
print("\n🎉 Model training complete! Ready to build the app.")