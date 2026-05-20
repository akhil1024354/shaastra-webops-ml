import pandas as pd 
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from scipy.stats import uniform, randint
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Load data ──────────────────────────────────────────
df = pd.read_csv(os.path.join(BASE_DIR, 'IOH_data_coord_app.csv'))
print(df.head())
print(df.info())
print(df['isPresent'].value_counts())
print(f"Empty rows : \n{df.isnull().sum()}")
print(df.describe())

# ── Clean ──────────────────────────────────────────────
df['collegeName'] = df['collegeName'].fillna('Unknown')
df['companyName'] = df['companyName'].fillna('Unknown')

# ── Label encode ───────────────────────────────────────
df['registerType_enc'] = LabelEncoder().fit_transform(df['registerType'])
df['category_enc']     = LabelEncoder().fit_transform(df['category'])
# Removed state encoding as requested
# df['state_enc']        = LabelEncoder().fit_transform(df['state']) 
print(df.sample(10))

# ── Frequency encode city ──────────────────────────────
city_freq    = df['city'].value_counts(normalize=True)
df['city_freq'] = df['city'].map(city_freq)

# ── Derived features ───────────────────────────────────
df['has_college']   = (df['collegeName'] != 'Unknown').astype(int)
df['has_company']   = (df['companyName'] != 'Unknown').astype(int)
df['groupSize_log'] = np.log1p(df['groupSize'])

# ── Define X and y ─────────────────────────────────────
# Removed 'state_enc' from FEATURES list
FEATURES = [
    'registerType_enc', 'category_enc', 
    'city_freq', 'groupSize', 'groupSize_log',
    'has_college', 'has_company'
]
X = df[FEATURES]
y = df['isPresent']

print(X.head())
print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)

# ── Train/test split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))

# ══════════════════════════════════════════════════════════════════
#  BASELINE MODELS
#  — n_estimators=10000 removed from rf and gb
#  — 10k trees is overkill, hits ceiling at ~500, just wastes time
# ══════════════════════════════════════════════════════════════════
print("\n⏳ Training baseline models...")

lr = LogisticRegression(max_iter=10000, random_state=42)
rf = RandomForestClassifier(n_estimators=500, random_state=42)
gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
gb.fit(X_train, y_train)

print("All models trained ✅")

lr_pred  = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]

rf_pred  = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

gb_pred  = gb.predict(X_test)
gb_proba = gb.predict_proba(X_test)[:, 1]

print("Predictions made ✅")

lr_auc = roc_auc_score(y_test, lr_proba)
rf_auc = roc_auc_score(y_test, rf_proba)
gb_auc = roc_auc_score(y_test, gb_proba)

print(f"\n📊 BASELINE AUC SCORES")
print(f"Logistic Regression AUC: {lr_auc:.3f}")
print(f"Random Forest AUC:       {rf_auc:.3f}")
print(f"Gradient Boosting AUC:   {gb_auc:.3f}")


# ══════════════════════════════════════════════════════════════════
#  HYPERPARAMETER TUNING — Random Forest
# ══════════════════════════════════════════════════════════════════
print("\n⏳ Tuning Random Forest (this may take ~1 min)...")

rf_param_dist = {
    'n_estimators': randint(100, 1000),  # try any int between 100 and 1000
    'max_depth':    randint(2, 10),      # how deep each tree goes
    'max_features': ['sqrt', 'log2'],    # features considered per split
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    rf_param_dist,
    n_iter=30,           # try 30 random combinations
    cv=5,                # 5-fold cross validation
    scoring='roc_auc',   # optimise for AUC specifically
    n_jobs=-1,           # use all CPU cores in parallel
    random_state=42,
    verbose=1
)

rf_search.fit(X_train, y_train)

best_rf     = rf_search.best_estimator_
best_rf_auc = roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1])

print(f"\n✅ Best RF params   : {rf_search.best_params_}")
print(f"✅ Best RF CV AUC   : {rf_search.best_score_:.3f}")
print(f"✅ Best RF Test AUC : {best_rf_auc:.3f}  (baseline was {rf_auc:.3f})")


# ══════════════════════════════════════════════════════════════════
#  HYPERPARAMETER TUNING — Gradient Boosting
# ══════════════════════════════════════════════════════════════════
print("\n⏳ Tuning Gradient Boosting (this may take ~2 mins)...")

gb_param_dist = {
    'n_estimators':  randint(100, 1000),
    'learning_rate': uniform(0.001, 0.2),  # uniform samples any float in this range
    'max_depth':     randint(2, 6),        # keep low for GB
    'subsample':     uniform(0.6, 0.4),    # between 0.6 and 1.0
}

gb_search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    gb_param_dist,
    n_iter=30,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

gb_search.fit(X_train, y_train)

best_gb     = gb_search.best_estimator_
best_gb_auc = roc_auc_score(y_test, best_gb.predict_proba(X_test)[:, 1])

print(f"\n✅ Best GB params   : {gb_search.best_params_}")
print(f"✅ Best GB CV AUC   : {gb_search.best_score_:.3f}")
print(f"✅ Best GB Test AUC : {best_gb_auc:.3f}  (baseline was {gb_auc:.3f})")

# ══════════════════════════════════════════════════════════════════
#  FINAL SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*52)
print("📊 BASELINE vs TUNED — FINAL COMPARISON")
print("="*52)
print(f"{'Model':<25} {'Baseline':>10} {'Tuned':>8} {'Gain':>8}")
print("-"*52)
print(f"{'Logistic Regression':<25} {lr_auc:>10.3f} {'N/A':>8} {'—':>8}")
print(f"{'Random Forest':<25} {rf_auc:>10.3f} {best_rf_auc:>8.3f} {best_rf_auc-rf_auc:>+8.3f}")
print(f"{'Gradient Boosting':<25} {gb_auc:>10.3f} {best_gb_auc:>8.3f} {best_gb_auc-gb_auc:>+8.3f}")
print("="*52)

# ══════════════════════════════════════════════════════════════════
#  ROC CURVES — Baseline (dashed) vs Tuned (solid)
# ══════════════════════════════════════════════════════════════════
plt.figure(figsize=(10, 6))

# Baseline — dashed lines
for name, proba in [
    ("LR baseline",  lr_proba),
    ("RF baseline",  rf_proba),
    ("GB baseline",  gb_proba),
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, lw=1.5, linestyle='--', alpha=0.5,
             label=f"{name} (AUC={auc:.3f})")

# Tuned — solid lines, thicker
for name, model in [
    ("RF tuned",  best_rf),
    ("GB tuned",  best_gb),
]:
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, lw=2.5, label=f"{name} (AUC={auc:.3f})")

plt.plot([0,1], [0,1], 'k--', label="Random baseline (AUC=0.5)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Baseline vs Tuned Models")
plt.legend(fontsize=9)
plt.tight_layout()
plt.show()

# ══════════════════════════════════════════════════════════════════
#  CONFUSION MATRIX — Best tuned model
# ══════════════════════════════════════════════════════════════════
best_overall      = best_rf if best_rf_auc >= best_gb_auc else best_gb
best_overall_name = "Tuned RF" if best_rf_auc >= best_gb_auc else "Tuned GB"

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_overall.predict(X_test),
    display_labels=['No Show', 'Attended'],
    cmap='Blues'
)

plt.title(f"Confusion Matrix — {best_overall_name}")
plt.tight_layout()
plt.show()