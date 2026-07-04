# =============================================================================
#  TITANIC SURVIVAL PREDICTION — Complete Beginner-Friendly Code
# =============================================================================
#
#  HOW TO RUN:
#  1. Install required libraries (run this in terminal):
#       pip install pandas numpy scikit-learn matplotlib seaborn
#
#  2. Place your CSV file in the same folder as this script
#
#  3. Run:
#       python titanic_survival_prediction.py
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # <-- DELETE this line if running in Jupyter Notebook
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# STEP 1 — LOAD THE DATA
# =============================================================================
# Read the CSV file into a DataFrame (a table in Python)

df = pd.read_csv('Titanic-Dataset.csv')

print("=" * 60)
print("STEP 1: DATA OVERVIEW")
print("=" * 60)
print(f"Total passengers : {len(df)}")
print(f"Total columns    : {len(df.columns)}")
print(f"\nColumn names:\n{list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nMissing values per column:")
print(df.isnull().sum())
print(f"\nSurvival counts:")
print(df['Survived'].value_counts())
print(f"Survival rate: {df['Survived'].mean()*100:.1f}%")


# =============================================================================
# STEP 2 — HANDLE MISSING VALUES
# =============================================================================
# Some passengers have blank Age, Cabin, or Embarked values.
# We fill these blanks with sensible guesses so the model can work.

print("\n" + "=" * 60)
print("STEP 2: HANDLING MISSING VALUES")
print("=" * 60)

# Fill missing Age with the median (middle value) of all ages
df['Age'] = df['Age'].fillna(df['Age'].median())
print(f"Age filled with median: {df['Age'].median()}")

# Fill missing Embarked with the most common port
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
print(f"Embarked filled with most common port: {df['Embarked'].mode()[0]}")

# Fill missing Fare with the median fare
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
print(f"Fare filled with median: {df['Fare'].median()}")

# Cabin is missing for 77% — create a YES/NO column instead
df['CabinKnown'] = df['Cabin'].notna().astype(int)
print(f"CabinKnown column created (1=known, 0=unknown)")


# =============================================================================
# STEP 3 — FEATURE ENGINEERING (Creating new useful columns)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 60)

# Extract title from passenger name (Mr, Mrs, Miss, Master, etc.)
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)

# Group rare titles into one category
rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don',
               'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
df['Title'] = df['Title'].replace(rare_titles, 'Rare')
df['Title'] = df['Title'].replace('Mlle', 'Miss')
df['Title'] = df['Title'].replace('Ms',   'Miss')
df['Title'] = df['Title'].replace('Mme',  'Mrs')

print(f"Titles found: {df['Title'].unique()}")
print(f"Title survival rates:\n{df.groupby('Title')['Survived'].mean().round(2)}")

# Family size = siblings + spouses + parents + children + self
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
print(f"\nFamilySize range: {df['FamilySize'].min()} to {df['FamilySize'].max()}")

# Is the passenger travelling alone?
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
alone_survival = df.groupby('IsAlone')['Survived'].mean()
print(f"Survival — Alone: {alone_survival[1]:.1%}, With family: {alone_survival[0]:.1%}")


# =============================================================================
# STEP 4 — ENCODE CATEGORICAL COLUMNS (Convert text to numbers)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 4: ENCODING TEXT COLUMNS AS NUMBERS")
print("=" * 60)

le = LabelEncoder()

df['Sex_enc']      = le.fit_transform(df['Sex'])        # male=1, female=0
df['Embarked_enc'] = le.fit_transform(df['Embarked'])   # C=0, Q=1, S=2
df['Title_enc']    = le.fit_transform(df['Title'])      # each title gets a number

print("Sex encoding      :", dict(zip(df['Sex'].unique(), df['Sex_enc'].unique())))
print("Embarked encoding :", dict(zip(df['Embarked'].unique(), df['Embarked_enc'].unique())))
print("Titles encoded successfully.")


# =============================================================================
# STEP 5 — SELECT FEATURES AND TARGET
# =============================================================================

print("\n" + "=" * 60)
print("STEP 5: SELECTING FEATURES AND TARGET")
print("=" * 60)

features = [
    'Pclass',        # Ticket class (1=1st, 2=2nd, 3=3rd)
    'Sex_enc',       # Gender (0=female, 1=male)
    'Age',           # Age in years
    'SibSp',         # Number of siblings/spouses aboard
    'Parch',         # Number of parents/children aboard
    'Fare',          # Ticket price
    'Embarked_enc',  # Port of embarkation
    'FamilySize',    # Total family size
    'IsAlone',       # Travelling alone? (1=yes, 0=no)
    'CabinKnown',    # Was cabin recorded? (1=yes, 0=no)
    'Title_enc'      # Passenger title encoded
]

X = df[features]    # Features (inputs to the model)
y = df['Survived']  # Target (what we want to predict)

print(f"Features : {features}")
print(f"X shape  : {X.shape}")
print(f"y shape  : {y.shape}")


# =============================================================================
# STEP 6 — TRAIN / TEST SPLIT
# =============================================================================

print("\n" + "=" * 60)
print("STEP 6: SPLITTING DATA INTO TRAIN AND TEST SETS")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% goes to test set
    random_state=42,    # fixed seed — same split every time
    stratify=y          # keep same survival ratio in both sets
)

print(f"Training set : {X_train.shape[0]} passengers")
print(f"Test set     : {X_test.shape[0]} passengers")
print(f"Train survival rate : {y_train.mean():.1%}")
print(f"Test  survival rate : {y_test.mean():.1%}")


# =============================================================================
# STEP 7 — TRAIN THE MODELS
# =============================================================================

print("\n" + "=" * 60)
print("STEP 7: TRAINING MODELS")
print("=" * 60)

# Model 1: Logistic Regression
print("Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc   = accuracy_score(y_test, lr_preds)
print(f"  Logistic Regression Accuracy : {lr_acc*100:.1f}%")

# Model 2: Random Forest (200 decision trees voting together)
print("Training Random Forest (200 trees)...")
rf = RandomForestClassifier(
    n_estimators=200,   # number of trees
    max_depth=6,        # how deep each tree can grow
    random_state=42
)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
print(f"  Random Forest Accuracy       : {rf_acc*100:.1f}%")

# Cross-validation: tests model on 5 different splits for reliability
print("Running 5-fold cross-validation...")
rf_cv = cross_val_score(rf, X, y, cv=5)
print(f"  CV Scores : {[round(s,4) for s in rf_cv]}")
print(f"  CV Mean   : {rf_cv.mean()*100:.1f}%")


# =============================================================================
# STEP 8 — EVALUATE THE MODELS
# =============================================================================

print("\n" + "=" * 60)
print("STEP 8: MODEL EVALUATION")
print("=" * 60)

print("\n--- Logistic Regression Report ---")
print(classification_report(y_test, lr_preds,
                            target_names=['Did Not Survive', 'Survived']))

print("\n--- Random Forest Report ---")
print(classification_report(y_test, rf_preds,
                            target_names=['Did Not Survive', 'Survived']))

cm = confusion_matrix(y_test, rf_preds)
print("\n--- Confusion Matrix (Random Forest) ---")
print("                   Predicted: Died   Predicted: Survived")
print(f"Actually Died  :        {cm[0][0]}                  {cm[0][1]}")
print(f"Actually Lived :        {cm[1][0]}                  {cm[1][1]}")
print(f"\nCorrect predictions : {cm[0][0] + cm[1][1]}")
print(f"Wrong  predictions  : {cm[0][1] + cm[1][0]}")


# =============================================================================
# STEP 9 — FEATURE IMPORTANCE
# =============================================================================

print("\n" + "=" * 60)
print("STEP 9: FEATURE IMPORTANCE")
print("=" * 60)

fi = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print(fi.round(4).to_string())


# =============================================================================
# STEP 10 — PREDICT FOR A NEW PASSENGER
# =============================================================================

print("\n" + "=" * 60)
print("STEP 10: PREDICT SURVIVAL FOR CUSTOM PASSENGERS")
print("=" * 60)

# Example 1: 25-year-old female, 1st class, travelling alone, fare=72
new_passenger = pd.DataFrame([{
    'Pclass'      : 1,       # 1st class
    'Sex_enc'     : 0,       # female
    'Age'         : 25,
    'SibSp'       : 0,
    'Parch'       : 0,
    'Fare'        : 72.0,
    'Embarked_enc': 0,       # port C
    'FamilySize'  : 1,
    'IsAlone'     : 1,
    'CabinKnown'  : 1,
    'Title_enc'   : 2        # Miss
}])

prediction  = rf.predict(new_passenger)[0]
probability = rf.predict_proba(new_passenger)[0]
print(f"Passenger 1 : 25-year-old female, 1st class, fare=72")
print(f"Prediction  : {'SURVIVED ✓' if prediction == 1 else 'DID NOT SURVIVE ✗'}")
print(f"Probability : Survived={probability[1]:.1%}  |  Died={probability[0]:.1%}")

# Example 2: 40-year-old male, 3rd class, travelling alone, fare=8
new_passenger2 = pd.DataFrame([{
    'Pclass'      : 3,       # 3rd class
    'Sex_enc'     : 1,       # male
    'Age'         : 40,
    'SibSp'       : 0,
    'Parch'       : 0,
    'Fare'        : 8.0,
    'Embarked_enc': 2,       # port S
    'FamilySize'  : 1,
    'IsAlone'     : 1,
    'CabinKnown'  : 0,
    'Title_enc'   : 1        # Mr
}])

prediction2  = rf.predict(new_passenger2)[0]
probability2 = rf.predict_proba(new_passenger2)[0]
print(f"\nPassenger 2 : 40-year-old male, 3rd class, fare=8")
print(f"Prediction  : {'SURVIVED ✓' if prediction2 == 1 else 'DID NOT SURVIVE ✗'}")
print(f"Probability : Survived={probability2[1]:.1%}  |  Died={probability2[0]:.1%}")


# =============================================================================
# STEP 11 — VISUALIZATIONS (saves as titanic_dashboard.png)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 11: GENERATING VISUALIZATION DASHBOARD")
print("=" * 60)

DARK   = '#0f172a'
CARD   = '#1e293b'
ACCENT = '#38bdf8'
GREEN  = '#4ade80'
RED    = '#f87171'
TEXT   = '#e2e8f0'
MUTED  = '#94a3b8'

fig = plt.figure(figsize=(18, 13), facecolor=DARK)
fig.suptitle('Titanic Survival Prediction — ML Dashboard',
             fontsize=22, fontweight='bold', color=TEXT, y=0.98)

gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35,
                      left=0.06, right=0.97, top=0.92, bottom=0.06)

def styled_ax(ax, title=''):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_color('#334155')
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=8)

# Panel A — Survival distribution
ax0 = fig.add_subplot(gs[0, 0])
styled_ax(ax0, 'Survival Distribution')
counts = df['Survived'].value_counts()
bars = ax0.bar(['Did Not\nSurvive', 'Survived'], counts.values,
               color=[RED, GREEN], edgecolor='none', width=0.5)
for b, v in zip(bars, counts.values):
    ax0.text(b.get_x() + b.get_width()/2, b.get_height() + 5,
             f'{v}\n({v/len(df)*100:.1f}%)',
             ha='center', va='bottom', color=TEXT, fontsize=9, fontweight='bold')
ax0.set_ylim(0, 650)
ax0.set_ylabel('Count', color=MUTED)

# Panel B — Survival by Sex
ax1 = fig.add_subplot(gs[0, 1])
styled_ax(ax1, 'Survival by Sex')
sex_surv = df.groupby(['Sex', 'Survived']).size().unstack()
x = np.arange(2); w = 0.35
ax1.bar(x - w/2, sex_surv[0].values, w, color=RED,   label='Did Not Survive', edgecolor='none')
ax1.bar(x + w/2, sex_surv[1].values, w, color=GREEN, label='Survived',         edgecolor='none')
ax1.set_xticks(x)
ax1.set_xticklabels(['Female', 'Male'], color=MUTED)
ax1.set_ylabel('Count', color=MUTED)
ax1.legend(fontsize=8, labelcolor=MUTED, facecolor=DARK, edgecolor='#334155')

# Panel C — Survival rate by class
ax2 = fig.add_subplot(gs[0, 2])
styled_ax(ax2, 'Survival Rate by Class')
class_rate = df.groupby('Pclass')['Survived'].mean() * 100
ax2.bar(['1st Class', '2nd Class', '3rd Class'], class_rate.values,
        color=[ACCENT, '#818cf8', '#fb923c'], edgecolor='none', width=0.5)
for i, v in enumerate(class_rate.values):
    ax2.text(i, v + 1, f'{v:.1f}%', ha='center', color=TEXT,
             fontsize=9, fontweight='bold')
ax2.set_ylabel('Survival Rate (%)', color=MUTED)
ax2.set_ylim(0, 80)

# Panel D — Age distribution
ax3 = fig.add_subplot(gs[1, 0])
styled_ax(ax3, 'Age Distribution by Survival')
ax3.hist(df[df['Survived'] == 0]['Age'], bins=25, alpha=0.7,
         color=RED,   label='Did Not Survive', edgecolor='none')
ax3.hist(df[df['Survived'] == 1]['Age'], bins=25, alpha=0.7,
         color=GREEN, label='Survived',         edgecolor='none')
ax3.set_xlabel('Age', color=MUTED)
ax3.set_ylabel('Count', color=MUTED)
ax3.legend(fontsize=8, labelcolor=MUTED, facecolor=DARK, edgecolor='#334155')

# Panel E — Feature importances
ax4 = fig.add_subplot(gs[1, 1])
styled_ax(ax4, 'Feature Importances (Random Forest)')
fi_sorted = fi.sort_values()
colors = [ACCENT if v >= fi.median() else '#475569' for v in fi_sorted.values]
ax4.barh(fi_sorted.index, fi_sorted.values, color=colors, edgecolor='none')
ax4.set_xlabel('Importance', color=MUTED)

# Panel F — Confusion matrix
ax5 = fig.add_subplot(gs[1, 2])
styled_ax(ax5, 'Confusion Matrix (Random Forest)')
ax5.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax5.text(j, i, f'{cm[i,j]}', ha='center', va='center',
                 color=TEXT, fontsize=14, fontweight='bold')
ax5.set_xticks([0, 1])
ax5.set_yticks([0, 1])
ax5.set_xticklabels(['Pred: Died', 'Pred: Survived'], color=MUTED)
ax5.set_yticklabels(['True: Died', 'True: Survived'], color=MUTED)

# Panel G — ROC curves
ax6 = fig.add_subplot(gs[2, 0])
styled_ax(ax6, 'ROC Curves')
for model, name, col in [(rf, 'Random Forest', ACCENT), (lr, 'Logistic Reg.', GREEN)]:
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    ax6.plot(fpr, tpr, color=col, lw=2,
             label=f'{name} (AUC={auc(fpr,tpr):.3f})')
ax6.plot([0, 1], [0, 1], '--', color=MUTED, lw=1)
ax6.set_xlabel('False Positive Rate', color=MUTED)
ax6.set_ylabel('True Positive Rate', color=MUTED)
ax6.legend(fontsize=8, labelcolor=MUTED, facecolor=DARK, edgecolor='#334155')

# Panel H — Survival rate by family size
ax7 = fig.add_subplot(gs[2, 1])
styled_ax(ax7, 'Survival Rate by Family Size')
fs_rate = df.groupby('FamilySize')['Survived'].mean() * 100
ax7.plot(fs_rate.index, fs_rate.values, color=ACCENT, marker='o',
         linewidth=2, markersize=7, markerfacecolor=GREEN, markeredgecolor=DARK)
ax7.set_xlabel('Family Size', color=MUTED)
ax7.set_ylabel('Survival Rate (%)', color=MUTED)
ax7.set_xticks(fs_rate.index)

# Panel I — Model accuracy comparison
ax8 = fig.add_subplot(gs[2, 2])
styled_ax(ax8, 'Model Accuracy Comparison')
model_names = ['Logistic\nRegression', 'Random\nForest', 'RF CV\n(5-fold)']
accs        = [lr_acc * 100, rf_acc * 100, rf_cv.mean() * 100]
bar_colors  = [GREEN, ACCENT, '#fb923c']
b = ax8.bar(model_names, accs, color=bar_colors, edgecolor='none', width=0.45)
for bar, v in zip(b, accs):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{v:.1f}%', ha='center', color=TEXT, fontsize=10, fontweight='bold')
ax8.set_ylim(70, 92)
ax8.set_ylabel('Accuracy (%)', color=MUTED)

plt.savefig('titanic_dashboard.png', dpi=150, bbox_inches='tight', facecolor=DARK)
print("Dashboard saved as 'titanic_dashboard.png'")
plt.close()


# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"Dataset size          : {len(df)} passengers")
print(f"Features used         : {len(features)}")
print(f"Training samples      : {X_train.shape[0]}")
print(f"Test samples          : {X_test.shape[0]}")
print(f"Logistic Regression   : {lr_acc*100:.1f}% accuracy")
print(f"Random Forest         : {rf_acc*100:.1f}% accuracy")
print(f"Random Forest (CV)    : {rf_cv.mean()*100:.1f}% accuracy")
print(f"Best model            : Random Forest")
print(f"Top 3 features        : {list(fi.head(3).index)}")
print("=" * 60)
print("DONE! Check titanic_dashboard.png for visualizations.")
print("=" * 60)
