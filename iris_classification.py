# =============================================================
#05/13/2026
# IRIS FLOWER CLASSIFICATION — CodeAlpha Data Science Internship
#  Meron Ashenafi | ID: CA/DF1/59837
# =============================================================

# ── 1. IMPORTS ───────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

import os
os.makedirs("outputs", exist_ok=True)


# ── 2. LOAD DATASET ──────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 55)
print("         IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 55)
print(f"\n Dataset Shape     : {df.shape}")
print(f" Classes           : {list(iris.target_names)}")
print(f" Features          : {list(iris.feature_names)}")
print(f"Missing Values    : {df.isnull().sum().sum()}")
print("\n First 5 Rows:")
print(df.head())
print("\nStatistical Summary:")
print(df.describe())
print("\nClass Distribution:")
print(df['species'].value_counts())


# ── 3. EXPLORATORY DATA ANALYSIS (EDA) ───────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Iris Dataset — Exploratory Data Analysis", fontsize=16, fontweight='bold')

features = iris.feature_names
colors   = ['#e74c3c', '#2ecc71', '#3498db']

# Histograms per feature
for i, feature in enumerate(features[:3]):
    ax = axes[0, i]
    for j, species in enumerate(iris.target_names):
        subset = df[df['species'] == species][feature]
        ax.hist(subset, alpha=0.7, label=species, color=colors[j], bins=15)
    ax.set_title(feature.replace(' (cm)', ''), fontsize=11)
    ax.set_xlabel("cm")
    ax.legend(fontsize=8)

# Pairplot-style scatter: Petal Length vs Petal Width
ax = axes[1, 0]
for j, species in enumerate(iris.target_names):
    subset = df[df['species'] == species]
    ax.scatter(subset['petal length (cm)'], subset['petal width (cm)'],
               label=species, color=colors[j], alpha=0.7, edgecolors='k', s=50)
ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")
ax.set_title("Petal Length vs Width")
ax.legend(fontsize=8)

# Sepal scatter
ax = axes[1, 1]
for j, species in enumerate(iris.target_names):
    subset = df[df['species'] == species]
    ax.scatter(subset['sepal length (cm)'], subset['sepal width (cm)'],
               label=species, color=colors[j], alpha=0.7, edgecolors='k', s=50)
ax.set_xlabel("Sepal Length (cm)")
ax.set_ylabel("Sepal Width (cm)")
ax.set_title("Sepal Length vs Width")
ax.legend(fontsize=8)

# Correlation heatmap
ax = axes[1, 2]
corr = df.drop('species', axis=1).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
            square=True, linewidths=0.5)
ax.set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/eda_plots.png", dpi=150)
plt.show()
print("\n EDA plots saved to outputs/eda_plots.png")


# ── 4. PREPROCESSING ─────────────────────────────────────────
X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"\n Train size : {X_train.shape[0]} samples")
print(f" Test size  : {X_test.shape[0]} samples")


# ── 5. TRAIN & COMPARE MODELS ────────────────────────────────
models = {
    "Logistic Regression" : LogisticRegression(max_iter=200),
    "Decision Tree"       : DecisionTreeClassifier(random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM"                 : SVC(kernel='rbf', random_state=42),
    "KNN"                 : KNeighborsClassifier(n_neighbors=5)
}

results = {}
print("\n" + "=" * 55)
print("         MODEL COMPARISON (5-Fold Cross Validation)")
print("=" * 55)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    model.fit(X_train, y_train)
    test_acc  = accuracy_score(y_test, model.predict(X_test))
    results[name] = {
        "CV Mean"  : cv_scores.mean(),
        "CV Std"   : cv_scores.std(),
        "Test Acc" : test_acc
    }
    print(f"\n {name}")
    print(f"   CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"   Test Accuracy: {test_acc:.4f}")


# ── 6. MODEL COMPARISON CHART ────────────────────────────────
results_df = pd.DataFrame(results).T.sort_values("Test Acc", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(results_df.index, results_df["Test Acc"],
               color=['#2ecc71' if i == 0 else '#3498db'
                      for i in range(len(results_df))],
               edgecolor='black', height=0.5)
ax.set_xlim(0.85, 1.02)
ax.set_xlabel("Test Accuracy", fontsize=12)
ax.set_title("Model Comparison — Test Accuracy", fontsize=14, fontweight='bold')
for bar, val in zip(bars, results_df["Test Acc"]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va='center', fontsize=10)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.show()
print("\n Model comparison chart saved to outputs/model_comparison.png")


# ── 7. BEST MODEL — DETAILED EVALUATION ──────────────────────
best_name  = results_df.index[0]
best_model = models[best_name]
y_pred     = best_model.predict(X_test)

print("\n" + "=" * 55)
print(f"  BEST MODEL: {best_name}")
print("=" * 55)
print(f"\n Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion Matrix
cm   = confusion_matrix(y_test, y_pred, labels=iris.target_names)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=iris.target_names)
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.show()
print("\n Confusion matrix saved to outputs/confusion_matrix.png")


# ── 8. FEATURE IMPORTANCE (Random Forest) ────────────────────
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=iris.feature_names)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
importances.plot(kind='barh', ax=ax, color='#9b59b6', edgecolor='black')
ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.show()
print("\nFeature importance chart saved to outputs/feature_importance.png")

print("\n" + "=" * 55)
print("  PROJECT COMPLETE — CodeAlpha Internship Task 1")
print("=" * 55)
#python iris_classification.py
# =============================================================
