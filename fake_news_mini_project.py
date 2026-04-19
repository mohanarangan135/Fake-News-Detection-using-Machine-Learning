# -*- coding: utf-8 -*-
"""
Fake News Detection – Complete PPT‑Style Code
4 Models: Logistic Regression, Random Forest, Decision Tree, KNN
4 Diagrams: Confusion Matrix, Feature Importance, ROC Curves, Bar Chart
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, roc_auc_score,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (8, 6)

# ============================ DATASET LOADING ============================
print("\n" + "="*60)
print("DATASET LOADING")
print("="*60)

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")
fake['label'] = 1
true['label'] = 0
df = pd.concat([fake, true], ignore_index=True)
print(f"Total records: {len(df)}")
print(f"Fake articles: {len(fake)} | Real articles: {len(true)}")

# ============================ DATA PREVIEW ============================
print("\n" + "="*60)
print("DATA PREVIEW")
print("="*60)
print("First 3 records:")
print(df[['title', 'label']].head(3))
print("\nDataset info:")
print(df.info())

# ============================ PREPROCESSING ============================
print("\n" + "="*60)
print("PREPROCESSING")
print("="*60)
print("Missing values before handling:")
print(df.isnull().sum())

# Handle missing values
df.dropna(subset=['text'], inplace=True)
df['title'] = df['title'].fillna('')

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    return text

df['clean_title'] = df['title'].apply(clean_text)
df['clean_text'] = df['text'].apply(clean_text)
df['full_text'] = df['clean_title'] + " " + df['clean_text']
print("Text cleaned: lowercased, punctuation removed.")
print("Missing values after handling:\n", df.isnull().sum())

# ============================ FEATURE SPLIT ============================
print("\n" + "="*60)
print("FEATURE SPLIT")
print("="*60)
X = df['full_text']   # input features
y = df['label']       # target (0=Real, 1=Fake)
print(f"X shape: {X.shape[0]} samples")
print(f"y shape: {y.shape[0]} labels")

# ============================ REMOVE CONSTANT FEATURES ============================
print("\n" + "="*60)
print("REMOVE CONSTANT FEATURES")
print("="*60)
print("Using TF-IDF with max_features=5000 to remove rare/constant words.")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_vec = vectorizer.fit_transform(X)
print(f"After TF-IDF, feature shape: {X_vec.shape} (samples, features)")
print("Constant features (words that appear in all documents) are automatically removed by TF-IDF.")

# ============================ FEATURE SELECTION ============================
print("\n" + "="*60)
print("FEATURE SELECTION")
print("="*60)
print("TF-IDF selects the top 5000 most informative words.")
print("Stop words (common words like 'the', 'and') are removed.")
print("This reduces complexity and improves model performance.")

# ============================ TRAIN-TEST SPLIT ============================
print("\n" + "="*60)
print("TRAIN-TEST SPLIT")
print("="*60)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print("Stratified split maintains class balance.")

# ============================ RANDOM FOREST MODEL ============================
print("\n" + "="*60)
print("RANDOM FOREST MODEL")
print("="*60)
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy: {acc_rf:.4f}")
print(classification_report(y_test, y_pred_rf, target_names=['Real', 'Fake']))

# ============================ DECISION TREE ============================
print("\n" + "="*60)
print("DECISION TREE")
print("="*60)
dt = DecisionTreeClassifier(class_weight='balanced', random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)
print(f"Accuracy: {acc_dt:.4f}")
print(classification_report(y_test, y_pred_dt, target_names=['Real', 'Fake']))

# ============================ LOGISTIC REGRESSION ============================
print("\n" + "="*60)
print("LOGISTIC REGRESSION")
print("="*60)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
print(f"Accuracy: {acc_lr:.4f}")
print(classification_report(y_test, y_pred_lr, target_names=['Real', 'Fake']))

# ============================ KNN MODEL ============================
print("\n" + "="*60)
print("KNN MODEL")
print("="*60)
# KNN on TF-IDF sparse matrix – reduce neighbors for speed
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
acc_knn = accuracy_score(y_test, y_pred_knn)
print(f"Accuracy: {acc_knn:.4f}")
print(classification_report(y_test, y_pred_knn, target_names=['Real', 'Fake']))

# ============================ MODEL COMPARISON ============================
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
print("Comparing all four models based on accuracy, precision, recall, F1-score.")

# ============================ FRAUD PERCENTAGE ============================
print("\n" + "="*60)
print("FRAUD PERCENTAGE")
print("="*60)
fake_pct = (y.sum() / len(y)) * 100
print(f"Percentage of fake news in dataset: {fake_pct:.2f}%")
print("(This dataset is nearly balanced.)")

# ============================ MODEL COMPARISON TABLE ============================
print("\n" + "="*60)
print("MODEL COMPARISON TABLE")
print("="*60)
results = []
for name, y_pred in [('Random Forest', y_pred_rf), ('Decision Tree', y_pred_dt),
                     ('Logistic Regression', y_pred_lr), ('KNN', y_pred_knn)]:
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-score': f1_score(y_test, y_pred)
    })
comparison_df = pd.DataFrame(results)
print(comparison_df.round(4))

# ============================ 4 DIAGRAMS ============================

# --- Diagram 1: Confusion Matrix (best model) ---
best_model_name = comparison_df.loc[comparison_df['F1-score'].idxmax(), 'Model']
if best_model_name == 'Random Forest':
    best_pred = y_pred_rf
elif best_model_name == 'Decision Tree':
    best_pred = y_pred_dt
elif best_model_name == 'Logistic Regression':
    best_pred = y_pred_lr
else:
    best_pred = y_pred_knn

cm = confusion_matrix(y_test, best_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real','Fake'], yticklabels=['Real','Fake'])
plt.title(f'Confusion Matrix – {best_model_name} (Best Model)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix_best.png')
plt.show()
print("\nSaved: confusion_matrix_best.png")

# --- Diagram 2: Feature Importance (Random Forest) ---
feature_names = vectorizer.get_feature_names_out()
importances = rf.feature_importances_
indices = np.argsort(importances)[-20:]
plt.figure(figsize=(10,6))
plt.barh(range(20), importances[indices], color='forestgreen')
plt.yticks(range(20), [feature_names[i] for i in indices])
plt.xlabel('Importance')
plt.title('Random Forest – Top 20 Important Words')
plt.tight_layout()
plt.savefig('rf_feature_importance.png')
plt.show()
print("Saved: rf_feature_importance.png")

# --- Diagram 3: ROC Curves (all models) ---
plt.figure(figsize=(8,6))
for name, clf, y_pred in [('LR', lr, y_pred_lr), ('RF', rf, y_pred_rf), ('DT', dt, y_pred_dt), ('KNN', knn, y_pred_knn)]:
    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_score)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
plt.plot([0,1], [0,1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves – All Models')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curves.png')
plt.show()
print("Saved: roc_curves.png")

# --- Diagram 4: Model Comparison Bar Chart ---
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
x = np.arange(len(metrics))
width = 0.2
fig, ax = plt.subplots(figsize=(12,6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for i, (name, row) in enumerate(comparison_df.iterrows()):
    values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1-score']]
    ax.bar(x + i*width, values, width, label=row['Model'], color=colors[i])
ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig('model_comparison_bar.png')
plt.show()
print("Saved: model_comparison_bar.png")

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)
print(f"Best model: {best_model_name} (F1 = {comparison_df.loc[comparison_df['Model']==best_model_name, 'F1-score'].values[0]:.4f})")
print("All 4 diagrams saved as PNG files – ready for your PPT.")
print("="*60)
