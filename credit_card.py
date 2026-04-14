# =============================================================
#  Credit Card Fraud Detection System
#  Register No: 814724243019 to 814724243023
#  Mini Project | Machine Learning
# =============================================================

# ── Imports ──────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
)
from imblearn.over_sampling import SMOTE

# -- 1. Load Dataset -------------------------------------------
# Download from: https://www.kaggle.com/mlg-ulb/creditcardfraud
# Place creditcard.csv in the same folder as this script.

print("=" * 55)
print("  Credit Card Fraud Detection System")
print("  Register No: 814724243019 - 814724243023")
print("=" * 55)

df = pd.read_csv("creditcard.csv")

print(f"\n[1] Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"    Fraud cases  : {df['Class'].sum()} ({df['Class'].mean()*100:.4f}%)")
print(f"    Legit cases  : {(df['Class'] == 0).sum()}")

# -- 2. Preprocessing ------------------------------------------
print("\n[2] Preprocessing...")

# Scale Amount and Time (V1-V28 are already PCA-transformed)
scaler = StandardScaler()
df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
df["scaled_time"]   = scaler.fit_transform(df[["Time"]])
df.drop(["Time", "Amount"], axis=1, inplace=True)

X = df.drop("Class", axis=1)
y = df["Class"]

print("    Amount & Time scaled. Features shape:", X.shape)

# -- 3. Train-Test Split ---------------------------------------
print("\n[3] Splitting data (80/20 stratified)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# -- 4. Handle Class Imbalance with SMOTE ----------------------
print("\n[4] Applying SMOTE to balance training data...")

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

print(f"    Before SMOTE: {dict(y_train.value_counts())}")
print(f"    After  SMOTE: {dict(pd.Series(y_res).value_counts())}")

# -- 5. Train Models -------------------------------------------
print("\n[5] Training models...")

# --- Logistic Regression ---
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_res, y_res)
lr_pred  = lr_model.predict(X_test)
lr_prob  = lr_model.predict_proba(X_test)[:, 1]
print("    Logistic Regression trained.")

# --- Random Forest ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_res, y_res)
rf_pred  = rf_model.predict(X_test)
rf_prob  = rf_model.predict_proba(X_test)[:, 1]
print("    Random Forest trained.")

# -- 6. Evaluate Models ----------------------------------------
print("\n" + "=" * 55)
print("  EVALUATION RESULTS")
print("=" * 55)

def evaluate(name, y_true, y_pred, y_prob):
    print(f"\n-- {name} --")
    print(classification_report(y_true, y_pred, target_names=["Legit", "Fraud"]))
    auc = roc_auc_score(y_true, y_prob)
    print(f"   ROC-AUC Score: {auc:.4f}")
    return auc

lr_auc = evaluate("Logistic Regression", y_test, lr_pred, lr_prob)
rf_auc = evaluate("Random Forest",       y_test, rf_pred, rf_prob)

# -- 7. Plots --------------------------------------------------
print("\n[7] Generating plots...")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle(
    "Credit Card Fraud Detection — Mini Project\n"
    "Register No: 814724243019 - 814724243023",
    fontsize=13, fontweight="bold", y=1.01
)

# Plot 1 – Class Distribution
ax = axes[0, 0]
counts = df["Class"].value_counts()
bars = ax.bar(["Legit", "Fraud"], counts.values,
              color=["#5DCAA5", "#F0997B"], width=0.5, edgecolor="none")
ax.set_title("Class Distribution", fontweight="bold")
ax.set_ylabel("Count")
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
            f"{val:,}", ha="center", fontsize=10)
ax.set_yscale("log")
ax.tick_params(bottom=False)

# Plot 2 – Confusion Matrix (LR)
ax = axes[0, 1]
cm_lr = confusion_matrix(y_test, lr_pred)
disp = ConfusionMatrixDisplay(cm_lr, display_labels=["Legit", "Fraud"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix — Logistic Regression", fontweight="bold")

# Plot 3 – Confusion Matrix (RF)
ax = axes[0, 2]
cm_rf = confusion_matrix(y_test, rf_pred)
disp2 = ConfusionMatrixDisplay(cm_rf, display_labels=["Legit", "Fraud"])
disp2.plot(ax=ax, colorbar=False, cmap="Greens")
ax.set_title("Confusion Matrix — Random Forest", fontweight="bold")

# Plot 4 – ROC Curve Comparison
ax = axes[1, 0]
for name, prob, auc, color in [
    ("Logistic Regression", lr_prob, lr_auc, "#7F77DD"),
    ("Random Forest",       rf_prob, rf_auc, "#1D9E75"),
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontweight="bold")
ax.legend(fontsize=9)

# Plot 5 – Feature Importance (RF top 10)
ax = axes[1, 1]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top10 = importances.nlargest(10).sort_values()
top10.plot(kind="barh", ax=ax, color="#85B7EB", edgecolor="none")
ax.set_title("Top 10 Features — Random Forest", fontweight="bold")
ax.set_xlabel("Importance")

# Plot 6 – Model Metric Comparison
ax = axes[1, 2]
metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
lr_vals = [
    precision_score(y_test, lr_pred),
    recall_score(y_test, lr_pred),
    f1_score(y_test, lr_pred),
    lr_auc,
]
rf_vals = [
    precision_score(y_test, rf_pred),
    recall_score(y_test, rf_pred),
    f1_score(y_test, rf_pred),
    rf_auc,
]
x = np.arange(len(metrics))
width = 0.35
ax.bar(x - width/2, lr_vals, width, label="Logistic Reg", color="#AFA9EC", edgecolor="none")
ax.bar(x + width/2, rf_vals, width, label="Random Forest", color="#5DCAA5", edgecolor="none")
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0.85, 1.02)
ax.set_title("Model Performance Comparison", fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylabel("Score")

plt.tight_layout()
plt.savefig("fraud_detection_results.png", dpi=150, bbox_inches="tight")
print("    Saved: fraud_detection_results.png")

# -- 8. Summary ------------------------------------------------
print("\n" + "=" * 55)
print("  SUMMARY")
print("=" * 55)
print(f"  Best model    : Random Forest")
print(f"  ROC-AUC       : {rf_auc:.4f}")
print(f"  Precision (F) : {precision_score(y_test, rf_pred):.4f}")
print(f"  Recall    (F) : {recall_score(y_test, rf_pred):.4f}")
print(f"  F1-Score  (F) : {f1_score(y_test, rf_pred):.4f}")
print("=" * 55)
print("  Done! All plots saved to fraud_detection_results.png")
print("=" * 55)

plt.show()