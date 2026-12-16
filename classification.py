
# ==================================================
# Elevate Labs - AI & ML Internship
# Task 4: Classification with Logistic Regression
# Author: Nivedith S
# Project: Breast Cancer Classification
# ==================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", palette="deep")

# ==================================================
# 2. LOAD AND EXPLORE DATASET
# ==================================================

df = pd.read_csv(DATA_DIR / "breast_cancer.csv")

print("=" * 65)
print("BREAST CANCER CLASSIFICATION - LOGISTIC REGRESSION")
print("=" * 65)

print("\nDataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())

print("\nDescriptive statistics:")
print(df.describe().round(3))

df.describe().T.to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv"
)

# ==================================================
# 3. DATA PREPROCESSING
# ==================================================

df = df.drop_duplicates().copy()

assert df.isnull().sum().sum() == 0
assert set(df["target"].unique()) == {0, 1}

X = df.drop(columns=["target"])

# Original sklearn labels:
# 0 = malignant
# 1 = benign
#
# Remapped labels:
# 0 = benign
# 1 = malignant
#
# Malignant is the positive class.

y = (df["target"] == 0).astype(int)

class_names = ["Benign", "Malignant"]

print("\n--- Class Distribution ---")
print("Benign:", int((y == 0).sum()))
print("Malignant:", int((y == 1).sum()))
print("Input features:", X.shape[1])

# ==================================================
# 4. STRATIFIED TRAIN-TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n--- Train-Test Split ---")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

# ==================================================
# 5. BASELINE CLASSIFIER
# ==================================================

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_probabilities = baseline.predict_proba(
    X_test
)[:, 1]

# ==================================================
# 6. LOGISTIC REGRESSION PIPELINE
# ==================================================

# StandardScaler is fitted only on training data.
# The pipeline prevents preprocessing leakage.

model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "classifier",
        LogisticRegression(
            max_iter=5000,
            random_state=RANDOM_STATE,
            solver="lbfgs"
        )
    )
])

# ==================================================
# 7. CROSS-VALIDATION
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_accuracy = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

cv_roc_auc = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("\n--- Five-Fold Cross-Validation ---")
print("Accuracy scores:", cv_accuracy.round(4))
print("Mean accuracy:", round(cv_accuracy.mean(), 4))
print("Accuracy std:", round(cv_accuracy.std(), 4))
print("ROC-AUC scores:", cv_roc_auc.round(4))
print("Mean ROC-AUC:", round(cv_roc_auc.mean(), 4))

pd.DataFrame({
    "Fold": np.arange(1, 6),
    "Accuracy": cv_accuracy,
    "ROC_AUC": cv_roc_auc
}).to_csv(
    OUTPUT_DIR / "cross_validation_results.csv",
    index=False
)

# ==================================================
# 8. THRESHOLD TUNING
# ==================================================

# Generate out-of-fold probabilities using only
# training data. The test set is not used to
# select the classification threshold.

oof_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:, 1]

thresholds = np.linspace(0.05, 0.95, 91)

threshold_results = []

for threshold in thresholds:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_train, predictions
        ),
        "Precision": precision_score(
            y_train, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_train, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_train, predictions,
            zero_division=0
        )
    })

threshold_results = pd.DataFrame(
    threshold_results
)

# Choose the threshold that maximizes F1-score.
# For ties, prefer the threshold closest to 0.5.

threshold_results["DistanceFromDefault"] = (
    threshold_results["Threshold"] - 0.5
).abs()

best_row = threshold_results.sort_values(
    ["F1", "DistanceFromDefault"],
    ascending=[False, True]
).iloc[0]

best_threshold = float(best_row["Threshold"])

threshold_results.to_csv(
    OUTPUT_DIR / "threshold_tuning_results.csv",
    index=False
)

print("\n--- Threshold Optimization ---")
print("Default threshold: 0.50")
print("Selected threshold:", round(best_threshold, 2))
print("Training OOF F1:", round(best_row["F1"], 4))

# ==================================================
# 9. TRAIN FINAL MODEL
# ==================================================

model.fit(X_train, y_train)

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

tuned_predictions = (
    test_probabilities >= best_threshold
).astype(int)

train_predictions = model.predict(X_train)

print("\nLogistic regression trained successfully.")

print(
    "Training accuracy:",
    round(
        accuracy_score(y_train, train_predictions),
        4
    )
)

# ==================================================
# 10. MODEL EVALUATION
# ==================================================

def evaluate_model(name, actual, predicted, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if tn + fp else 0

    return {
        "Model": name,
        "Accuracy": accuracy_score(
            actual, predicted
        ),
        "Precision": precision_score(
            actual, predicted,
            zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted,
            zero_division=0
        ),
        "F1": f1_score(
            actual, predicted,
            zero_division=0
        ),
        "Specificity": specificity,
        "ROC_AUC": roc_auc_score(
            actual, probabilities
        ),
        "TrueNegative": tn,
        "FalsePositive": fp,
        "FalseNegative": fn,
        "TruePositive": tp
    }


results = pd.DataFrame([
    evaluate_model(
        "Baseline",
        y_test,
        baseline_predictions,
        baseline_probabilities
    ),
    evaluate_model(
        "Logistic Regression - Default",
        y_test,
        default_predictions,
        test_probabilities
    ),
    evaluate_model(
        "Logistic Regression - Tuned",
        y_test,
        tuned_predictions,
        test_probabilities
    )
])

print("\n--- Test Set Model Evaluation ---")
print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "model_evaluation.csv",
    index=False
)

# ==================================================
# 11. CLASSIFICATION REPORTS
# ==================================================

default_report = classification_report(
    y_test,
    default_predictions,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
)

tuned_report = classification_report(
    y_test,
    tuned_predictions,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
)

print("\n--- Default Threshold Report ---")
print(default_report)

print("\n--- Tuned Threshold Report ---")
print(tuned_report)

(OUTPUT_DIR / "classification_report.txt").write_text(
    "DEFAULT THRESHOLD (0.50)\n"
    + default_report
    + f"\nTUNED THRESHOLD ({best_threshold:.2f})\n"
    + tuned_report,
    encoding="utf-8"
)

# ==================================================
# 12. EXPORT MODEL COEFFICIENTS
# ==================================================

classifier = model.named_steps["classifier"]

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": classifier.coef_[0]
})

coefficients["AbsoluteCoefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients["OddsRatio"] = np.exp(
    coefficients["Coefficient"]
)

coefficients = coefficients.sort_values(
    "AbsoluteCoefficient",
    ascending=False
)

print("\n--- Top 10 Absolute Coefficients ---")
print(coefficients.head(10).round(4).to_string(index=False))

coefficients.to_csv(
    OUTPUT_DIR / "model_coefficients.csv",
    index=False
)

# ==================================================
# 13. EXPORT TEST PREDICTIONS
# ==================================================

prediction_report = pd.DataFrame({
    "ActualClass": y_test.to_numpy(),
    "MalignantProbability": test_probabilities,
    "DefaultPrediction": default_predictions,
    "TunedPrediction": tuned_predictions
}, index=y_test.index)

prediction_report["DefaultCorrect"] = (
    prediction_report["ActualClass"]
    == prediction_report["DefaultPrediction"]
)

prediction_report["TunedCorrect"] = (
    prediction_report["ActualClass"]
    == prediction_report["TunedPrediction"]
)

prediction_report.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index_label="OriginalRowIndex"
)

# ==================================================
# 14. CLASS DISTRIBUTION VISUALIZATION
# ==================================================

plt.figure(figsize=(7, 5))

ax = sns.barplot(
    x=class_names,
    y=[
        int((y == 0).sum()),
        int((y == 1).sum())
    ]
)

ax.bar_label(ax.containers[0])

plt.title("Breast Cancer Class Distribution")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_class_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 15. FEATURE CORRELATION MATRIX
# ==================================================

correlation = X.corr()

correlation.to_csv(
    OUTPUT_DIR / "feature_correlation_matrix.csv"
)

plt.figure(figsize=(17, 14))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_correlation_matrix.png",
    dpi=250
)

plt.close()

# ==================================================
# 16. FEATURE STANDARDIZATION
# ==================================================

scaler = model.named_steps["scaler"]

scaled_training = pd.DataFrame(
    scaler.transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

selected_features = [
    "mean radius",
    "mean texture",
    "mean area",
    "mean smoothness"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

sns.boxplot(
    data=X_train[selected_features],
    ax=axes[0]
)

axes[0].set_title("Before Standardization")
axes[0].tick_params(axis="x", rotation=20)

sns.boxplot(
    data=scaled_training[selected_features],
    ax=axes[1]
)

axes[1].set_title("After Standardization")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_feature_standardization.png",
    dpi=300
)

plt.close()

# ==================================================
# 17. CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, predictions, title in [
    (
        axes[0],
        default_predictions,
        "Default Threshold (0.50)"
    ),
    (
        axes[1],
        tuned_predictions,
        f"Tuned Threshold ({best_threshold:.2f})"
    )
]:

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_confusion_matrices.png",
    dpi=300
)

plt.close()

# ==================================================
# 18. ROC CURVE
# ==================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    test_probabilities
)

auc_score = roc_auc_score(
    y_test,
    test_probabilities
)

plt.figure(figsize=(8, 7))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Logistic Regression (AUC = {auc_score:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random classifier"
)

plt.title("Receiver Operating Characteristic Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_roc_curve.png",
    dpi=300
)

plt.close()

# ==================================================
# 19. PRECISION-RECALL CURVE
# ==================================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test,
        test_probabilities
    )
)

ap_score = average_precision_score(
    y_test,
    test_probabilities
)

plt.figure(figsize=(8, 7))

plt.plot(
    recall_values,
    precision_values,
    linewidth=2,
    label=f"Average Precision = {ap_score:.4f}"
)

plt.axhline(
    y=y_test.mean(),
    color="gray",
    linestyle="--",
    label="Positive class prevalence"
)

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_precision_recall_curve.png",
    dpi=300
)

plt.close()

# ==================================================
# 20. THRESHOLD TUNING VISUALIZATION
# ==================================================

plt.figure(figsize=(11, 7))

for metric in ["Precision", "Recall", "F1"]:

    plt.plot(
        threshold_results["Threshold"],
        threshold_results[metric],
        label=metric,
        linewidth=2
    )

plt.axvline(
    0.50,
    color="gray",
    linestyle="--",
    label="Default threshold"
)

plt.axvline(
    best_threshold,
    color="red",
    linestyle=":",
    linewidth=2,
    label=f"Selected threshold ({best_threshold:.2f})"
)

plt.title("Threshold Tuning Using Training OOF Predictions")
plt.xlabel("Classification Threshold")
plt.ylabel("Metric Score")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_threshold_tuning.png",
    dpi=300
)

plt.close()

# ==================================================
# 21. SIGMOID FUNCTION
# ==================================================

z = np.linspace(-10, 10, 500)

sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(10, 6))

plt.plot(
    z,
    sigmoid,
    linewidth=2,
    label="Sigmoid function"
)

plt.axhline(
    0.50,
    color="gray",
    linestyle="--",
    label="Default threshold"
)

plt.axhline(
    best_threshold,
    color="red",
    linestyle=":",
    label=f"Selected threshold ({best_threshold:.2f})"
)

plt.axvline(
    0,
    color="black",
    linestyle="--",
    alpha=0.5
)

plt.title("Logistic Regression Sigmoid Function")
plt.xlabel("Linear Model Output (z)")
plt.ylabel("Predicted Probability")
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "08_sigmoid_function.png",
    dpi=300
)

plt.close()

# ==================================================
# 22. PREDICTED PROBABILITY DISTRIBUTION
# ==================================================

probability_data = pd.DataFrame({
    "Probability": test_probabilities,
    "ActualClass": np.where(
        y_test.to_numpy() == 1,
        "Malignant",
        "Benign"
    )
})

plt.figure(figsize=(10, 6))

sns.histplot(
    data=probability_data,
    x="Probability",
    hue="ActualClass",
    bins=20,
    element="step",
    common_norm=False
)

plt.axvline(
    0.50,
    color="gray",
    linestyle="--"
)

plt.axvline(
    best_threshold,
    color="red",
    linestyle=":"
)

plt.title("Predicted Malignant Probability by Actual Class")
plt.xlabel("Predicted Probability of Malignancy")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "09_probability_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 23. MODEL PERFORMANCE COMPARISON
# ==================================================

comparison = results.melt(
    id_vars="Model",
    value_vars=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(13, 7))

sns.barplot(
    data=comparison,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Classification Model Performance Comparison")
plt.ylim(0, 1.08)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "10_model_comparison.png",
    dpi=300
)

plt.close()

# ==================================================
# 24. COEFFICIENT VISUALIZATION
# ==================================================

top_coefficients = (
    coefficients.head(15)
    .sort_values("Coefficient")
)

plt.figure(figsize=(11, 8))

colors = [
    "steelblue" if value >= 0 else "indianred"
    for value in top_coefficients["Coefficient"]
]

plt.barh(
    top_coefficients["Feature"],
    top_coefficients["Coefficient"],
    color=colors
)

plt.axvline(
    0,
    color="black",
    linewidth=0.8
)

plt.title("Top 15 Logistic Regression Coefficients")
plt.xlabel("Change in Log-Odds per Standardized Feature Unit")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "11_model_coefficients.png",
    dpi=300
)

plt.close()

# ==================================================
# 25. CROSS-VALIDATION VISUALIZATION
# ==================================================

plt.figure(figsize=(9, 6))

folds = np.arange(1, 6)

plt.plot(
    folds,
    cv_accuracy,
    marker="o",
    label="Accuracy"
)

plt.plot(
    folds,
    cv_roc_auc,
    marker="s",
    label="ROC-AUC"
)

plt.title("Five-Fold Cross-Validation Performance")
plt.xlabel("Fold")
plt.ylabel("Score")
plt.xticks(folds)
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "12_cross_validation.png",
    dpi=300
)

plt.close()

# ==================================================
# 26. GENERATE FINDINGS REPORT
# ==================================================

default_result = results.iloc[1]
tuned_result = results.iloc[2]

findings = f"""
BREAST CANCER CLASSIFICATION - KEY FINDINGS
==========================================

Dataset
-------
Total samples: {len(df)}
Input features: {X.shape[1]}
Benign samples: {(y == 0).sum()}
Malignant samples: {(y == 1).sum()}
Training samples: {len(X_train)}
Testing samples: {len(X_test)}

Target Encoding
---------------
0 = Benign
1 = Malignant (positive class)

Preprocessing
-------------
Stratified 80:20 train-test split.
StandardScaler fitted exclusively on training data.
Preprocessing and model combined in a pipeline.

Cross-Validation
----------------
Mean accuracy: {cv_accuracy.mean():.4f}
Accuracy standard deviation: {cv_accuracy.std():.4f}
Mean ROC-AUC: {cv_roc_auc.mean():.4f}

Test Set Model Evaluation
-------------------------
{results.round(4).to_string(index=False)}

Default Threshold
-----------------
Threshold: 0.50
Accuracy: {default_result['Accuracy']:.4f}
Precision: {default_result['Precision']:.4f}
Recall: {default_result['Recall']:.4f}
F1-score: {default_result['F1']:.4f}
False positives: {int(default_result['FalsePositive'])}
False negatives: {int(default_result['FalseNegative'])}

Tuned Threshold
---------------
Threshold: {best_threshold:.2f}
Accuracy: {tuned_result['Accuracy']:.4f}
Precision: {tuned_result['Precision']:.4f}
Recall: {tuned_result['Recall']:.4f}
F1-score: {tuned_result['F1']:.4f}
False positives: {int(tuned_result['FalsePositive'])}
False negatives: {int(tuned_result['FalseNegative'])}

Threshold Selection
-------------------
The threshold was selected by maximizing F1-score
using out-of-fold predictions on training data.

The test set was not used for threshold selection.

Changing the classification threshold affects
precision, recall and confusion matrix results.

Threshold tuning does not change the underlying
predicted probabilities or ROC-AUC score.

It is not guaranteed to improve test performance.

ROC-AUC: {auc_score:.4f}
Average Precision: {ap_score:.4f}

Sigmoid Function
----------------
P(y=1|x) = 1 / (1 + exp(-z))

where z = intercept + weighted sum of features.

The sigmoid function converts the linear model
output into a probability between zero and one.

A threshold converts the probability into a
binary class prediction.

Coefficient Interpretation
--------------------------
Positive coefficients increase the estimated
log-odds of malignancy, holding other features
constant.

Negative coefficients decrease the estimated
log-odds of malignancy.

Because features are standardized, coefficients
represent changes per standard deviation of a
feature.

Coefficients do not establish causal effects.

Top 10 Coefficients
-------------------
{coefficients.head(10).round(4).to_string(index=False)}

Limitations
-----------
1. Results are based on one dataset and test split.
2. Correlated features may affect coefficient stability.
3. Logistic regression assumes a linear relationship
   between features and the log-odds of the target.
4. Predicted probabilities are not independently
   validated for calibration.
5. F1-based threshold selection is an educational
   choice, not a clinically validated decision rule.
6. This model is not suitable for clinical diagnosis
   without extensive independent validation.
"""

print(findings)

(OUTPUT_DIR / "key_findings.txt").write_text(
    findings,
    encoding="utf-8"
)

# ==================================================
# 27. FINAL VALIDATION
# ==================================================

assert df.shape == (569, 31)

assert X.shape[1] == 30

assert len(X_train) + len(X_test) == len(df)

assert set(X_train.index).isdisjoint(X_test.index)

assert len(test_probabilities) == len(y_test)

assert np.isfinite(test_probabilities).all()

assert np.all(
    (test_probabilities >= 0)
    & (test_probabilities <= 1)
)

assert 0 < best_threshold < 1

assert np.allclose(
    scaled_training.mean().to_numpy(),
    0,
    atol=1e-7
)

assert np.allclose(
    scaled_training.std(ddof=0).to_numpy(),
    1,
    atol=1e-7
)

assert len(list(OUTPUT_DIR.glob("*.png"))) >= 12

assert (
    OUTPUT_DIR / "model_evaluation.csv"
).exists()

assert (
    OUTPUT_DIR / "key_findings.txt"
).exists()

print("\n" + "=" * 65)
print("SUCCESS: All classification operations completed.")
print("Visualizations generated:",
      len(list(OUTPUT_DIR.glob("*.png"))))
print("TASK 4 COMPLETED SUCCESSFULLY.")
print("=" * 65)
