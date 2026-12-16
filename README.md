# Breast Cancer Classification Using Logistic Regression

**Elevate Labs — AI & ML Internship | Task 4**

## Objective

Implement a binary classification model using logistic regression to distinguish between benign and malignant breast tumors, evaluate classification performance and understand threshold optimization and the sigmoid function.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Dataset

The project uses the Breast Cancer Wisconsin Diagnostic dataset available through Scikit-learn.

Dataset reference: [Breast Cancer Wisconsin Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

| Parameter | Value |
|---|---:|
| Total samples | 569 |
| Input features | 30 |
| Benign samples | 357 |
| Malignant samples | 212 |
| Missing values | 0 |
| Duplicate records | 0 |
| Training samples | 455 |
| Testing samples | 114 |

### Target Encoding

The original dataset labels were remapped for model training:

- 0 — Benign
- 1 — Malignant (positive class)

## Methodology

1. Imported and explored the dataset.
2. Checked missing values, duplicate records and class distribution.
3. Applied a stratified 80:20 train-test split with random state 42.
4. Implemented a majority-class baseline classifier.
5. Created a machine learning pipeline using StandardScaler and LogisticRegression.
6. Performed five-fold stratified cross-validation.
7. Generated out-of-fold probabilities using training data.
8. Optimized the classification threshold by maximizing F1-score.
9. Trained the final model on the complete training set.
10. Evaluated default and tuned thresholds on held-out test data.
11. Interpreted model coefficients and generated visualizations.

Preprocessing and threshold selection were performed exclusively using training data to prevent test-set leakage.

## Model Performance

| Metric | Baseline | Default Threshold | Tuned Threshold |
|---|---:|---:|---:|
| Threshold | — | 0.50 | 0.63 |
| Accuracy | 0.6316 | 0.9649 | 0.9649 |
| Precision | 0.0000 | 0.9750 | 1.0000 |
| Recall | 0.0000 | 0.9286 | 0.9048 |
| F1-score | 0.0000 | 0.9512 | 0.9500 |
| Specificity | 1.0000 | 0.9861 | 1.0000 |
| ROC-AUC | 0.5000 | 0.9960 | 0.9960 |

## Cross-Validation Results

| Metric | Result |
|---|---:|
| Mean accuracy | 97.36% |
| Accuracy standard deviation | 1.49 percentage points |
| Mean ROC-AUC | 0.9958 |
| Training accuracy | 98.68% |
| Test accuracy | 96.49% |
| Test average precision | 0.9943 |

## Confusion Matrix

| Classification Outcome | Default Threshold | Tuned Threshold |
|---|---:|---:|
| True negatives | 71 | 72 |
| False positives | 1 | 0 |
| False negatives | 3 | 4 |
| True positives | 39 | 38 |

## Threshold Optimization

The default classification threshold of 0.50 was compared with a threshold selected using five-fold out-of-fold training predictions.

The selected threshold was 0.63, with a training out-of-fold F1-score of 0.9666.

On the test set, the tuned threshold eliminated false positives but increased false negatives. Both thresholds achieved the same accuracy, while the default threshold achieved slightly higher recall and F1-score.

This demonstrates the trade-off between precision and recall and shows that threshold optimization does not guarantee improved test performance.

## Sigmoid Function

Logistic regression converts a linear combination of input features into a probability using the sigmoid function.

```text
z = intercept + weighted sum of features

P(y = 1 | x) = 1 / (1 + exp(-z))
```

The sigmoid function maps any real-valued input to a probability between zero and one. A classification threshold converts this probability into a binary prediction.

## Coefficient Interpretation

| Feature | Coefficient | Odds Ratio |
|---|---:|---:|
| Worst texture | 1.4341 | 4.1958 |
| Radius error | 1.2333 | 3.4326 |
| Worst symmetry | 1.0613 | 2.8900 |
| Mean concave points | 0.9528 | 2.5930 |
| Worst concavity | 0.9114 | 2.4878 |
| Compactness error | -0.9069 | 0.4038 |

Positive coefficients increase the estimated log-odds of malignancy, while negative coefficients decrease them, holding other features constant.

Because the features are standardized, coefficients represent changes associated with a one-standard-deviation increase in a feature.

These associations do not establish causality.

## Visualizations

### Class Distribution

![Class Distribution](outputs/01_class_distribution.png)

### Feature Correlation Matrix

![Correlation Matrix](outputs/02_correlation_matrix.png)

### Feature Standardization

![Standardization](outputs/03_feature_standardization.png)

### Confusion Matrices

![Confusion Matrices](outputs/04_confusion_matrices.png)

### ROC Curve

![ROC Curve](outputs/05_roc_curve.png)

### Precision-Recall Curve

![Precision Recall Curve](outputs/06_precision_recall_curve.png)

### Threshold Optimization

![Threshold Tuning](outputs/07_threshold_tuning.png)

### Sigmoid Function

![Sigmoid Function](outputs/08_sigmoid_function.png)

### Predicted Probability Distribution

![Probability Distribution](outputs/09_probability_distribution.png)

### Model Comparison

![Model Comparison](outputs/10_model_comparison.png)

### Logistic Regression Coefficients

![Model Coefficients](outputs/11_model_coefficients.png)

### Cross-Validation Performance

![Cross Validation](outputs/12_cross_validation.png)

## Generated Reports

- `classification_report.txt`
- `cross_validation_results.csv`
- `descriptive_statistics.csv`
- `feature_correlation_matrix.csv`
- `key_findings.txt`
- `model_coefficients.csv`
- `model_evaluation.csv`
- `test_predictions.csv`
- `threshold_tuning_results.csv`

## Project Structure

```text
Breast-Cancer-Classification-Logistic-Regression/
├── data/
│   └── breast_cancer.csv
├── outputs/
│   ├── 12 visualization files
│   └── 9 analytical reports
├── classification.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

```bash
pip install -r requirements.txt
python classification.py
```

All visualizations and analytical reports are automatically generated inside the outputs directory.

## Limitations

- Results are based on a single dataset and held-out test split.
- Correlated features may affect coefficient stability.
- Logistic regression assumes a linear relationship between input features and the log-odds of the target.
- Predicted probabilities have not been independently validated for calibration.
- F1-based threshold optimization is an educational choice rather than a clinically validated decision rule.
- This project is intended for educational purposes and must not be used for clinical diagnosis.

## Conclusion

Logistic regression achieved 96.49% test accuracy and a ROC-AUC score of 0.9960, substantially outperforming the majority-class baseline.

The project demonstrates binary classification, feature standardization, cross-validation, classification metrics, threshold optimization, sigmoid functions and model interpretation.

## Author

Nivedith S

AI & ML Internship — Elevate Labs