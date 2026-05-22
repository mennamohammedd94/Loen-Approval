# 🏦 Loan Approval Prediction System

> Comparing 10 Machine Learning models on real bank data — SMOTE balanced, K-Fold validated

---

## 📊 Dataset Overview

| Metric | Value |
|--------|-------|
| Total Applications | 598 |
| Features | 11 |
| Approval Rate | 68.7% |
| Models Tested | 10 |
| Best Accuracy | 79.58% |

---

## 🏆 Best Model

**Logistic Regression** achieved the highest test accuracy of **79.58%** after SMOTE balancing and 5-fold cross-validation.

> Credit History is the #1 most predictive feature (correlation: 0.54)

---

## 📈 Model Performance Results

| Rank | Model | Test Accuracy | CV 5-Fold | F1 Score | MSE |
|------|-------|--------------|-----------|----------|-----|
| 🥇 1 | Logistic Regression | **79.58%** | 79.10% | 0.7928 | 0.204 |
| 🥈 2 | Naive Bayes (Gaussian) | 78.17% | 77.12% | 0.7758 | 0.218 |
| 🥈 2 | Linear Regression | 78.17% | — | 0.7747 | 0.218 |
| 🥈 2 | Multiple Linear Reg. | 78.17% | — | 0.7747 | 0.218 |
| 5 | Neural Network (MLP) | 76.06% | 53.54% | 0.7601 | 0.239 |
| 6 | Decision Tree | 75.35% | 79.95% | 0.7480 | 0.246 |
| 6 | SVM (RBF Kernel) | 75.35% | 52.13% | 0.7480 | 0.246 |
| 8 | KNN (k=7) | 69.01% | 65.68% | 0.6851 | 0.310 |
| 9 | Multinomial NB | 66.90% | 69.50% | 0.6653 | 0.331 |
| 10 | K-Means Clustering | 54.23% | Unsupervised | — | — |

---

## 📋 Master Classification Report

| Model | Accuracy | Prec (Rej) | Recall (Rej) | F1 (Rej) | Prec (App) | Recall (App) | F1 (App) | Macro F1 | MSE |
|-------|----------|------------|--------------|----------|------------|--------------|----------|----------|-----|
| **Logistic Regression** | **0.7958** | 0.8889 | 0.6761 | 0.7680 | 0.7386 | 0.9155 | 0.8176 | **0.7928** | 0.2042 |
| Naive Bayes (Gaussian) | 0.7817 | 0.9167 | 0.6197 | 0.7395 | 0.7128 | 0.9437 | 0.8121 | 0.7758 | 0.2183 |
| Linear Regression | 0.7817 | 0.9348 | 0.6056 | 0.7350 | 0.7083 | 0.9577 | 0.8144 | 0.7747 | 0.2183 |
| Multiple Linear Reg. | 0.7817 | 0.9348 | 0.6056 | 0.7350 | 0.7083 | 0.9577 | 0.8144 | 0.7747 | 0.2183 |
| Neural Network (MLP) | 0.7606 | 0.7846 | 0.7183 | 0.7500 | 0.7403 | 0.8028 | 0.7703 | 0.7601 | 0.2394 |
| Decision Tree | 0.7535 | 0.8600 | 0.6056 | 0.7107 | 0.6957 | 0.9014 | 0.7853 | 0.7480 | 0.2465 |
| SVM (RBF Kernel) | 0.7535 | 0.8600 | 0.6056 | 0.7107 | 0.6957 | 0.9014 | 0.7853 | 0.7480 | 0.2465 |
| KNN (k=7) | 0.6901 | 0.7547 | 0.5634 | 0.6452 | 0.6517 | 0.8169 | 0.7250 | 0.6851 | 0.3099 |
| Multinomial NB | 0.6690 | 0.7143 | 0.5634 | 0.6299 | 0.6395 | 0.7746 | 0.7006 | 0.6653 | 0.3310 |

---

## 🔧 Methodology

### Data Preprocessing
- **SMOTE (Synthetic Minority Over-sampling Technique)** — applied to handle class imbalance in loan approval outcomes
- **K-Fold Cross-Validation** — 5-fold CV used to evaluate generalization performance

### Models Evaluated
1. Logistic Regression
2. Naive Bayes (Gaussian)
3. Linear Regression
4. Multiple Linear Regression
5. Neural Network (MLP)
6. Decision Tree
7. SVM (RBF Kernel)
8. KNN (k=7)
9. Multinomial Naive Bayes
10. K-Means Clustering (unsupervised baseline)

### Evaluation Metrics
- **Test Accuracy** — primary ranking metric
- **5-Fold Cross-Validation Score** — generalization estimate
- **F1 Score** — harmonic mean of precision and recall (macro-averaged)
- **MSE (Mean Squared Error)** — prediction error magnitude
- **Per-class Precision & Recall** — for both Rejected and Approved classes

---

## 🔑 Key Findings

- **Logistic Regression** is the top performer at **79.58%** test accuracy, balancing precision on rejections (0.89) with recall on approvals (0.92).
- **Credit History** is the strongest single predictor with a correlation of **0.54**.
- **Naive Bayes, Linear Regression, and Multiple Linear Reg.** are near-tied at 78.17%, making them viable alternatives.
- **K-Means Clustering** at 54.23% confirms that unsupervised approaches are unsuitable for this supervised task.
- The Neural Network (MLP) shows a large gap between test accuracy (76.06%) and CV score (53.54%), suggesting overfitting.

---

## 📁 Project Structure

```
loan-approval-prediction/
├── data/
│   └── loan_data.csv          # Raw dataset (598 applications, 11 features)
├── notebooks/
│   └── analysis.ipynb         # Full EDA and model training notebook
├── models/
│   └── best_model.pkl         # Saved Logistic Regression model
├── results/
│   └── classification_report.csv
└── README.md
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install pandas scikit-learn imbalanced-learn numpy matplotlib seaborn

# Run the training pipeline
python train.py

# Predict on new data
python predict.py --input sample_application.json
```

---

## 📌 Requirements

```
pandas
numpy
scikit-learn
imbalanced-learn  # for SMOTE
matplotlib
seaborn
```

---

*ML Project — Loan Approval Prediction | Dataset: 598 applications | Best Model: Logistic Regression (79.58%)*
