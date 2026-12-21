# Experimental Log

## Project Title
Evaluating Traditional Machine Learning Algorithms for Credit Card Fraud Detection under Severe Class Imbalance

## 1. Experimental Objective

The objective of these experiments is to evaluate traditional machine learning algorithms for credit card fraud detection and investigate how different class-imbalance handling techniques affect their performance.

## 2. Dataset Information

**Dataset:** Credit Card Fraud Detection Dataset

**Source:** Kaggle – ULB Machine Learning Group

**Dataset URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

**Expected Characteristics:**
- Total transactions: 284,807
- Fraudulent transactions: 492
- Legitimate transactions: 284,315
- Fraud proportion: Approximately 0.172%

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Programming Language | Python |
| Development Environment | VS Code |
| Libraries | Pandas, NumPy, Scikit-learn, Imbalanced-learn |
| Additional Algorithms | XGBoost, LightGBM, CatBoost |
| Execution Environment | Local computer |

## 4. Algorithms to Be Evaluated

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. XGBoost
6. LightGBM
7. CatBoost

## 5. Experimental Stages

### Experiment 1: Dataset Understanding and Exploratory Data Analysis

- Load and inspect the dataset.
- Examine missing values and duplicate records.
- Analyse the distribution of legitimate and fraudulent transactions.
- Examine feature distributions and correlations.
- Identify class imbalance.

**Status:** Not Started

### Experiment 2: Baseline Model Evaluation

- Prepare training and testing datasets.
- Train the selected machine learning algorithms.
- Evaluate models using the original class distribution.
- Compare their performance using common evaluation metrics.

**Status:** Not Started

### Experiment 3: Class-Imbalance Handling

Evaluate the influence of the following techniques:

- Class Weighting
- Random Undersampling
- Random Oversampling
- SMOTE

Compare the results against the baseline models.

**Status:** Not Started

### Experiment 4: Classification Threshold Analysis

- Examine the effect of different classification thresholds.
- Compare precision and recall at different thresholds.
- Investigate the trade-off between detecting fraud and generating false alerts.

**Status:** Not Started

### Experiment 5: Comparative Performance Analysis

- Compare the performance of all evaluated algorithms.
- Identify the strongest configurations.
- Analyse false positives and false negatives.
- Examine computational training time.
- Identify limitations and potential improvement opportunities.

**Status:** Not Started

## 6. Evaluation Metrics

The following metrics will be used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- False Positive Count
- False Negative Count
- Training Time

## 7. Experimental Results

Results will be added after each experiment.

| Experiment | Algorithm / Technique | Main Result | Status |
|---|---|---|---|
| E1 | Dataset Understanding | Pending | Not Started |
| E2 | Baseline Models | Pending | Not Started |
| E3 | Imbalance Handling | Pending | Not Started |
| E4 | Threshold Analysis | Pending | Not Started |
| E5 | Comparative Analysis | Pending | Not Started |

## 8. Observations and Notes

This section will document important findings, unexpected results, implementation issues, and possible explanations observed during the experiments.

## 9. Final Experimental Summary

## Consolidated Baseline Benchmark

Seven traditional machine learning algorithms were evaluated using the same stratified training and testing split.

CatBoost achieved the highest F1-score (84.52%), recall (74.74%), and PR-AUC (81.10%). Random Forest achieved the highest precision (98.57%), while XGBoost achieved the highest ROC-AUC (97.18%). Logistic Regression provided the shortest training time (0.46 seconds). LightGBM demonstrated comparatively weak performance under its initial configuration.

The baseline results indicate that ensemble-based methods, particularly CatBoost, Random Forest, and XGBoost, are promising for this dataset. However, the results also demonstrate that model performance varies across evaluation metrics. Further experiments will investigate the effect of class-imbalance handling and classification threshold selection.