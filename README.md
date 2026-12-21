# Credit Card Fraud Detection Using Traditional Machine Learning

## Project Overview

This project evaluates traditional machine learning algorithms for credit card fraud detection under severe class imbalance. It investigates how different classification algorithms perform when identifying fraudulent transactions in a highly imbalanced financial dataset.

The project also explores the impact of class imbalance handling techniques and classification threshold adjustment on fraud detection performance.

The primary objective is to conduct a comparative experimental study and understand the trade-offs between precision, recall, F1-score, PR-AUC, and computational training time.

## Research Focus

**Evaluating Traditional Machine Learning Algorithms for Credit Card Fraud Detection under Severe Class Imbalance**

The study focuses on three main aspects:

- Comparative evaluation of traditional machine learning algorithms.
- Investigation of class imbalance handling techniques.
- Analysis of classification thresholds and their effect on fraud detection performance.

## Dataset

The experiments use the publicly available **ULB Credit Card Fraud Detection Dataset**.

- Original transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Original fraud proportion: approximately 0.173%
- Features: Time, V1–V28, Amount, and Class.

The working dataset was cleaned by removing 1,081 exact duplicate rows, resulting in 283,726 transactions. The original dataset is not included in this repository.

Dataset source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Machine Learning Algorithms

Seven traditional machine learning algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. XGBoost
6. LightGBM
7. CatBoost

## Experimental Methodology

The experimental workflow includes:

1. Dataset loading and initial understanding.
2. Data cleaning and exploratory data analysis.
3. Stratified train-test splitting.
4. Feature scaling and feature engineering.
5. Baseline model development and comparison.
6. Class imbalance experiments using class weighting, random undersampling, random oversampling, and SMOTE.
7. Classification threshold analysis.
8. Performance evaluation and visualization.

The dataset was divided into 80% training and 20% testing subsets using stratified sampling. The test set was kept unchanged during the class imbalance experiments.

## Baseline Results

The following table presents selected results from the baseline model comparison.

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 83.58% | 58.95% | 69.14% | 96.06% | 69.53% |
| Decision Tree | 70.21% | 69.47% | 69.84% | 84.71% | 48.83% |
| Random Forest | 98.57% | 72.63% | 83.64% | 92.44% | 79.05% |
| SVM | 87.30% | 57.89% | 69.62% | 95.44% | 71.42% |
| XGBoost | 95.77% | 71.58% | 81.93% | 97.18% | 79.70% |
| LightGBM | 17.60% | 43.16% | 25.00% | 57.94% | 11.11% |
| CatBoost | 97.26% | 74.74% | 84.52% | 97.15% | 81.10% |

**Key observations:**

- CatBoost achieved the highest baseline F1-score and PR-AUC.
- Random Forest achieved the highest precision.
- XGBoost achieved the highest ROC-AUC.
- Logistic Regression had the shortest training time among the evaluated models.
- LightGBM performed poorly under the configuration used in this experiment.

## Class Imbalance Experiments

Four approaches were investigated using Logistic Regression:

- Class weighting
- Random undersampling
- Random oversampling
- SMOTE

These approaches increased fraud recall to 87.37% at the default classification threshold. However, they also produced substantially more false positives and lower precision.

This demonstrates the importance of considering the trade-off between detecting fraudulent transactions and incorrectly flagging legitimate transactions.

## Classification Threshold Analysis

Classification thresholds were investigated for Logistic Regression and CatBoost.

For Logistic Regression, a threshold of 0.10 achieved an F1-score of 77.78%, compared with 69.14% at the default threshold of 0.50.

CatBoost achieved its highest F1-score of 84.52% at the default threshold of 0.50 in the tested threshold range.

These results illustrate that classification threshold selection can influence fraud detection performance.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- LightGBM
- CatBoost
- Jupyter Notebook

## Repository Structure

```text
credit-card-fraud-detection-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── src/
│
├── results/
│   ├── figures/
│   └── metrics/
│
└── reports/
    ├── 01_research_proposal.md
    ├── 02_literature_review.md
    ├── 03_experimental_log.md
    └── 04_final_case_study.md
```

## Reproducibility

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection-ml.git
cd credit-card-fraud-detection-ml
```

Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle and place the original `creditcard.csv` file in:

```text
data/raw/creditcard.csv
```

Open the notebook in Jupyter and execute its cells in order.

## Limitations

- The baseline comparison uses a single stratified train-test split.
- Extensive hyperparameter optimization was not performed.
- Class imbalance techniques were investigated using Logistic Regression rather than every evaluated model.
- Threshold analysis used test-set predictions and is exploratory; threshold selection should be performed on validation data in a publication-quality evaluation.
- Duplicate removal and the assumed daily periodicity used for time-based feature engineering require further sensitivity analysis.
- Results are based on a historical, anonymized dataset and do not establish performance in a live fraud detection environment.

## Conclusion

The experiments show that traditional machine learning algorithms can provide useful performance for credit card fraud detection, even under severe class imbalance. However, model selection cannot rely on accuracy or a single evaluation metric. Precision, recall, F1-score, PR-AUC, false-positive behaviour, and computational cost must be considered together.

CatBoost produced the strongest overall baseline F1-score and PR-AUC in this experiment, while threshold analysis demonstrated the potential to improve the balance between precision and recall.

This project provides an experimental foundation for further research into reliable and adaptive traditional machine learning for imbalanced tabular data.

---

**Project Type:** Traditional Machine Learning Research Case Study  
**Application Domain:** Financial Fraud Detection  
**Status:** Initial experimental evaluation completed
