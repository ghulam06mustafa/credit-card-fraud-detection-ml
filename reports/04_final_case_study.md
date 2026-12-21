# Evaluating Traditional Machine Learning Algorithms for Credit Card Fraud Detection under Severe Class Imbalance

## Abstract

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent a very small proportion of overall financial transactions. This class imbalance can affect the ability of traditional machine learning algorithms to identify fraudulent activities while maintaining an acceptable false-positive rate. This study evaluates seven traditional machine learning algorithms for credit card fraud detection using a publicly available transaction dataset. The evaluated algorithms include Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (SVM), XGBoost, LightGBM, and CatBoost.

The experimental process includes data understanding, cleaning, exploratory data analysis, preprocessing, feature engineering, baseline model evaluation, class imbalance handling, and classification threshold analysis. Random undersampling, random oversampling, SMOTE, and class weighting are investigated using Logistic Regression. Model performance is evaluated using precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrices, and training time.

Among the baseline configurations, CatBoost achieves the highest F1-score of 84.52% and PR-AUC of 81.10%, while XGBoost achieves the highest ROC-AUC of 97.18%. Random Forest records the highest precision of 98.57%. The imbalance-handling experiments show that recall can be increased through different balancing approaches, although this introduces substantial false positives. Classification threshold analysis further demonstrates that model performance can be influenced by adjusting the decision threshold without retraining the model. These findings highlight the importance of evaluating fraud detection algorithms using multiple performance measures rather than relying on accuracy alone.

**Keywords:** Credit Card Fraud Detection, Traditional Machine Learning, Class Imbalance, SMOTE, Random Undersampling, Random Oversampling, CatBoost, XGBoost, Classification Threshold.

---

# 1. Introduction

## 1.1 Background

The increasing use of electronic payments and digital financial services has made credit card transactions an important part of modern financial systems. However, the growth of electronic transactions has also increased the importance of identifying fraudulent activities accurately and efficiently.

Credit card fraud detection can be formulated as a binary classification problem in which each transaction is classified as either legitimate or fraudulent. One of the main difficulties in this problem is the significant imbalance between the two classes. Legitimate transactions generally represent the overwhelming majority of transaction records, while fraudulent transactions account for only a small proportion.

Traditional machine learning algorithms can achieve high overall accuracy in such situations by primarily predicting the majority class. However, this does not necessarily indicate effective fraud detection because fraudulent transactions may remain undetected.

Consequently, evaluating fraud detection algorithms requires particular attention to precision, recall, F1-score, ROC-AUC, and Precision-Recall AUC. The selection of an appropriate evaluation strategy is essential for understanding the actual performance of machine learning models under severe class imbalance.

## 1.2 Problem Statement

Credit card fraud detection presents a significant machine learning challenge because fraudulent transactions are extremely rare compared with legitimate transactions. This imbalance can influence model learning and result in classifiers that achieve high overall accuracy but fail to identify a sufficient number of fraudulent transactions. Furthermore, improving fraud detection recall can increase false-positive predictions, creating an operational trade-off between identifying fraudulent activities and incorrectly flagging legitimate transactions. Therefore, a systematic evaluation of traditional machine learning algorithms and imbalance-handling techniques is required to understand their comparative performance and identify suitable approaches for this classification problem.

## 1.3 Aim

To evaluate and compare traditional machine learning algorithms for credit card fraud detection under severe class imbalance and investigate the influence of different imbalance-handling techniques and classification thresholds on detection performance.

## 1.4 Objectives

1. To examine and preprocess a publicly available credit card transaction dataset.
2. To implement and evaluate seven traditional machine learning algorithms.
3. To investigate the influence of class weighting, random undersampling, random oversampling, and SMOTE on fraud detection performance.
4. To evaluate the effect of classification threshold adjustments on precision, recall, and F1-score.
5. To compare model performance using classification metrics and computational training time.

## 1.5 Research Questions

**RQ1:** How do different traditional machine learning algorithms perform in credit card fraud detection under severe class imbalance?

**RQ2:** How do class weighting, random undersampling, random oversampling, and SMOTE influence fraud detection performance?

**RQ3:** What trade-offs exist between fraud detection recall and false-positive predictions?

**RQ4:** How does classification threshold adjustment influence the precision-recall balance of selected machine learning models?

---

# 2. Dataset Description

## 2.1 Dataset Source

The experiments use the publicly available Credit Card Fraud Detection dataset distributed through Kaggle and associated with the research dataset from the Machine Learning Group at Université Libre de Bruxelles (ULB).

The dataset contains European credit card transactions recorded over a two-day period.

## 2.2 Dataset Characteristics

| Characteristic | Description |
|---|---|
| Original records | 284,807 |
| Original features | 30 |
| Target variable | Class |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Legitimate class proportion | 99.8273% |
| Fraud class proportion | 0.1727% |
| Missing values | 0 |

The dataset contains the following feature groups:

- **Time:** Elapsed time between transactions.
- **V1–V28:** Anonymized numerical features obtained through Principal Component Analysis.
- **Amount:** Transaction amount.
- **Class:** Target variable, where 0 represents a legitimate transaction and 1 represents a fraudulent transaction.

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.173% of the original records.

## 2.3 Dataset Distribution

The original dataset contains 284,315 legitimate transactions and 492 fraudulent transactions. This distribution demonstrates the severe class imbalance that motivates the experimental investigation.

---

# 3. Research Methodology

## 3.1 Experimental Workflow

The experimental methodology follows these stages:

1. Dataset acquisition and loading.
2. Initial data understanding.
3. Data quality assessment and cleaning.
4. Exploratory data analysis.
5. Data preprocessing.
6. Feature engineering.
7. Baseline machine learning experiments.
8. Class imbalance handling.
9. Classification threshold analysis.
10. Model performance comparison and evaluation.

## 3.2 Data Understanding

The dataset was inspected to identify its dimensions, feature names, data types, missing values, duplicate records, statistical characteristics, and target class distribution.

The initial inspection identified:

- 284,807 transaction records.
- 31 columns, including the target variable.
- 30 numerical feature columns.
- No missing values.
- 1,081 exact duplicate records.
- Two target classes.

## 3.3 Data Cleaning

The dataset contained 1,081 exact duplicate rows. These records were removed from the working dataset using the Pandas `drop_duplicates()` operation.

The duplicate removal resulted in the following distribution:

| Class | Original | After duplicate removal |
|---|---:|---:|
| Legitimate | 284,315 | 283,253 |
| Fraud | 492 | 473 |
| Total | 284,807 | 283,726 |

The cleaned dataset therefore contained 283,726 transactions.

The original dataset was retained separately, and the cleaned version was saved in the processed data directory.

**Data cleaning consideration:** Exact duplicate records were removed as a preprocessing decision. Because identical feature values do not necessarily establish that two financial transactions are invalid duplicates, the impact of retaining versus removing these records should be investigated in future sensitivity experiments.

## 3.4 Exploratory Data Analysis

Exploratory data analysis was performed to understand the characteristics of the transaction dataset.

The following analyses were conducted:

- Distribution of legitimate and fraudulent transactions.
- Distribution of transaction amounts.
- Comparison of transaction amounts across the two classes.
- Distribution of transaction time.
- Correlation analysis among numerical features.
- Correlation of individual features with the target variable.
- Class-wise distribution of selected anonymized features.
- Logarithmic transformation-based visualization of transaction amounts.

The analysis confirmed the severe class imbalance and identified substantial variation in transaction amounts.

Several anonymized features demonstrated different distributions between legitimate and fraudulent transactions. However, the distributions also showed overlap, indicating that individual features alone do not completely distinguish the two classes.

The correlation analysis also identified associations between selected anonymized features and the target variable.

## 3.5 Data Preprocessing

The target variable was separated from the input features.

- Input features: `X`
- Target variable: `y`

A stratified train-test split was applied to preserve the class distribution.

| Dataset | Records | Fraud records |
|---|---:|---:|
| Training | 226,980 | 378 |
| Testing | 56,746 | 95 |
| Total | 283,726 | 473 |

The dataset was divided using an 80:20 ratio, with `random_state=42` and stratification based on the target variable.

### Feature Scaling

StandardScaler was applied to the numerical features for algorithms requiring scaled inputs.

The scaler was fitted using the training dataset and subsequently applied to the test dataset.

This prevented the test dataset from influencing the scaling parameters.

Scaled features were used for Logistic Regression and SVM, while tree-based algorithms were trained using the unscaled feature-engineered data.

## 3.6 Feature Engineering

Two additional features were created.

### 3.6.1 Logarithmic Transaction Amount

A logarithmic transformation was applied to the transaction amount:

`Amount_log = log(1 + Amount)`

This transformation was introduced to provide an alternative representation of transaction amounts with a highly skewed distribution.

### 3.6.2 Cyclic Time Features

Two cyclic features were generated using a period of 86,400 seconds:

`Time_sin = sin(2π × time_of_day / 86400)`

`Time_cos = cos(2π × time_of_day / 86400)`

These transformations were introduced to represent the time variable cyclically.

The resulting feature-engineered dataset contained 33 input features.

**Important assumption:** The original Time variable represents elapsed seconds from the beginning of the dataset. The 86,400-second period was therefore an experimental daily-cycle assumption rather than a verified actual time-of-day representation.

---

# 4. Experimental Setup

## 4.1 Machine Learning Algorithms

Seven traditional machine learning algorithms were selected for comparative evaluation.

| Algorithm | Model category |
|---|---|
| Logistic Regression | Linear classification |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning |
| Support Vector Machine | Margin-based classification |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |

The models were trained using the same training and testing partitions to support comparative evaluation.

## 4.2 Evaluation Metrics

The following evaluation metrics were used.

**Accuracy:** Measures the proportion of correctly classified transactions.

**Precision:** Measures the proportion of transactions predicted as fraudulent that were actually fraudulent.

**Recall:** Measures the proportion of actual fraudulent transactions correctly identified.

**F1-score:** Represents the harmonic mean of precision and recall.

**ROC-AUC:** Measures the ability of a classifier to distinguish between the two classes across different classification thresholds.

**PR-AUC:** Average precision summarizes the precision-recall relationship across different classification thresholds.

**Confusion Matrix:** Presents true positives, true negatives, false positives, and false negatives.

**Training Time:** Measures the time required to train each model under the recorded experimental environment.

## 4.3 Baseline Model Configurations

The baseline configurations were:

| Model | Configuration |
|---|---|
| Logistic Regression | max_iter=1000 |
| Decision Tree | Default parameters, random_state=42 |
| Random Forest | 100 estimators, random_state=42, n_jobs=-1 |
| SVM | LinearSVC with C=1.0, max_iter=5000, calibrated using 3-fold CV |
| XGBoost | 100 estimators, max_depth=6, learning_rate=0.1 |
| LightGBM | 100 estimators, num_leaves=31, learning_rate=0.1 |
| CatBoost | 100 iterations, depth=6, learning_rate=0.1 |

The experiments used the parameter configurations documented above. The results should therefore be interpreted as comparisons of the tested configurations rather than exhaustive comparisons of the algorithms after hyperparameter optimization.

---

# 5. Experimental Results

## 5.1 Baseline Model Performance

The seven machine learning algorithms were initially evaluated without applying additional class-balancing techniques.

### Table 5.1: Baseline Model Performance

| Model | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8358 | 0.5895 | 0.6914 | 0.9606 | 0.6953 | 0.4607 |
| Decision Tree | 0.7021 | 0.6947 | 0.6984 | 0.8471 | 0.4883 | 11.9075 |
| Random Forest | 0.9857 | 0.7263 | 0.8364 | 0.9244 | 0.7905 | 37.6213 |
| SVM | 0.8730 | 0.5789 | 0.6962 | 0.9544 | 0.7142 | 1.9709 |
| XGBoost | 0.9577 | 0.7158 | 0.8193 | 0.9718 | 0.7970 | 3.0925 |
| LightGBM | 0.1760 | 0.4316 | 0.2500 | 0.5794 | 0.1111 | 0.9689 |
| CatBoost | 0.9726 | 0.7474 | 0.8452 | 0.9715 | 0.8110 | 2.9871 |

### 5.1.1 Comparative Analysis

CatBoost achieved the highest baseline F1-score of 0.8452 and PR-AUC of 0.8110. It also achieved a recall of 0.7474 and precision of 0.9726.

Random Forest achieved the highest precision of 0.9857, with a recall of 0.7263. However, its training time was considerably higher than that of the other models.

XGBoost achieved the highest ROC-AUC of 0.9718 and a PR-AUC of 0.7970. Its overall performance was close to CatBoost, with a lower F1-score of 0.8193.

Logistic Regression provided the shortest training time of approximately 0.46 seconds. However, its recall of 0.5895 indicates that it missed a considerable proportion of fraudulent transactions at the default classification threshold.

LightGBM demonstrated the weakest results under the tested configuration, with an F1-score of 0.2500 and PR-AUC of 0.1111.

### 5.1.2 Baseline Performance Finding

The baseline results identify CatBoost, XGBoost, and Random Forest as the strongest configurations among the seven evaluated models. CatBoost achieved the strongest overall balance according to F1-score and PR-AUC, while Random Forest provided the highest precision.

## 5.2 Class Imbalance Handling

Four imbalance-handling approaches were investigated using Logistic Regression:

1. Class weighting.
2. Random undersampling.
3. Random oversampling.
4. SMOTE.

The approaches were applied to the training dataset only. The original test dataset was retained for evaluation.

### 5.2.1 Class Weighting

The `class_weight="balanced"` parameter was applied to Logistic Regression.

| Metric | Result |
|---|---:|
| Accuracy | 97.53% |
| Precision | 5.65% |
| Recall | 87.37% |
| F1-score | 10.61% |
| ROC-AUC | 96.95% |
| PR-AUC | 67.35% |
| Training time | 1.0876 s |

Confusion matrix:

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 55,264 | 1,387 |
| Actual fraud | 12 | 83 |

Class weighting increased fraud detection recall to 87.37%, detecting 83 of the 95 fraudulent test transactions. However, it also produced 1,387 false positives and reduced precision to 5.65%.

### 5.2.2 Random Undersampling

Random undersampling reduced the majority class to match the number of minority-class training observations.

| Class | Before | After |
|---|---:|---:|
| Legitimate | 226,602 | 378 |
| Fraud | 378 | 378 |
| Total | 226,980 | 756 |

Performance:

| Metric | Result |
|---|---:|
| Accuracy | 97.25% |
| Precision | 5.09% |
| Recall | 87.37% |
| F1-score | 9.62% |
| ROC-AUC | 95.92% |
| PR-AUC | 57.79% |
| Training time | 0.0067 s |

Random undersampling achieved high recall but substantially reduced the amount of majority-class training information. It also produced 1,548 false positives.

### 5.2.3 Random Oversampling

Random oversampling increased the number of minority-class training samples by duplicating existing fraud observations.

| Class | Before | After |
|---|---:|---:|
| Legitimate | 226,602 | 226,602 |
| Fraud | 378 | 226,602 |
| Total | 226,980 | 453,204 |

Performance:

| Metric | Result |
|---|---:|
| Accuracy | 97.56% |
| Precision | 5.71% |
| Recall | 87.37% |
| F1-score | 10.72% |
| ROC-AUC | 96.99% |
| PR-AUC | 67.46% |
| Training time | 2.2834 s |

Random oversampling achieved the highest F1-score among the four imbalance-handling experiments. However, it generated 1,371 false positives.

### 5.2.4 SMOTE

SMOTE generated synthetic minority-class observations using nearest-neighbour relationships.

| Class | Before | After |
|---|---:|---:|
| Legitimate | 226,602 | 226,602 |
| Fraud | 378 | 226,602 |
| Total | 226,980 | 453,204 |

Performance:

| Metric | Result |
|---|---:|
| Accuracy | 97.38% |
| Precision | 5.33% |
| Recall | 87.37% |
| F1-score | 10.05% |
| ROC-AUC | 96.55% |
| PR-AUC | 68.64% |
| Training time | 2.6378 s |

SMOTE achieved the highest PR-AUC among the four imbalance-handling approaches. However, its precision and F1-score remained below the results obtained using random oversampling.

### 5.2.5 Comparative Results of Imbalance Handling

| Approach | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Original Logistic Regression | 83.58% | 58.95% | 69.14% | 96.06% | 69.53% |
| Class Weighting | 5.65% | 87.37% | 10.61% | 96.95% | 67.35% |
| Random Undersampling | 5.09% | 87.37% | 9.62% | 95.92% | 57.79% |
| Random Oversampling | 5.71% | 87.37% | 10.72% | 96.99% | 67.46% |
| SMOTE | 5.33% | 87.37% | 10.05% | 96.55% | 68.64% |

### 5.2.6 Discussion

The results demonstrate that balancing the training dataset does not automatically improve all aspects of classification performance.

All four imbalance-handling approaches increased recall from 58.95% to 87.37%. However, this improvement was accompanied by a considerable reduction in precision and F1-score at the default threshold.

Random oversampling achieved the highest F1-score of 10.72%, while SMOTE achieved the highest PR-AUC of 68.64%.

The results indicate that imbalance-handling techniques influence the prediction behaviour of Logistic Regression, but their effectiveness depends on the performance measure being considered.

---

# 6. Classification Threshold Analysis

Classification threshold analysis was performed to investigate the influence of decision thresholds on fraud detection performance.

The default threshold of 0.5 was compared with thresholds ranging from 0.1 to 0.9.

## 6.1 Logistic Regression Threshold Analysis

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.1 | 82.35% | 73.68% | 77.78% |
| 0.2 | 83.75% | 70.53% | 76.57% |
| 0.3 | 83.33% | 63.16% | 71.86% |
| 0.4 | 84.29% | 62.11% | 71.52% |
| 0.5 | 83.58% | 58.95% | 69.14% |
| 0.6 | 84.13% | 55.79% | 67.09% |
| 0.7 | 84.75% | 52.63% | 64.94% |
| 0.8 | 83.93% | 49.47% | 62.25% |
| 0.9 | 82.69% | 45.26% | 58.50% |

Threshold 0.1 achieved the highest F1-score of 77.78%. Compared with the default threshold of 0.5, recall increased from 58.95% to 73.68%.

The results demonstrate that lowering the classification threshold can improve fraud detection recall while increasing the number of transactions classified as fraudulent.

## 6.2 CatBoost Threshold Analysis

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.1 | 89.16% | 77.89% | 83.15% |
| 0.2 | 92.41% | 76.84% | 83.91% |
| 0.3 | 93.42% | 74.74% | 83.04% |
| 0.4 | 95.95% | 74.74% | 84.02% |
| 0.5 | 97.26% | 74.74% | 84.52% |
| 0.6 | 97.18% | 72.63% | 83.13% |
| 0.7 | 97.18% | 72.63% | 83.13% |
| 0.8 | 97.06% | 69.47% | 80.98% |
| 0.9 | 97.01% | 68.42% | 80.25% |

The default threshold of 0.5 achieved the highest F1-score of 84.52%. A threshold of 0.1 achieved the highest recall of 77.89%, with precision remaining at 89.16%.

### 6.3 Threshold Analysis Findings

The threshold experiments demonstrate that the same trained model can produce different precision and recall values depending on the classification threshold.

For Logistic Regression, lowering the threshold to 0.1 improved F1-score considerably compared with the default threshold.

For CatBoost, the default threshold of 0.5 remained the strongest tested configuration when F1-score was used as the selection criterion.

These findings indicate that threshold selection should be considered an important part of fraud detection model evaluation.

**Methodological qualification:** The threshold results were calculated using the available test-set predictions. Because the test set was also used to compare thresholds, the selected threshold is exploratory and its performance should not be treated as an independent final estimate. A separate validation dataset or cross-validation-based threshold selection should be used before reporting a final paper-level test result.

---

# 7. Final Model Evaluation

## 7.1 ROC Curve Analysis

ROC curves were generated for all seven baseline models.

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.9606 |
| Decision Tree | 0.8471 |
| Random Forest | 0.9244 |
| SVM | 0.9544 |
| XGBoost | 0.9718 |
| LightGBM | 0.5794 |
| CatBoost | 0.9715 |

XGBoost achieved the highest ROC-AUC, closely followed by CatBoost. Both models demonstrated strong discriminatory performance under the tested configurations.

## 7.2 Precision-Recall Curve Analysis

| Model | PR-AUC |
|---|---:|
| Logistic Regression | 0.6953 |
| Decision Tree | 0.4883 |
| Random Forest | 0.7905 |
| SVM | 0.7142 |
| XGBoost | 0.7970 |
| LightGBM | 0.1111 |
| CatBoost | 0.8110 |

CatBoost achieved the highest PR-AUC, followed by XGBoost and Random Forest.

The Precision-Recall curve provides an important complementary view of model performance because the dataset contains a very small proportion of fraudulent transactions.

## 7.3 Confusion Matrix Analysis

The test dataset contained 56,651 legitimate transactions and 95 fraudulent transactions.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 56,640 | 11 | 39 | 56 |
| Decision Tree | 56,623 | 28 | 29 | 66 |
| Random Forest | 56,650 | 1 | 26 | 69 |
| SVM | 56,643 | 8 | 40 | 55 |
| XGBoost | 56,648 | 3 | 27 | 68 |
| LightGBM | 56,459 | 192 | 54 | 41 |
| CatBoost | 56,649 | 2 | 24 | 71 |

CatBoost detected the highest number of fraudulent transactions, identifying 71 of the 95 fraud cases while producing two false positives.

Random Forest produced only one false positive and detected 69 fraudulent transactions.

XGBoost detected 68 fraudulent transactions and produced three false positives.

These results further demonstrate the competitive performance of CatBoost, Random Forest, and XGBoost.

---

# 8. Overall Discussion

The experiments provide several observations about traditional machine learning approaches to credit card fraud detection under severe class imbalance.

First, the baseline comparison demonstrates that different traditional machine learning algorithms exhibit different performance characteristics. CatBoost achieved the strongest F1-score and PR-AUC, while Random Forest achieved the highest precision. XGBoost demonstrated the highest ROC-AUC.

Second, the imbalance-handling experiments showed that class weighting, random undersampling, random oversampling, and SMOTE increased the recall of Logistic Regression. However, this improvement came at the cost of precision and F1-score under the default classification threshold.

Third, the threshold experiments demonstrated that changing the classification threshold can influence the balance between fraud detection and false-positive predictions. Logistic Regression achieved a higher F1-score at a threshold of 0.1 than at the default threshold of 0.5. CatBoost maintained its strongest F1-score at the default threshold among those tested.

Fourth, the training-time comparison revealed substantial computational differences between the tested configurations. Logistic Regression was the fastest baseline model, while Random Forest required the longest training time. CatBoost and XGBoost provided competitive predictive performance with considerably shorter training times than Random Forest in this experiment.

Overall, the findings suggest that model selection for credit card fraud detection should consider several evaluation dimensions, including fraud detection performance, false-positive behaviour, ranking quality, and computational cost.

---

# 9. Limitations

The following limitations should be considered when interpreting the experimental findings.

1. **Dataset coverage:** The dataset represents transactions collected over a two-day period. It does not provide sufficient temporal coverage to establish model performance under long-term changes in fraud behaviour.

2. **Single train-test split:** The experiments use one stratified 80:20 split. Repeated experiments or cross-validation are required to investigate performance variability.

3. **Limited hyperparameter optimization:** The algorithms were evaluated using specified baseline configurations rather than exhaustive hyperparameter searches.

4. **Duplicate removal assumption:** Exact duplicate records were removed, but their removal may affect the distribution and information content of the dataset. A sensitivity experiment retaining duplicates would help establish the impact of this decision.

5. **Feature engineering assumptions:** The cyclic transformation of Time assumes a daily period of 86,400 seconds, which is not independently verified as actual time-of-day information.

6. **Threshold selection:** Thresholds were compared using the test-set predictions. An independent validation procedure is required to select thresholds without using the final test data.

7. **Imbalance handling scope:** The four imbalance-handling techniques were investigated using Logistic Regression. Their effectiveness across all seven algorithms has not been established.

8. **Computational environment:** Training times reflect the particular local computing environment and should not be treated as universal measures of algorithm efficiency.

9. **Synthetic sample considerations:** SMOTE generates synthetic observations based on feature-space neighbourhoods. Its suitability for anonymized transaction features should be investigated further.

---

# 10. Conclusion

This study evaluated seven traditional machine learning algorithms for credit card fraud detection under severe class imbalance. The experimental methodology included data cleaning, exploratory data analysis, preprocessing, feature engineering, baseline model evaluation, imbalance handling, classification threshold analysis, and comparative performance evaluation.

Among the seven baseline configurations, CatBoost achieved the highest F1-score of 84.52% and PR-AUC of 81.10%. Random Forest achieved the highest precision of 98.57%, while XGBoost achieved the highest ROC-AUC of 97.18%.

The investigation of class weighting, random undersampling, random oversampling, and SMOTE using Logistic Regression demonstrated that imbalance-handling techniques can substantially increase fraud detection recall. However, these improvements were accompanied by significant reductions in precision and F1-score at the default classification threshold.

Threshold analysis further demonstrated that classification decisions can be adjusted to influence the balance between fraud detection and false-positive predictions. Logistic Regression achieved its highest tested F1-score at a threshold of 0.1, whereas CatBoost achieved its highest tested F1-score at the default threshold of 0.5.

The overall findings demonstrate that the evaluation of credit card fraud detection algorithms requires more than overall accuracy. Precision, recall, F1-score, PR-AUC, confusion matrices, and computational requirements provide complementary information for comparing different approaches.

The experiments establish an initial comparative baseline for further investigation into reliable machine learning methods for imbalanced tabular data.

---

# 11. Future Research Directions

The following directions are identified for subsequent investigation:

1. **Repeated evaluation:** Conduct repeated stratified experiments or cross-validation to investigate model stability and performance variability.

2. **Hyperparameter optimization:** Investigate the influence of model parameters on the performance of CatBoost, XGBoost, Random Forest, and LightGBM.

3. **Advanced imbalance handling:** Investigate combinations of sampling, class weighting, and algorithm-specific imbalance strategies.

4. **Threshold optimization:** Develop a validation-based threshold selection procedure that considers the relative costs of false positives and false negatives.

5. **Feature importance and explainability:** Investigate the contribution of transaction features using appropriate model interpretation techniques.

6. **Concept drift:** Extend the investigation to temporally distributed transaction datasets to examine changes in transaction and fraud patterns.

7. **Adaptive learning:** Investigate traditional machine learning approaches that can respond to evolving data distributions.

8. **Cost-sensitive evaluation:** Introduce cost-based evaluation to represent the financial and operational consequences of fraud detection errors.

---

# 12. Reproducibility and Project Organization

The experimental implementation was developed using Python in a local Windows environment.

The project uses the following libraries:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- LightGBM
- CatBoost
- SciPy

The project is organized into the following directories:

```text
Project-01-Fraud-Benchmark/
│
├── data/
│   ├── raw/
│   └── processed/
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

The cleaned dataset, experimental metrics, figures, and research documentation are maintained separately to support reproducibility and future extensions.

---



**End of Case Study Documentation**