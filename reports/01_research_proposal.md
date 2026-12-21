# Research Proposal

# Evaluating Traditional Machine Learning Algorithms for Credit Card Fraud Detection under Severe Class Imbalance

## 1.1 Background of the Study

The increasing use of electronic payment systems and digital financial services has made credit card transactions an important component of modern financial activities. However, the growth of digital transactions has also increased the importance of identifying fraudulent activities accurately and efficiently. Credit card fraud detection is a challenging classification problem because fraudulent transactions represent only a very small proportion of the overall transaction population. Consequently, the resulting datasets are generally characterized by severe class imbalance, where legitimate transactions substantially outnumber fraudulent transactions.

Traditional machine learning algorithms provide several approaches for addressing this classification problem. Algorithms such as Logistic Regression, Decision Trees, Random Forest, Support Vector Machines, and gradient boosting methods can learn patterns from historical transaction data and classify transactions according to their likelihood of being fraudulent. However, their effectiveness depends on several factors, including the distribution of the training data, feature characteristics, model configuration, classification thresholds, and evaluation methodology.

Existing research has investigated the use of feature extraction, sampling strategies, and ensemble learning to improve credit card fraud detection. However, evaluating fraud detection models requires more than measuring overall classification accuracy. A model may achieve high accuracy while failing to identify a substantial proportion of fraudulent transactions. Therefore, evaluation should consider precision, recall, F1-score, Precision-Recall Area Under the Curve (PR-AUC), confusion matrices, and the practical consequences of false-positive and false-negative predictions.

Another important consideration is that fraud detection is not necessarily a static classification problem. Transaction patterns and fraudulent strategies may change over time, potentially reducing the effectiveness of models trained on historical data. Research has therefore also examined concept drift and the continuous adaptation of fraud detection models.

This study investigates the behaviour of traditional machine learning algorithms in credit card fraud detection, with particular attention to severe class imbalance. It will establish comparable experimental baselines, examine the effects of different learning algorithms and evaluation approaches, and critically analyse the strengths, weaknesses, and limitations of the resulting models. The findings will provide an empirical foundation for further investigation into improving the reliability and adaptability of traditional machine learning methods for fraud detection.

## 1.2 Problem Statement

Credit card fraud detection is a challenging machine learning problem because fraudulent transactions constitute a very small proportion of overall financial transactions. This severe class imbalance creates difficulties for traditional machine learning classifiers, which may become biased towards the majority class and achieve apparently high accuracy while failing to identify fraudulent transactions effectively.

Although several traditional machine learning algorithms, including Logistic Regression, Decision Trees, Random Forest, Support Vector Machines, and gradient boosting methods, have been applied to fraud detection, their performance can vary considerably under imbalanced data conditions. Furthermore, the application of sampling techniques, class weighting, and classification threshold adjustments may influence the trade-off between detecting fraudulent transactions and incorrectly flagging legitimate transactions.

A further challenge is the selection of appropriate evaluation measures. Accuracy alone does not adequately represent a model's ability to detect minority-class transactions. Precision, recall, F1-score, Precision-Recall Area Under the Curve (PR-AUC), and false-positive and false-negative rates must also be considered to obtain a more meaningful assessment.

Therefore, this study will conduct a systematic experimental investigation of traditional machine learning algorithms for credit card fraud detection under severe class imbalance. It will comparatively evaluate selected algorithms, investigate the influence of different imbalance-handling strategies, and analyse their performance using appropriate evaluation measures. The investigation will identify the strengths, limitations, and trade-offs of the evaluated approaches, providing an empirical foundation for further research into more reliable fraud detection methods.


## 1.3 Research Aim

The aim of this study is to systematically evaluate and compare traditional machine learning algorithms for credit card fraud detection under severe class imbalance, investigating their predictive performance, the effectiveness of different imbalance-handling strategies, and the trade-offs between fraud detection and false-positive predictions.

## 1.4 Research Objectives

The specific objectives of this study are:

1. To investigate the characteristics and challenges of severe class imbalance in credit card transaction datasets.

2. To implement and comparatively evaluate selected traditional machine learning algorithms for credit card fraud detection using appropriate performance metrics.

3. To examine the effectiveness of different class imbalance-handling techniques, including resampling methods and class weighting, in improving fraud detection performance.

4. To analyse the trade-offs between fraud detection capability and false-positive predictions across different machine learning algorithms and experimental configurations.

5. To identify the strengths, limitations, and potential improvement opportunities of traditional machine learning approaches for credit card fraud detection under severe class imbalance.

## 1.5 Research Questions

This study will address the following research questions:

**RQ1:** How do different traditional machine learning algorithms perform in detecting credit card fraud under severe class imbalance?

**RQ2:** To what extent do different class imbalance-handling techniques, including resampling methods and class weighting, influence the performance of traditional machine learning algorithms?

**RQ3:** How do different machine learning algorithms and imbalance-handling strategies affect the trade-off between fraud detection capability and false-positive predictions?

**RQ4:** Which traditional machine learning algorithms and experimental configurations provide the most effective balance between fraud detection performance, reliability, and computational efficiency?

## 1.6 Scope of the Study

This study focuses on the experimental evaluation of traditional machine learning algorithms for credit card fraud detection using highly imbalanced transaction data. The investigation will consider selected classification algorithms, including Logistic Regression, Decision Trees, Random Forest, Support Vector Machines, and gradient boosting algorithms such as XGBoost, LightGBM, and CatBoost.

The study will examine data preprocessing, exploratory data analysis, feature characteristics, class distribution, and different approaches to handling class imbalance. These approaches may include class weighting, random undersampling, random oversampling, and Synthetic Minority Over-sampling Technique (SMOTE).

Model performance will be evaluated using appropriate classification metrics, including precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion matrices. Particular attention will be given to the identification of fraudulent transactions and the number of legitimate transactions incorrectly classified as fraudulent.

The experimental investigation will initially use a publicly available credit card fraud dataset. The study will focus on controlled experimentation and comparative analysis rather than developing a production-ready banking fraud detection system. Real-time deployment, integration with banking infrastructure, and access to confidential financial transaction records are outside the initial scope of this project.

## 1.7 Expected Outcomes

The expected outcomes of this study include:

1. A comprehensive understanding of the characteristics and challenges associated with highly imbalanced credit card transaction data.

2. A reproducible experimental benchmark of selected traditional machine learning algorithms for credit card fraud detection.

3. A comparative evaluation of different class imbalance-handling techniques and their influence on model performance.

4. An analysis of the relationship between fraud detection capability, false-positive predictions, and computational efficiency.

5. Identification of the strengths, weaknesses, and limitations of the evaluated machine learning algorithms.

6. A detailed experimental report documenting the methodology, configurations, results, observations, and conclusions.

7. Identification of potential research opportunities for improving traditional machine learning approaches to fraud detection.

## References

[1] Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. *IEEE Transactions on Neural Networks and Learning Systems, 29*(8), 3784–3797. https://doi.org/10.1109/TNNLS.2017.2736643

[2] Ileberi, E., Sun, Y., & Wang, Z. (2022). A machine learning based credit card fraud detection using the GA algorithm for feature selection. *Journal of Big Data, 9*, Article 24. https://doi.org/10.1186/s40537-022-00573-8

[3] Leevy, J. L., Hancock, J., & Khoshgoftaar, T. M. (2023). Comparative analysis of binary and one-class classification techniques for credit card fraud data. *Journal of Big Data, 10*, Article 118. https://doi.org/10.1186/s40537-023-00794-5

[4] Leevy, J. L., Hancock, J., Khoshgoftaar, T. M., & Abdollah Zadeh, A. (2023). Investigating the effectiveness of one-class and binary classification for fraud detection. *Journal of Big Data, 10*, Article 157. https://doi.org/10.1186/s40537-023-00825-1

[5] Lucas, Y., & Jurgovsky, J. (2020). Credit card fraud detection using machine learning: A survey. *arXiv*. https://doi.org/10.48550/arXiv.2010.06479

[6] Salekshahrezaee, Z., Leevy, J. L., & Khoshgoftaar, T. M. (2023). The effect of feature extraction and data sampling on credit card fraud detection. *Journal of Big Data, 10*, Article 6. https://doi.org/10.1186/s40537-023-00684-w