# Literature Review

## 1. Introduction

This literature review examines selected research on traditional machine learning approaches for credit card fraud detection. It focuses on class imbalance, classification algorithms, data-sampling techniques, model evaluation, and challenges associated with changing transaction patterns. The reviewed studies provide the foundation for selecting algorithms and designing our experiments.

## 2. Review of Selected Research Papers

### Paper 1: Dal Pozzolo et al. (2018)

**Title:** Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy.

**Objective:** To investigate credit card fraud detection under realistic operating conditions, considering class imbalance, concept drift, and delayed availability of transaction labels.

**Methodology:** The authors proposed a learning strategy that combines information from investigator feedback and delayed transaction labels to improve fraud detection.

**Dataset:** Two real-world transaction datasets containing more than 75 million transactions collected over approximately three years.

**Key Findings:** The study demonstrated that class imbalance and concept drift significantly affect fraud detection. It also highlighted the importance of considering investigator capacity and the practical value of fraud alerts when evaluating models.

**Relevance to Our Study:** This paper establishes the importance of realistic evaluation, class imbalance, and changing transaction patterns in fraud detection.

### Paper 2: Salekshahrezaee et al. (2023)

**Title:** The Effect of Feature Extraction and Data Sampling on Credit Card Fraud Detection.

**Objective:** To investigate how feature extraction and data-sampling techniques influence fraud detection performance.

**Algorithms:** Random Forest, CatBoost, LightGBM, and XGBoost.

**Techniques:** Random Undersampling, SMOTE, SMOTE-Tomek, Principal Component Analysis, and Convolutional Autoencoder-based feature extraction.

**Key Findings:** The study found that combining Random Undersampling with Convolutional Autoencoder feature extraction produced strong results. The authors also showed that the effectiveness of sampling techniques depends on the experimental configuration.

**Relevance to Our Study:** This paper provides a foundation for investigating tree-based ensemble algorithms and the impact of different class-imbalance handling techniques.

### Paper 3: Wijaya et al. (2024)

**Title:** Comparative Analysis of Machine Learning Algorithms and Data Balancing Techniques for Credit Card Fraud Detection.

**Objective:** To compare machine learning algorithms and data-balancing techniques for highly imbalanced credit card transaction data.

**Algorithms:** Logistic Regression, Decision Tree, Random Forest, and XGBoost.

**Techniques:** SMOTE, ADASYN, Random Oversampling, Random Undersampling, and hybrid balancing methods.

**Key Findings:** Random Oversampling combined with XGBoost achieved the highest F1-score among the evaluated configurations, with a reported F1-score of 92.43%.

**Relevance to Our Study:** This research is closely related to our planned experiments and provides a useful reference for comparing classifiers and imbalance-handling methods.

### Paper 4: Gupta et al. (2023)

**Title:** Unbalanced Credit Card Fraud Detection Data: A Machine Learning-Oriented Comparative Study of Balancing Techniques.

**Objective:** To investigate machine learning classification and data-balancing approaches for credit card fraud detection.

**Methodology:** The researchers compared multiple classification algorithms and sampling techniques using imbalanced credit card transaction data.

**Key Findings:** XGBoost achieved strong results on the original imbalanced data. Random Oversampling further improved its reported performance, demonstrating the potential impact of balancing techniques.

**Relevance to Our Study:** This paper provides additional evidence that sampling strategies can influence fraud detection performance and should be evaluated systematically.

## 3. Initial Research Observations

The reviewed studies highlight several important considerations:

- Random Forest and gradient boosting algorithms are frequently investigated for credit card fraud detection.
- Severe class imbalance can reduce the ability of classifiers to identify fraudulent transactions.
- Sampling techniques can influence model performance, but no single technique should be assumed to work best with every algorithm.
- Accuracy alone is insufficient for evaluating fraud detection models.
- Precision, Recall, F1-score, PR-AUC, and false-positive analysis provide useful evaluation perspectives.
- Realistic evaluation should consider data leakage and changes in transaction patterns.

## 4. Research Direction

Based on the reviewed literature, this case study will compare traditional machine learning algorithms for credit card fraud detection under severe class imbalance.

The experiments will initially establish baseline performance using the original imbalanced dataset. Different imbalance-handling techniques will then be evaluated to investigate their influence on fraud detection performance.

To ensure reliable comparisons, sampling techniques will be applied only to training data. Evaluation will use an untouched test set, with particular attention to precision, recall, F1-score, PR-AUC, false positives, and false negatives.

The experimental findings will be compared with published research to identify similarities, differences, limitations, and potential opportunities for further investigation.

## References

1. Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. *IEEE Transactions on Neural Networks and Learning Systems, 29*(8), 3784–3797. https://doi.org/10.1109/TNNLS.2017.2736643

2. Salekshahrezaee, Z., Leevy, J. L., & Khoshgoftaar, T. M. (2023). The effect of feature extraction and data sampling on credit card fraud detection. *Journal of Big Data, 10*, Article 6. https://doi.org/10.1186/s40537-023-00684-w

3. Wijaya, M. G., Pinaringgi, M. F., Zakiyyah, A. Y., & Meiliana. (2024). Comparative analysis of machine learning algorithms and data balancing techniques for credit card fraud detection. *Procedia Computer Science, 245*, 677–688. https://doi.org/10.1016/j.procs.2024.10.294

4. Gupta, P., Varshney, A., Khan, M. R., Ahmed, R., Shuaib, M., & Alam, S. (2023). Unbalanced credit card fraud detection data: A machine learning-oriented comparative study of balancing techniques. *Procedia Computer Science, 218*, 2575–2584. https://doi.org/10.1016/j.procs.2023.01.231