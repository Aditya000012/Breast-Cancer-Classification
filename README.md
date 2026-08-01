# Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
The objective is to develop a machine learning model for a healthcare organization to predict whether a breast tumor is Malignant (M) or Benign (B) based on diagnostic measurements. This project employs a K-Nearest Neighbors (KNN) classification model to accurately classify these tumors.

## Dataset Link
[Breast Cancer Wisconsin Diagnostic Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

## Libraries Used
* **`pandas`**: For data manipulation and analysis.
* **`scikit-learn`**: For machine learning tasks (`train_test_split`, `StandardScaler`, `LabelEncoder`, `KNeighborsClassifier`, and performance metrics).
* **`matplotlib` & `seaborn`**: For data visualization and rendering the confusion matrix.

## Methodology

### Task 1: Data Understanding
* **Dataset Shape:** The dataset contains 569 patient records.
* **Features:** There are 8 numerical features used for prediction: `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, and `concave points_mean`.
* **Target Variable:** The `diagnosis` column serves as the target variable (Malignant or Benign).
* **Data Quality:** A preliminary check confirmed there are 0 missing values across all columns, ensuring the data is clean for preprocessing.

### Task 2 & 3: Data Preprocessing and Model Development
* Dropped the non-predictive `id` column.
* Encoded the categorical `diagnosis` column into binary integers (M = 1, B = 0). 
* Split the data into 80% training data and 20% testing data.
* Scaled the features using `StandardScaler` to ensure distance calculations in KNN are not biased by larger numerical ranges (e.g., `area_mean`).
* Trained the K-Nearest Neighbors classifier with an initial value of K=5.

## Results
The KNN model performed exceptionally well on the testing dataset (114 total test samples). The evaluation metrics are as follows:

* **Accuracy Score:** 96.49% 
* **Precision:** 97.56%
* **Recall:** 93.02%
* **F1-Score:** 95.24%

**Confusion Matrix Breakdown:**
* **True Negatives (TN):** 70 (Benign correctly identified)
* **True Positives (TP):** 40 (Malignant correctly identified)
* **False Positives (FP):** 1 (Benign incorrectly identified as Malignant)
* **False Negatives (FN):** 3 (Malignant incorrectly identified as Benign)

## Conclusion
Our KNN model effectively classifies breast tumors into benign and malignant classes. A key finding is that clinical numerical features, like mean radius and area, present highly separable mathematical boundaries. This allows the KNN model to achieve a 96.49% accuracy and a 93.02% recall—an outcome essential for minimizing missed cancer diagnoses (only 3 false negatives occurred in the test set).

Feature scaling is absolutely critical in KNN. Because KNN utilizes raw spatial distance calculations (like Euclidean distance) to find a point's nearest neighbors, features with larger numerical ranges (such as `area_mean`) would unfairly dominate the model over features with tiny decimal ranges (such as `smoothness_mean`). Standardizing the data ensures all features contribute equally to the diagnosis.

A notable limitation of the KNN algorithm is its computational inefficiency during active prediction. As a "lazy learner," it does not pre-build an internal statistical model; rather, it computes the exact distance between the new tumor and every single historic training point upon every request. This makes predictions highly resource-intensive on massive datasets.