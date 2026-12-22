# Credit Card Fraud Detection Project

Project Overview:

This project implements an end-to-end classification pipeline for credit card fraud detection. It addresses extreme class imbalance through stratified resampling and optimizes classification decision thresholds using Precision-Recall curves. The project architecture strictly decouples configuration parameters from python source code for experiment tracking and maintainability.

---

## 📁 Repository Structure

```text
.
├── main.py            # Preprocessing, feature engineering, and Stratified K-Fold CV logic
├── models.py          # Classifiers initialization (Logistic Regression, RF, XGBoost, LightGBM, CatBoost, Voting)
├── finalmodel.py      # CLI execution entry-point using argparse
├── json.json          # JSON configuration file for hyperparameters and CV parameters
|__  sampling_data      #to take a  sample from the  full data
├── requirements.txt    # Project dependencies
├── .gitignore         # File to exclude datasets and untracked files
└── README.md          # Complete project documentation
Features & Technical Highlights
Data Preprocessing & Feature Engineering:
Log transformation on transaction amounts (np.log1p) to mitigate extreme right-skewness.
Time-based feature extraction (hour and Is_Night indicators derived from transaction timestamps).
Selective feature scaling using ColumnTransformer and StandardScaler.
Handling Class Imbalance:
Resampling using RandomOverSampler within imbalanced-learn pipelines inside cross-validation folds to prevent data leakage.
Dynamic Decision Thresholding:
Evaluates models using Stratified K-Fold cross-validation (cross_val_predict) and computes optimal decision thresholds via Precision-Recall Curves to maximize F1-Score instead of using the static 0.5 probability cutoff.
Decoupled Architecture:
Hyperparameters and cross-validation configurations are managed externally through json.json
Models Implemented
Logistic Regression,Random Forest Classifier,XGBoost Classifier,LightGBM Classifier,CatBoost Classifier,Soft Voting Classifier
```

Note: The full dataset is not included in this repository. The provided train_sample.csv and test_sample.csv files are smaller samples generated via sampling_data.py so anyone can run and test the code easily. Any evaluation scores shown on the sample reflect performance on that subset rather than the full dataset.

scores (all data):
f1_score by LogisticRegression model = 0.79
f1_score by RandomForestClassifier model = 0.82
f1_score by XGBClassifier model = 0.81
f1_score by LGBMClassifier model = 0.81
f1_score by CatBoostClassifier model = 0.80
f1_score by VotingClassifier model = 0.82
