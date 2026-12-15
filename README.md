# Customer Churn Analysis & Prediction

An end-to-end Python/Jupyter Notebook project that explores customer churn, prepares customer data, trains classification models, compares class-imbalance strategies, and produces customer-level churn risk scores.

## 1. Project objective

Predict whether a customer is likely to churn (`Churn = 1`) or remain (`Churn = 0`), estimate churn probabilities, and help a retention team prioritize customers for follow-up.

The notebook covers:

- Data loading, validation, and quality checks
- Exploratory data analysis (EDA) and visualizations
- Missing-value handling and outlier assessment
- Feature engineering
- Stratified train/validation/test splitting
- Categorical encoding and model-specific preprocessing
- Comparison of class-imbalance handling methods
- Model evaluation and validation-based threshold selection
- Feature importance and customer risk segmentation
- Export of customer-level predictions and a model summary

## 2. Dataset

The notebook expects:

``customer_churn_dataset.csv`

This dataset contains 10000 customer records and the following 21 columns:

| Column | Description |
|---|---|
| `CustomerID` | Unique customer identifier; excluded from model features |
| `Gender` | Customer gender category |
| `Age` | Customer age |
| `SubscriptionType` | Basic, Standard, or Premium subscription |
| `MonthlySpend` | Monthly customer spend |
| `TotalWatchTime` | Total content watch time |
| `ComplaintCount` | Number of complaints |
| `DaysSinceLastLogin` | Days since the most recent login |
| `Churn` | Target: 1 = churned, 0 = retained |
| `AvgSessionDuration` | Average session duration |
| `NumDevicesUsed` | Number of devices used |
| `ContentPreferenceScore` | Content preference score |
| `ActiveDaysLastMonth` | Active days during the previous month |
| `BingeWatchRatio` | Binge-watching ratio |
| `SkippedContentCount` | Number of skipped content items |
| `DiscountReceived` | Discount indicator/value |
| `LoyaltyScore` | Customer loyalty score |
| `PlatformType` | Platform category |
| `AdInteractionCount` | Number of ad interactions |
| `ReferredFriendsCount` | Number of friends referred |
| `SocialMediaMentions` | Social media mentions |

The notebook checks the expected schema and target values. It excludes `CustomerID` from training because it is an identifier, not a behavioral predictor.

## 3. Models and experiment design

The notebook compares three classification algorithms:

1. Logistic Regression
2. Random Forest
3. XGBoost

It also compares two ways to encode `SubscriptionType`:

- **Ordinal encoding:** Basic < Standard < Premium
- **One-hot encoding:** represents each subscription category separately

`Gender` and `PlatformType` are one-hot encoded. Numeric features are median-imputed; Logistic Regression additionally uses `StandardScaler`. Tree-based models do not use feature scaling.

### Class-imbalance comparison

The notebook evaluates three training strategies:

| Strategy | What it does |
|---|---|
| Original (no resampling) | Uses the original training class distribution; baseline models use class weights or XGBoost `scale_pos_weight` |
| Random Oversampling | Randomly duplicates minority-class (churn) examples in the training data |
| Random Undersampling | Randomly removes majority-class (retained) examples from the training data |

This results in **18 experiments**:

`3 algorithms × 2 SubscriptionType encodings × 3 training strategies = 18 experiments`

### Stratified data splitting and leakage prevention

The notebook uses stratified splitting to preserve the target-class proportion in each partition:

- Training: 64%
- Validation: 16%
- Test: 20%

Resampling is applied only within the training pipeline. Validation and test partitions are not resampled and retain their natural class distribution. The validation set is used for model comparison and probability-threshold selection; the test set is held back for final evaluation.

## 4. Evaluation metrics

Models are compared using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (Average Precision)
- Confusion matrix
- ROC curve
- Precision-Recall curve

PR-AUC, recall, and precision are particularly useful to review when churn is the minority class. The notebook ranks validation experiments primarily by PR-AUC, with recall and F1-score as secondary considerations.

The probability threshold is selected using validation data (maximum F1 in the notebook), rather than assuming that 0.50 is always appropriate. The final selected model is evaluated on the untouched test set.

## 5. Feature engineering

The notebook derives the following additional features from the available customer data:

- `WatchTimePerActiveDay`
- `ComplaintsPerActiveDay`
- `EngagementScore`
- `InactivityFlag`
- `HighComplaintFlag`
- `LowEngagementFlag`

These are behavioral indicators intended to make engagement and service-friction patterns easier to model and interpret.

## 6. Project structure

Keep the notebook and dataset in the same working directory:

```text
customer-churn-prediction/
├── customer_churn_analysis_with_stratified_split_and_resampling.ipynb
├── synthetic_customer_churn_1000.csv
├── README.md
└── (generated output files)
```

The notebook reads ``customer_churn_dataset.csv` from the current working directory. If it is not found, it attempts to use a CSV file in that directory; otherwise, update `DATA_PATH` in the notebook.

## 7. Requirements and installation

Recommended: Python 3.10 or newer.

Install the main dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn xgboost imbalanced-learn jupyter notebook
```

Optional, if you plan to read or write Excel files:

```bash
python -m pip install openpyxl
```

`imbalanced-learn` provides the resampling pipeline, `RandomOverSampler`, and `RandomUnderSampler`. XGBoost is required for the XGBoost experiments.

## 8. Run the notebook

1. Place the notebook and ``customer_churn_dataset.csv` in the same folder.
2. Activate your virtual environment, if you use one.
3. Install the dependencies above.
4. Start Jupyter:

```bash
jupyter notebook
```

5. Open `Task 1 Customer Churn Analysis.ipynb`.
6. Run all cells from top to bottom.

If Jupyter is not installed in the active environment, install it using the commands in the Requirements section and verify that the environment is activated before launching it.

## 9. Generated outputs

After a successful run, the notebook creates:

| File | Description |
|---|---|
| `customer_churn_predictions.csv` | Customer-level churn probability, predicted class, and Low/Medium/High risk segment |
| `churn_model_summary.json` | Selected model, validation-selected threshold, test metrics, test-set size, and overall synthetic churn rate |

The notebook also displays EDA charts, model-comparison metrics, evaluation curves, a confusion matrix, permutation feature importance, and customer-segment summaries.

## 10. Interpretation and limitations

- This is a `customer_churn_dataset.csv` demonstration dataset. Model scores and patterns are illustrative only.
- Predictive associations do not prove that a feature causes churn.
- Accuracy alone can be misleading when churn classes are imbalanced.
- The selected threshold should be reconsidered using campaign capacity, intervention cost, and the relative cost of missed churners and false alarms.
- Before production use, validate on representative real data, review fairness and privacy requirements, assess probability calibration, monitor drift, and evaluate retention interventions with controlled experiments.

## 11. Git guidance

A `.gitignore` file can exclude local-only files such as virtual environments, Python cache, notebook checkpoints, logs, and generated model artifacts. Keep the notebook, source code, README, requirements file, and the synthetic CSV in Git if they are needed to reproduce the project.

Example commands:

```bash
git add README.md .gitignore *.ipynb customer_churn_dataset.csv
git commit -m "Document customer churn prediction project"
git push origin main
```
