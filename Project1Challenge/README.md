# Project 1 Challenge: Fraud Detection on 6.36 Million Transactions

Mohammad built a decision tree classifier that flags fraudulent bank transactions in a very imbalanced dataset. The bootcamp framed it as a story ("The Heist of Zach Walnock's Bank Account") and asked for a white-box model that a non-expert could trust.

Notebook: [`fraud_detection.ipynb`](fraud_detection.ipynb)

## Dataset

- `onlinefraud.csv`: a transaction log with columns `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`.
- 6,362,620 transactions, of which 8,213 are fraud (0.129%), per the notebook output.
- The CSV is not included in this repo because of its size. Place it next to the notebook to run it.

## Approach

1. Counted and plotted the class balance (fraud versus not fraud).
2. Dropped the account ID columns (`nameOrig`, `nameDest`), label-encoded the transaction `type`, and standardized the features with `StandardScaler`.
3. Made a stratified 80/20 train/test split: 5,090,096 training rows and 1,272,524 test rows.
4. Trained a `DecisionTreeClassifier` with `max_depth=5` and `class_weight='balanced'` so the rare fraud class is weighted up.
5. Evaluated with a classification report, a confusion matrix and an ROC curve.
6. Ranked feature importances, wrote plain-language rules, and wrote a short error analysis and final report.

## Results

From the notebook output, on the 1,272,524-transaction test set (1,643 fraud cases):

| Metric | Value |
|---|---|
| Accuracy | 0.9857 |
| Precision (fraud) | 0.0799 |
| Recall (fraud) | 0.9610 |
| F1 (fraud) | 0.1476 |
| ROC AUC | 0.9928 |

Confusion matrix: TP = 1,579, FP = 18,174, FN = 64, TN = 1,252,707.

The balanced tree catches 1,579 of the 1,643 fraud cases and misses 64. The trade-off is 18,174 false alarms, which is why precision is low. The top three features by importance were `newbalanceOrig` (0.414516), `oldbalanceOrg` (0.364205) and `amount` (0.116968).

**Tools:** Python, pandas, NumPy, scikit-learn (`DecisionTreeClassifier`, `LabelEncoder`, `StandardScaler`, `classification_report`, `confusion_matrix`, `roc_curve`, `roc_auc_score`), matplotlib.
