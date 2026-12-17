# Project 1: Linear Regression for Student Performance

Mohammad built a multiple linear regression model that predicts a student's Performance Index from study habits and prior scores. This is the first project of the NAISS Machine Learning Bootcamp (Fall 2025).

Notebook: [`linear_regression.ipynb`](linear_regression.ipynb)

## Dataset

- Kaggle dataset `nikhil7280/student-performance-multiple-linear-regression` (`Student_Performance.csv`), downloaded in the notebook with `kagglehub`.
- 10,000 rows, 6 columns, no missing values.
- Features: Hours Studied, Previous Scores, Extracurricular Activities (Yes/No), Sleep Hours, Sample Question Papers Practiced.
- Target: Performance Index.

## Approach

1. Explored the data with `head()`, `info()`, `shape` and a per-column null percentage.
2. Reviewed a correlation heatmap of the numeric columns.
3. Encoded the categorical Extracurricular Activities column with `LabelEncoder`.
4. Split features and target, then made an 80/20 train/test split (`random_state=42`): 8,000 training rows and 2,000 test rows.
5. Trained scikit-learn `LinearRegression` and scored it with R² on both splits.
6. Built an actual-versus-predicted table for the test set and predicted the score for one example student.

## Results

From the notebook output:

| Metric | Value |
|---|---|
| Training R² | 0.9887 |
| Test R² | 0.9890 |
| Prediction for the example student (7 hours studied, previous score 99, extracurriculars yes, 9 hours sleep, 1 practice paper) | 91.82 |

The test R² is about the same as the training R², so there is no sign of overfitting.

**Tools:** Python, pandas, NumPy, scikit-learn (`LabelEncoder`, `train_test_split`, `LinearRegression`), matplotlib, seaborn, kagglehub.
