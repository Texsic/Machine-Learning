[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/i7dyLg0s)
# Linear Regression Project: Student Performance Prediction

---

## 1) What this project is about

You’ll build a simple **machine learning** model, called **linear regression**, to predict a student’s **Performance Index** from features like hours studied, prior score, sleep, extracurriculars, and practice exams.

You’ll use a provided notebook (`student_performance_linear_regression_project.ipynb`) that walks you through:
- Loading a dataset
- Exploring and cleaning data
- Training a linear regression model
- Evaluating how good the model is
- Making predictions (including a single “example student”)

By the end, you’ll understand what linear regression does, how to interpret basic metrics, and how to run an ML workflow in a notebook.

---

## 2) What is Linear Regression (in plain English)

**Linear regression** tries to draw a straight-line relationship between inputs (features) and an output (target).  
- **Univariate (simple) linear regression:** 1 input → 1 output  
  - Example: `Performance ≈ a * HoursStudied + b`
- **Multiple linear regression:** many inputs → 1 output  
  - Example:  
    ```
    Performance ≈ a1*HoursStudied
                 + a2*PreviousScore
                 + a3*Extracurriculars
                 + a4*SleepHours
                 + a5*PracticeExams
                 + b
    ```
  Each **coefficient** (a1, a2, …) shows how much that feature “pushes” the prediction up or down, all else equal. The **intercept** (b) is the baseline when features are zero (context-dependent).

### Why it’s useful
- It’s simple, fast, and surprisingly effective in many settings.
- It gives **interpretable** coefficients that tell you which factors matter and how.

### Assumptions (intuition first)
- **Linearity:** The relationship is *roughly* linear.
- **Independence of errors:** Prediction errors don’t systematically depend on each other.
- **Homoskedasticity:** Error spread is fairly constant across the range of predictions.
- **Low multicollinearity:** Features aren’t just copies of each other.
> Don’t worry if these sound abstract—we’ll mainly learn by doing.

---

## 3) The dataset (what you’ll see)

This project uses a small “student performance” dataset with columns like:
- `Hours Studied`
- `Previous Scores`
- `Extracurricular Activities` (Yes/No)
- `Sleep Hours`
- `Practice Exams`
- `Performance Index` (the thing we want to predict)

You’ll convert the categorical `Extracurricular Activities` into numbers (0/1), split the data into **train** and **test** sets, train the model, then evaluate it.

---

## 4) Project files

- **`student_performance_linear_regression_project.ipynb`** (the notebook you’ll complete)
- **This README (`README.md`)**: instructions + context

---

## 5) How to open and run in **Google Colab** (recommended)

### Upload the notebook file directly
1. Download the notebook from Canvas
2. Go to <https://colab.research.google.com/>.
3. Click **Upload** → select `student_performance_linear_regression_project.ipynb`.
4. First cell won’t install anything, but you **may** need `kagglehub`. If the dataset cell errors, run:
   ```python
   !pip -q install kagglehub
   ```
5. Click **Runtime → Run all**. Follow the TODOs in the notebook.


### If Kaggle download fails
The dataset is already loaded in the code for you. However, in the case that kaggle fails to download the dataset:
- Manually upload the CSV:
  1. In Colab, left sidebar **Files** → **Upload** your CSV.
  2. Replace the loading code with:
     ```python
     import pandas as pd
     data = pd.read_csv('/content/your_file.csv')
     ```
- Then continue with the rest of the notebook as-is.

---

## 6) How we’ll grade (submission criteria)

To receive credit:

1. **Complete the notebook**  
   - Fill in all the `# Your code here:` cells.
   - The notebook should **run end-to-end** without errors.
   - It should produce:
     - A correlation heatmap
     - Printed metrics, like r2, rmse, and rae. For the sake of the project, we will focus on r2 for grading. If it is high enough, above 90, you will get credit! 
     - A single prediction value for the example student

2. **Push your work to your GitHub Classroom repo**
   - If working in Colab:
     - **File → Save a copy in GitHub** → choose your **Classroom repo** → commit message like “Completed project.”
     - Or download the `.ipynb` and use Git locally:
       ```bash
       git clone <your-classroom-repo-url>
       cd <repo>
       # add notebook into the repo folder if needed
       git add student_performance_linear_regression_project.ipynb
       git commit -m "Completed project"
       git push origin main
       ```
   - Verify your notebook is visible in your repo on GitHub.
   - If the above fails, manually uploading to GitHub totally works!

3. **Submit on Canvas**
   - Post your **GitHub username** (e.g., `octocat`).
   - Post your **commit SHA** (a long hex string like `3f5c2a9...`).  
     - How to find it: open your repo on GitHub → **Commits** → copy the **full SHA** of your final submission commit.

> Your Canvas submission must include **both** your GitHub username and the **exact commit SHA** to get credit.

---


## 7) Tips & common pitfalls

- **Run All:** Use **Runtime → Run all** after edits to ensure the notebook still works start-to-finish.
- **Install errors:** If `kagglehub` is missing, run `!pip -q install kagglehub` in a cell.
- **CSV not found:** If the download fails, upload the CSV manually and adjust the `pd.read_csv` path.
- **Colab timeouts:** If a session times out, reopen the notebook and re-run the cells (data loading is quick for this project).
- **R² ≠ Accuracy:** R² is not classification accuracy; it’s variance explained. For regression, this is normal.

---


## 8) Group Work

You all are free to work in groups, around 2-3 people! Just please submit a copy of your code anyway, it just helps us keep track of who submitted what work. 

---

## 9) Need help?

- Re-read the comments in the notebook cells.
- Check Colab console output for error messages—often they tell you exactly what’s missing.
- Reach out to us!

Good luck—and have fun building your first regression model! 🎓
