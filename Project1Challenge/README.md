[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/DBkn86PY)
# Fraud Detection Project

**Project Type:** Binary classification (fraud vs. normal)  
**Deliverables:** Completed notebook pushed to your **GitHub Classroom repo** + submit your **GitHub username** and the **final commit SHA** on **Canvas**.

---
## 1) What this project is (in plain English)

You’ll investigate suspicious **bank transactions** and build a simple **machine learning classifier** that flags **fraud**. The notebook you’ll complete (titled *“The Heist of Zach Walnock’s Bank Account”*) guides you through a detective‑style workflow:

- Peek into the dataset (what each column means)
- Clean and prepare the data
- Split into **train** and **test** sets
- Train a baseline model (e.g., **Logistic Regression** or **Decision Tree**)
- Evaluate with beginner‑friendly metrics
- Look at a **confusion matrix** and basic **ROC** ideas
- Write a short interpretation of what the model got right/wrong

---
## 2) Key ML concepts you’ll learn

### Binary Classification
You’re predicting one of two classes: **Fraud (1)** or **Not Fraud (0)**.

### Class Imbalance (why it matters)
Fraud is **rare**. If only 1% of transactions are fraudulent, a silly model that always predicts “Not Fraud” gets **99% accuracy**—but it’s useless. That’s why we use metrics beyond raw accuracy.

### Metrics you’ll report
- **Confusion Matrix** — 4 counts:
  - **TP**: predicted fraud & it was fraud
  - **FP**: predicted fraud but it wasn’t (a “false alarm”)
  - **TN**: predicted not-fraud & it wasn’t fraud
  - **FN**: predicted not-fraud but it was (a miss)
- **Precision** = TP / (TP + FP) — “Of the transactions I flagged, how many were actually fraud?” (Higher is better; fewer false alarms.)
- **Recall** = TP / (TP + FN) — “Of all actual frauds, how many did I catch?” (Higher is better; fewer misses.)
- **F1 Score** — harmonic mean of precision and recall (balances both).
- **ROC AUC** (optional in your notebook if provided) — summarizes the tradeoff across thresholds; closer to 1.0 is better.

> For fraud detection, **precision & recall** (and F1) are typically more important than plain accuracy.

---
## 3) What’s inside the notebook (high‑level map)

Your notebook’s section flow (names may be playful, but the tasks are standard):

1. **Dataset: What’s Inside? / Opening the Ledger** — Load the data and look at columns, examples, and class balance.
2. **Who’s Draining the Funds?** — Understand the target label (fraud vs. not).
3. **Cleaning the Books (Preprocessing)** — Handle types, basic cleaning, encodings.
4. **Splitting (Train/Test)** — Create a **hold‑out test set** you’ll only use for evaluation.
5. **Choose Your Weapon (Model)** — Start with **Logistic Regression** or a **Decision Tree** as a baseline.
6. **Confusion Matrices & Metrics** — Compute **precision**, **recall**, **F1**, and show a **confusion matrix** (and ROC curve if included).
7. **Interpretability & Error Analysis** — Briefly explain what the model is capturing and where it fails (look at FPs/FNs).  
8. **Final Model Check (Grading Stats)** — Print your final metrics cleanly for grading.

---
## 4) How to run it in Google Colab (recommended)

### Option A — Upload the notebook
1. Go to <https://colab.research.google.com/>.
2. Click **Upload** → select your `fraud_detection.ipynb` (or the provided notebook file).
3. **Runtime → Run all**. Read/follow the TODOs and comments.

### Option B — Open from your GitHub Classroom repo
1. Accept your GitHub Classroom assignment.
2. In Colab: **File → Open notebook → GitHub** tab.
3. Paste your repo URL → open the notebook → **Runtime → Run all**.

> If you’re missing packages, use a cell like `!pip install imbalanced-learn` (if the notebook uses imbalanced-learn/SMOTE) or `!pip install seaborn scikit-learn` as needed.

---
## 5) What you must produce (minimum checklist)

- ✅ The notebook **runs end-to-end** without errors.
- ✅ You trained **at least one model** (e.g., Logistic Regression or Decision Tree).
- ✅ You reported **precision**, **recall**, **F1** (and confusion matrix).  
  *(ROC AUC optional if the notebook includes it.)*
- ✅ You wrote a **short interpretation** (1–3 sentences) about:
  - Which mistakes are more common: **false alarms** (FP) or **misses** (FN)?
  - Why might that be a problem in fraud detection?
  - If you adjusted a threshold, what trade‑off did you see?

---
## 6) Submission instructions (how you get credit)

1. **Push your notebook to your GitHub Classroom repo**
   - In Colab: **File → Save a copy in GitHub** → pick your **Classroom repo** → add a clear message (e.g., “Final fraud model”).
   - Or use Git locally:
     ```bash
     git clone <your-classroom-repo-url>
     cd <repo>
     git add fraud_detection.ipynb
     git commit -m "Final fraud detection submission"
     git push origin main
     ```
   - Confirm the updated notebook appears in your repo on GitHub.

2. **Submit on Canvas**
   - Your **GitHub username** (e.g., `psu-nittany-lion`).
   - The **commit SHA** of your final submission:
     - Go to your repo → **Commits** → copy the **full SHA** (long hex string).

> **You must include BOTH your GitHub username and the exact commit SHA on Canvas to receive credit.**

---

## 7) Tips & common pitfalls

- **Don’t evaluate on training data.** Always compute metrics on **X_test, y_test** predictions.
- **Imbalance alert.** If accuracy seems “too good,” check class balance and focus on **precision/recall/F1**.
- **Thresholds matter.** With logistic regression, the default 0.5 threshold may not be ideal for catching rare fraud.
- **Feature leakage.** Avoid using any feature that directly encodes the label or future information.
- **Document decisions.** One markdown cell explaining your choices can boost clarity (and your score).

---
## 8) Quick metric formulas (for reference)

- **Precision = TP / (TP + FP)**  
- **Recall = TP / (TP + FN)**  
- **F1 = 2 * (Precision * Recall) / (Precision + Recall)**  

*(ROC AUC is computed for you by libraries; higher is better.)*

---
