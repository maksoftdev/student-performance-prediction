# Students' Performance Prediction System

A supervised machine learning classification project built with Python and **scikit-learn** to predict whether a student will **Pass** or **Fail** based on academic history, personal background, and social environment.

---

## Project Overview
* **Dataset:** Portuguese Students' Performance Dataset (`student-por-clean.csv`), containing 33 initial attributes across academic, demographic, and lifestyle factors.
* **Target Engineering:** Converted the final grade (`G3`, scored 0–20) into a binary classification target (`Pass`):
  * **`1` (Pass):** Final grade `G3 >= 10`
  * **`0` (Fail):** Final grade `G3 < 10`
* **Preprocessing Pipeline:**
  * Cleaned missing records using `dropna()`.
  * Separated 32 predictor features into numerical and categorical columns.
  * Applied `OneHotEncoder(handle_unknown="ignore")` via `ColumnTransformer` after an 80/20 train-test split (`random_state=42`) to prevent data leakage.
* **Model Architecture:** `RandomForestClassifier(n_estimators=100, random_state=42)`

---

## Model Evaluation & Results
Evaluated on 130 unseen test records (115 Pass, 15 Fail):

* **Test Accuracy:** **~93.08%** (121 out of 130 correct predictions)

### Confusion Matrix Breakdown

| | Predicted: Fail (`0`) | Predicted: Pass (`1`) |
| :--- | :---: | :---: |
| **Actual: Fail (`0`)** | **9** (True Negatives) | **6** (False Positives) |
| **Actual: Pass (`1`)** | **3** (False Negatives) | **112** (True Positives) |

---

## Libraries Used
* `pandas` — Data loading, exploration, cleaning, and target creation
* `scikit-learn` — `train_test_split`, `ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`, and evaluation metrics (`accuracy_score`, `confusion_matrix`, `classification_report`)

---

## How to Run
1. Clone or download this repository.
2. Open `STUDENTS'S PERFORMANCE PREDICTION SYSTEM.ipynb` in **Google Colab** or **Jupyter Notebook**.
3. Ensure `student-por-clean.csv` is in your working directory (or update the `student_iq` file path in Cell 2).
4. Run all cells sequentially to preprocess the data, train the Random Forest model, and generate the classification report.
