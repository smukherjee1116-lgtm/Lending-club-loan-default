# 🏦 Lending Club Loan Default Prediction

A machine learning project to predict whether a borrower will default on a loan using historical data from Lending Club.

---

## 📌 Problem Statement

Financial institutions face significant risk when borrowers fail to repay loans. This project builds a classification model to identify high-risk borrowers early — helping lenders make better credit decisions and reduce financial losses.

**Target Variable — `loan_status`:**
- `0` → Fully Paid
- `1` → Charged Off (Default)

---

## 📂 Dataset

- **Source:** [Lending Club Loan Dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Size:** ~396,000 loan records, 27 features
- **Key features:** loan amount, interest rate, annual income, debt-to-income ratio, revolving utilisation, employment length, credit history

> ⚠️ The dataset is not included in this repository. Download it from Kaggle and place it in the project root as `lending_club_loan_two.csv`.

---

## 🔍 Project Workflow

1. **Exploratory Data Analysis (EDA)**
   - Class distribution analysis (imbalanced: ~80% Fully Paid, ~20% Charged Off)
   - Boxplots for loan amount, interest rate, and annual income by loan status
   - Correlation heatmaps

2. **Feature Engineering**
   - Cleaned `emp_length` column (text → numeric)
   - Created `loan_income_ratio` feature
   - Built a composite `risk_score` from interest rate, DTI, and revolving utilisation
   - Assigned `risk_tier` labels: Low / Medium / High Risk

3. **Stress Testing**
   - Simulated economic downturn: +10% DTI, +10% revolving utilisation, −5% annual income
   - Compared risk tier shifts under stress vs normal conditions

4. **Preprocessing**
   - Handled missing values (median imputation)
   - Removed infinite values
   - Label encoded target variable
   - Scaled features using `StandardScaler`

5. **Model Training**
   - Logistic Regression (baseline)
   - Random Forest Classifier

6. **Threshold Optimisation**
   - Evaluated precision, recall, and F1-score across thresholds (0.1–0.7)
   - Selected threshold = 0.4 for the final model

7. **Model Explainability**
   - SHAP values for feature importance
   - Feature importance bar chart from Random Forest

---

## 📊 Results

| Model               | ROC-AUC |
|---------------------|---------|
| Logistic Regression | ~0.61   |
| Random Forest       | ~0.70   |

**Top Predictive Features:**
- Interest rate (`int_rate`)
- Debt-to-income ratio (`dti`)
- Revolving utilisation (`revol_util`)
- Loan amount (`loan_amnt`)
- Annual income (`annual_inc`)

---

## 🛠️ Tech Stack

- Python 3
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- SHAP

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-username/lending-club-loan-default.git
cd lending-club-loan-default

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset
# Download from Kaggle and place as: lending_club_loan_two.csv

# 4. Run the notebook
jupyter notebook lending_club_loan.ipynb
```

---

## 🔮 Future Improvements

- Handle class imbalance with SMOTE or class weights
- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Try XGBoost or LightGBM for better performance
- Build an interactive risk scoring dashboard

---

## 📬 Connect

Feel free to reach out or check out the full notebook on [Kaggle](https://www.kaggle.com/).
