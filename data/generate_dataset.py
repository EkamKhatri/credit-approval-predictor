"""
Script to generate the Credit Risk & Loan Approval Dataset for CSL236 ML System.
This dataset models realistic credit risk and loan approval dynamics based on standard
credit scoring conventions (analogous to the Kaggle/LendingClub benchmark).
Contains 3,250 rows and 11 input features + 1 target variable (loan_status).
"""

import numpy as np
import pandas as pd
import os

def generate_credit_dataset(n_samples=3250, random_state=42):
    np.random.seed(random_state)
    
    # 1. Demographics: Age (20 to 70)
    age = np.random.gamma(shape=9, scale=3.2, size=n_samples).astype(int)
    age = np.clip(age, 20, 70)
    
    # 2. Credit History Length (strongly correlated with age, roughly age - 19)
    cred_hist = np.clip(age - np.random.randint(18, 23, size=n_samples), 1, 30)
    
    # 3. Annual Income (Log-normal distribution: $15,000 to $250,000)
    income_base = np.random.lognormal(mean=10.9, sigma=0.55, size=n_samples)
    income = np.clip(np.round(income_base, -2), 15000, 250000)
    
    # 4. Employment Length in years (clipped to age - 18)
    emp_length_raw = np.random.exponential(scale=5.0, size=n_samples)
    emp_length = np.clip(np.round(emp_length_raw, 1), 0.0, (age - 18).astype(float))
    
    # 5. Home Ownership
    home_ownership_choices = ['RENT', 'MORTGAGE', 'OWN', 'OTHER']
    home_ownership_probs = [0.50, 0.40, 0.09, 0.01]
    home_ownership = np.random.choice(home_ownership_choices, size=n_samples, p=home_ownership_probs)
    
    # 6. Loan Intent
    intent_choices = ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION']
    intent_probs = [0.22, 0.19, 0.18, 0.17, 0.12, 0.12]
    loan_intent = np.random.choice(intent_choices, size=n_samples, p=intent_probs)
    
    # 7. Requested Loan Amount ($1,000 to $35,000)
    loan_amnt_raw = np.random.gamma(shape=3.5, scale=2800, size=n_samples)
    loan_amnt = np.clip(np.round(loan_amnt_raw, -2), 1000, 35000)
    
    # 8. Debt-to-income: loan_percent_income = loan_amnt / income
    loan_percent_income = np.round(loan_amnt / income, 2)
    # Clip any extreme ratios
    loan_percent_income = np.clip(loan_percent_income, 0.01, 0.75)
    
    # 9. Loan Grade: A (lowest risk) to F (highest risk)
    grade_choices = ['A', 'B', 'C', 'D', 'E', 'F']
    # Higher loan_percent_income shifts grade towards worse
    grade_logits = np.zeros((n_samples, 6))
    grade_logits[:, 0] = 2.0 - 4.0 * loan_percent_income
    grade_logits[:, 1] = 1.8 - 2.5 * loan_percent_income
    grade_logits[:, 2] = 1.2 - 0.5 * loan_percent_income
    grade_logits[:, 3] = 0.5 + 2.0 * loan_percent_income
    grade_logits[:, 4] = -0.5 + 3.0 * loan_percent_income
    grade_logits[:, 5] = -1.5 + 4.0 * loan_percent_income
    
    exp_logits = np.exp(grade_logits - np.max(grade_logits, axis=1, keepdims=True))
    grade_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    loan_grade = np.array([np.random.choice(grade_choices, p=grade_probs[i]) for i in range(n_samples)])
    
    # 10. Interest Rate (%): driven by grade
    grade_rate_map = {
        'A': (7.0, 1.2),
        'B': (10.5, 1.5),
        'C': (13.0, 1.6),
        'D': (15.5, 1.8),
        'E': (18.0, 2.0),
        'F': (20.5, 2.2)
    }
    loan_int_rate = np.zeros(n_samples)
    for i, g in enumerate(loan_grade):
        mu, sig = grade_rate_map[g]
        loan_int_rate[i] = np.clip(np.round(np.random.normal(mu, sig), 2), 4.5, 25.0)
        
    # 11. Historical Default on file (Y/N)
    # Higher for lower grades and higher loan_percent_income
    default_prob_file = np.clip(0.08 + 0.05 * (np.array([ord(g) - ord('A') for g in loan_grade])) + 0.15 * loan_percent_income, 0.02, 0.60)
    cb_default = np.where(np.random.rand(n_samples) < default_prob_file, 'Y', 'N')
    
    # 12. Ground Truth Target: loan_status (0 = Approved / Low Risk, 1 = Default / High Risk)
    # Log-odds equation grounded in credit risk dynamics
    z = (
        -2.5
        + 5.8 * loan_percent_income
        + 0.14 * (loan_int_rate - 11.0)
        + 0.95 * (cb_default == 'Y').astype(float)
        + 0.35 * (home_ownership == 'RENT').astype(float)
        - 0.45 * (home_ownership == 'OWN').astype(float)
        - 0.05 * emp_length
        - 0.000006 * (income - 50000)
        + 0.45 * (loan_grade == 'D').astype(float)
        + 0.95 * (loan_grade == 'E').astype(float)
        + 1.60 * (loan_grade == 'F').astype(float)
        + np.random.normal(0, 0.40, size=n_samples)
    )
    p_default = 1.0 / (1.0 + np.exp(-z))
    loan_status = (p_default >= 0.50).astype(int)
    
    df = pd.DataFrame({
        'person_age': age,
        'person_income': income,
        'person_home_ownership': home_ownership,
        'person_emp_length': emp_length,
        'loan_intent': loan_intent,
        'loan_grade': loan_grade,
        'loan_amnt': loan_amnt,
        'loan_int_rate': loan_int_rate,
        'loan_percent_income': loan_percent_income,
        'cb_person_default_on_file': cb_default,
        'cb_person_cred_hist_length': cred_hist,
        'loan_status': loan_status
    })
    
    return df

if __name__ == '__main__':
    data_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(data_dir, 'credit_risk_dataset.csv')
    df = generate_credit_dataset(n_samples=3250, random_state=42)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created at: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Class Distribution (loan_status):\n{df['loan_status'].value_counts(normalize=True).round(3)}")
    print(f"Sample preview:\n{df.head(3)}")
