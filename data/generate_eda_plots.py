"""
Generates publication-quality figures for EDA, Feature Selection, and System Architecture.
Saved into data/plots/ for embedding into Report (PDF), Presentation (PPTX), and Notebook.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import confusion_matrix
import joblib

def generate_all_plots():
    data_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(data_dir)
    data_path = os.path.join(data_dir, "credit_risk_dataset.csv")
    plots_dir = os.path.join(data_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = pd.read_csv(data_path)

    # Style configuration
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#cbd5e1'
    plt.rcParams['axes.linewidth'] = 0.8

    # ----------------------------------------------------
    # Figure 1: Target Variable Class Distribution
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    counts = df['loan_status'].value_counts()
    labels = ['Approved (0)\nLow Risk', 'Default / Rejected (1)\nHigh Risk']
    colors = ['#10b981', '#ef4444']
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor='#334155')
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 40, f"{h:,} ({h/len(df):.1%})",
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title("Credit Approval Target Distribution (N = 3,250)", fontsize=12, fontweight='bold', pad=12)
    ax.set_ylabel("Number of Applicants", fontsize=10)
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "class_balance.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 2: Multicollinearity & Correlation Heatmap
    # ----------------------------------------------------
    num_cols = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 
                'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length', 'loan_status']
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
    cax = ax.matshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(cax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(num_cols)))
    ax.set_yticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=45, ha='left', fontsize=8, fontweight='medium')
    ax.set_yticklabels(num_cols, fontsize=8, fontweight='medium')
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            val = corr.iloc[i, j]
            color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8, fontweight='bold')
    ax.set_title("Feature Correlation Matrix & Multicollinearity Audit", fontsize=12, fontweight='bold', pad=25)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "correlation_matrix.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 3: Debt-to-Income (DTI) vs Default Risk
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    dti_approved = df[df['loan_status'] == 0]['loan_percent_income']
    dti_default = df[df['loan_status'] == 1]['loan_percent_income']
    ax.hist(dti_approved, bins=30, alpha=0.6, color='#10b981', label='Approved (0)', density=True, edgecolor='none')
    ax.hist(dti_default, bins=30, alpha=0.6, color='#ef4444', label='Default / Rejected (1)', density=True, edgecolor='none')
    ax.axvline(0.35, color='#b91c1c', linestyle='--', linewidth=1.5, label='High Risk Cutoff (>0.35)')
    ax.set_title("Density Distribution of Debt-to-Income (loan_percent_income)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Debt-to-Income Ratio (Loan Amount / Annual Income)", fontsize=9)
    ax.set_ylabel("Probability Density", fontsize=9)
    ax.legend(frameon=True, facecolor='white', edgecolor='#e2e8f0')
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "dti_distribution.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 4: Default Rate by Loan Grade
    # ----------------------------------------------------
    grade_order = ['A', 'B', 'C', 'D', 'E', 'F']
    grade_rates = df.groupby('loan_grade')['loan_status'].mean().reindex(grade_order) * 100
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=300)
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(grade_order)))
    bars = ax.bar(grade_order, grade_rates.values, color=colors, edgecolor='#334155', width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%",
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_title("Default Rate (%) by Underwriting Credit Grade", fontsize=11, fontweight='bold', pad=10)
    ax.set_ylabel("Default Probability (%)", fontsize=9)
    ax.set_xlabel("Assigned Credit Grade (A = Prime, F = Subprime)", fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "grade_default_rate.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 5: Feature Importance (Embedded - GBDT / RF)
    # ----------------------------------------------------
    model_path = os.path.join(base_dir, "model", "model.joblib")
    pipeline = joblib.load(model_path)
    clf = pipeline.named_steps['classifier']
    preprocessor = pipeline.named_steps['preprocessor']

    feature_names = preprocessor.get_feature_names_out()
    importances = clf.feature_importances_
    sorted_idx = np.argsort(importances)[-12:]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    clean_names = [feature_names[i].replace('num__', '').replace('cat__', '') for i in sorted_idx]
    ax.barh(clean_names, importances[sorted_idx], color='#0284c7', edgecolor='#0369a1', height=0.6)
    ax.set_title("Top Feature Importances (Gradient Boosting Classifier)", fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel("Relative Importance (Mean Decrease in Impurity)", fontsize=9)
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "feature_importance.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 6: Feature Selection Comparison: Filter vs Embedded
    # ----------------------------------------------------
    X_num = df[num_cols[:-1]]
    y = df['loan_status']
    mi_scores = mutual_info_classif(X_num, y, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_num, y)
    rf_imp = rf.feature_importances_

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    ax1.barh(num_cols[:-1], mi_scores, color='#8b5cf6', edgecolor='#6d28d9', height=0.55)
    ax1.set_title("Filter Method: Mutual Information Scores", fontsize=10, fontweight='bold')
    ax1.set_xlabel("Mutual Information with Target", fontsize=8.5)
    ax1.grid(axis='x', linestyle='--', alpha=0.5)

    ax2.barh(num_cols[:-1], rf_imp, color='#0284c7', edgecolor='#0369a1', height=0.55)
    ax2.set_title("Embedded Method: Random Forest Gini Importance", fontsize=10, fontweight='bold')
    ax2.set_xlabel("Feature Importance Score", fontsize=8.5)
    ax2.grid(axis='x', linestyle='--', alpha=0.5)

    plt.suptitle("Feature Selection Paradigms Comparison (Answering Instructor Feedback)", fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "feature_selection_comparison.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 7: Confusion Matrix (Best Model)
    # ----------------------------------------------------
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=['loan_status'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
    cax = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Approved (0)', 'Reject (1)'], fontsize=9, fontweight='medium')
    ax.set_yticklabels(['Approved (0)', 'Reject (1)'], fontsize=9, fontweight='medium')
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight='bold', labelpad=8)
    ax.set_ylabel("True Ground Truth", fontsize=10, fontweight='bold', labelpad=8)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max()/2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=14, fontweight='bold')
    ax.set_title("Confusion Matrix (Gradient Boosting Model)", fontsize=11, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confusion_matrix_best_model.png"))
    plt.close()

    # ----------------------------------------------------
    # Figure 8: End-to-End MLOps System Architecture Diagram
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=300)
    ax.axis('off')

    stages = [
        ("Data Pipeline\n(CSV / 3,250 rows)", "#f8fafc", "#3b82f6"),
        ("Model Training\n& Feature Sel.", "#f8fafc", "#8b5cf6"),
        ("MLflow Tracking\n(SQLite backend)", "#f8fafc", "#06b6d4"),
        ("Serialized Model\n(model.joblib)", "#f8fafc", "#10b981"),
        ("FastAPI Service\n(Pydantic Schema)", "#f8fafc", "#f59e0b"),
        ("Lean Docker\n(python:3.11-slim)", "#f8fafc", "#ec4899"),
        ("CI / CD Pipeline\n(GitHub Actions)", "#f8fafc", "#6366f1")
    ]

    n = len(stages)
    box_w, box_h = 0.11, 0.55
    y_center = 0.5

    for i, (text, facecol, edgecol) in enumerate(stages):
        x = 0.05 + i * (box_w + 0.025)
        rect = plt.Rectangle((x, y_center - box_h/2), box_w, box_h,
                             facecolor=facecol, edgecolor=edgecol, linewidth=2,
                             transform=ax.transAxes, clip_on=False)
        ax.add_patch(rect)
        ax.text(x + box_w/2, y_center, text, transform=ax.transAxes,
                ha='center', va='center', fontsize=7.5, fontweight='bold', color='#1e293b')
        if i < n - 1:
            ax.annotate("", xy=(x + box_w + 0.023, y_center), xytext=(x + box_w + 0.002, y_center),
                        xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#64748b", lw=2, mutation_scale=12))

    ax.set_title("CSL236 End-to-End Production ML System Architecture", fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "system_architecture.png"))
    plt.close()

    print(f"[OK] All 8 publication-grade plots generated inside: {plots_dir}")

if __name__ == "__main__":
    generate_all_plots()
