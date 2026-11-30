"""
CSL236 End-Term Project: Credit Approval Prediction
Training Script with MLflow Experiment Tracking (SQLite Backend)
Authors: Srishti Sarkar (24csu351), Ekam Khatri (24csu335), Akshit Sharma (24csu363)
The NorthCap University
"""

import os
import sys
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
import mlflow
import mlflow.sklearn

def parse_args():
    parser = argparse.ArgumentParser(description="Train credit risk approval classification models.")
    parser.add_argument("--algorithm", type=str, default="random_forest",
                        choices=["random_forest", "gradient_boosting", "logistic_regression"],
                        help="ML algorithm to train.")
    parser.add_argument("--n_estimators", type=int, default=100,
                        help="Number of trees (for RF/GBDT).")
    parser.add_argument("--max_depth", type=int, default=6,
                        help="Maximum tree depth.")
    parser.add_argument("--learning_rate", type=float, default=0.1,
                        help="Learning rate for Gradient Boosting.")
    parser.add_argument("--min_samples_split", type=int, default=5,
                        help="Minimum samples required to split an internal node.")
    parser.add_argument("--C", type=float, default=1.0,
                        help="Inverse regularization strength for Logistic Regression.")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to training CSV file.")
    parser.add_argument("--output_model", type=str, default=None,
                        help="Path to save serialized model.")
    return parser.parse_args()

def load_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run data/generate_dataset.py first.")
    df = pd.read_csv(data_path)
    return df

def build_pipeline(algorithm: str, params: dict):
    # Selected features based on EDA & Feature Selection analysis:
    # cb_person_cred_hist_length is omitted due to extreme multicollinearity with person_age (r > 0.85)
    numeric_features = [
        'person_age',
        'person_income',
        'person_emp_length',
        'loan_amnt',
        'loan_int_rate',
        'loan_percent_income'
    ]
    categorical_features = [
        'person_home_ownership',
        'loan_intent',
        'loan_grade',
        'cb_person_default_on_file'
    ]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    if algorithm == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            class_weight="balanced",
            random_state=42
        )
    elif algorithm == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=42
        )
    elif algorithm == "logistic_regression":
        clf = LogisticRegression(
            C=params["C"],
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])

    return pipeline, numeric_features, categorical_features

def main():
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = args.data_path or os.path.join(base_dir, "data", "credit_risk_dataset.csv")
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    output_model_path = args.output_model or os.path.join(model_dir, "model.joblib")

    print("=" * 65)
    print("CSL236 ML Pipeline Training & MLflow Experiment Tracking")
    print(f"Algorithm: {args.algorithm}")
    print(f"Data Path: {data_path}")
    print("=" * 65)

    df = load_data(data_path)
    X = df.drop(columns=['loan_status'])
    y = df['loan_status']

    # Stratified Train/Test split (80:20) strictly BEFORE preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "min_samples_split": args.min_samples_split,
        "C": args.C
    }

    pipeline, num_cols, cat_cols = build_pipeline(args.algorithm, params)

    # Configure MLflow with SQLite backend as required by guidelines
    sqlite_db_path = os.path.join(base_dir, "mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{sqlite_db_path}")
    experiment_name = "CreditApprovalPrediction"
    mlflow.set_experiment(experiment_name)

    run_name = f"{args.algorithm}_trees{args.n_estimators}_depth{args.max_depth}" if args.algorithm != "logistic_regression" else f"logreg_C{args.C}"

    with mlflow.start_run(run_name=run_name):
        # 1. Log Hyperparameters & Metadata
        mlflow.log_param("algorithm", args.algorithm)
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        for k, v in params.items():
            mlflow.log_param(k, v)

        # 2. Fit pipeline on training data
        pipeline.fit(X_train, y_train)

        # 3. Predict & Evaluate
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)
        y_test_proba = pipeline.predict_proba(X_test)[:, 1]

        train_acc = float(accuracy_score(y_train, y_train_pred))
        test_acc = float(accuracy_score(y_test, y_test_pred))
        precision = float(precision_score(y_test, y_test_pred, average='binary', zero_division=0))
        recall = float(recall_score(y_test, y_test_pred, average='binary', zero_division=0))
        f1 = float(f1_score(y_test, y_test_pred, average='binary', zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_test_proba))

        # 4. Log Metrics to MLflow
        mlflow.log_metric("train_accuracy", round(train_acc, 4))
        mlflow.log_metric("test_accuracy", round(test_acc, 4))
        mlflow.log_metric("precision", round(precision, 4))
        mlflow.log_metric("recall", round(recall, 4))
        mlflow.log_metric("f1_score", round(f1, 4))
        mlflow.log_metric("roc_auc", round(roc_auc, 4))

        # 5. Log Model Artifact to MLflow
        try:
            mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")
        except Exception as e:
            # Fallback if skops/cloudpickle has specific environment requirements
            try:
                mlflow.log_artifact(output_model_path, artifact_path="model")
            except Exception:
                pass

        # 6. Save best model to model/model.joblib
        joblib.dump(pipeline, output_model_path)

        print("\n--- Evaluation Results ---")
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy:  {test_acc:.4f}")
        print(f"Precision:      {precision:.4f}")
        print(f"Recall:         {recall:.4f}")
        print(f"F1-Score:       {f1:.4f}")
        print(f"ROC-AUC:        {roc_auc:.4f}")
        print("\nClassification Report (Test Set):")
        print(classification_report(y_test, y_test_pred, target_names=["Approved (0)", "Default/Reject (1)"]))
        print(f"\n[OK] Model successfully serialized to: {output_model_path}")
        print(f"[OK] MLflow run logged to database: sqlite:///{sqlite_db_path}")

if __name__ == '__main__':
    main()
