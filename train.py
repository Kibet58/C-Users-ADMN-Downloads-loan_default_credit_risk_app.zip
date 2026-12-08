from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "cs-training.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "SeriousDlqin2yrs"
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download Give Me Some Credit "
            "training data and save the CSV as data/cs-training.csv."
        )

    df = pd.read_csv(DATA_PATH)
    # Kaggle's original file commonly includes an unnamed index column.
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
    missing = [c for c in [TARGET] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    df = df[[TARGET] + FEATURES].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET].isin([0, 1])]

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=2,
            random_state=42
        ),
    }

    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        # Default threshold 0.50 is used only for reporting; tune threshold separately.
        predictions = (probabilities >= 0.50).astype(int)
        results[name] = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
        }
        fitted[name] = pipe
        print(f"\n{name}")
        print(results[name])
        print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
        print(classification_report(y_test, predictions, zero_division=0))

    # Select based on average precision, useful for imbalanced default prediction.
    selected_name = max(results, key=lambda name: results[name]["average_precision"])
    best_pipeline = fitted[selected_name]

    importance_result = permutation_importance(
        best_pipeline, X_test, y_test, scoring="average_precision",
        n_repeats=5, random_state=42, n_jobs=-1
    )
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": importance_result.importances_mean,
        "importance_std": importance_result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    bundle = {
        "pipeline": best_pipeline,
        "features": FEATURES,
        "target": TARGET,
        "selected_model": selected_name,
    }
    joblib.dump(bundle, MODEL_DIR / "best_model.joblib")

    metrics = dict(results[selected_name])
    metrics["selected_model"] = selected_name
    metrics["all_models"] = results
    metrics["test_rows"] = int(len(X_test))
    metrics["train_rows"] = int(len(X_train))
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nSelected model: {selected_name}")
    print("Saved model and evaluation files in models/")

if __name__ == "__main__":
    main()
