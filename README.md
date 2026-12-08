# Loan Default Prediction & Credit Risk Assessment

A working research prototype for an explainable machine-learning decision-support system.
It estimates default risk, provides illustrative risk bands, supports batch assessment,
and displays model evaluation and global feature importance.

## Important research and ethics note

This is **not** an automated loan approval/rejection system. A human credit officer must
review the result and verify the information. The public Give Me Some Credit dataset is
not Kenyan borrower data. It is suitable for demonstrating the pipeline, but the model
must not be deployed for real lending decisions until it has been validated on lawful,
representative local data, assessed for bias, calibrated, secured, and reviewed for
regulatory compliance.

The LOW (<10%), MEDIUM (10% to <25%), and HIGH (>=25%) bands are illustrative software
defaults, not validated lending thresholds. Select thresholds using validation data,
cost analysis, and institutional policy.

## Technology

- Python, Pandas, NumPy
- scikit-learn
- Streamlit
- Joblib
- SHAP is included in requirements for future local/global explanation extensions;
  the current dashboard reports permutation-based global feature importance.

## 1. Set up

Install Python 3.10 or later. Open this folder in VS Code, then run:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Add the dataset

Download the Give Me Some Credit training data from Kaggle. Put the training CSV at:

`data/cs-training.csv`

The code expects the target `SeriousDlqin2yrs` and the ten predictor columns listed
in `data/README.md`. The original Kaggle file may contain an unnamed index column;
the training script removes it.

## 3. Train and compare models

```bash
python train.py
```

The script:
1. checks and cleans the expected columns;
2. splits data into stratified training and test sets;
3. imputes missing numeric values using training-set medians;
4. trains Logistic Regression, Random Forest, and Gradient Boosting;
5. evaluates ROC-AUC, average precision (PR-AUC), precision and recall;
6. selects the model with the highest average precision;
7. saves the trained pipeline, metrics and permutation importance under `models/`.

Do not select a model using test results repeatedly during development. For a final
academic evaluation, add cross-validation and keep a separate untouched test set.

## 4. Run the application

```bash
streamlit run app.py
```

Open the local address printed in the terminal (normally `http://localhost:8501`).

## 5. GitHub safety

The `.gitignore` excludes `.env`, virtual environments, CSV datasets and saved model
binary files. Never commit passwords, API keys, database credentials, private borrower
records, or other confidential information. Check before pushing:

```bash
git status
git diff --cached
```

## Dataset limitation

The Give Me Some Credit dataset predicts serious delinquency within two years. It does
not contain all the custom fields originally discussed (for example, loan amount,
loan term, employment status or credit history). This implementation uses the actual
columns in that dataset rather than pretending those fields exist. A Kenya-focused
version requires a properly sourced, consented and representative dataset and a
separately validated feature design.

## Suggested next development milestones

- Add cross-validation, calibration curves, threshold selection and confidence intervals.
- Add local SHAP explanations and explanation-quality tests.
- Add authentication, role-based access, audit logs and secure database storage only
  after the model workflow is validated.
- Test subgroup performance and disparate impact before any real-world use.
- Document data provenance, consent, retention, security and applicable Kenyan law.
