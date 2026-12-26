# Week 03 - Supervised Prediction Comparison

## Objective

Compare supervised classification and regression models using reproducible teaching datasets. This is an educational experiment, not a deployment benchmark.

## Data provenance

- Classification: built-in Wine dataset distributed with scikit-learn (`sklearn.datasets.load_wine`); no external download.
- Regression: self-created synthetic dataset of 20 fictional observations, generated in `src/supervised_comparison.py` and saved to `data/synthetic_regression.csv`.
- Walkthrough: small explicit arrays defined inside the walkthrough scripts.

## Repository structure

```text
week-03/
├── src/supervised_comparison.py
├── data/synthetic_regression.csv
├── outputs/
│   ├── actual_output.txt
│   ├── results.json
│   ├── classification_validation.csv
│   ├── classification_heldout_predictions.csv
│   ├── regression_development_comparison.csv
│   ├── regression_heldout_predictions.csv
│   └── regression_model_comparison.png
├── walkthrough/
│   ├── walkthrough_classification.py
│   └── walkthrough_regression.py
├── tests/test_week3.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and run (Windows PowerShell)

Run commands from the `week-03` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/supervised_comparison.py
python walkthrough/walkthrough_classification.py
python walkthrough/walkthrough_regression.py
python -m pytest tests -v
```

If pytest is not installed, install it with `python -m pip install pytest`.

## Methods

### Classification

- Dataset: built-in Wine classification dataset.
- Features: all 13 numeric chemical measurements supplied by scikit-learn.
- Target: wine cultivar class (three discrete labels).
- Split: stratified 75% development / 25% held-out test, then stratified train/validation split within development data.
- Models: Logistic Regression, K-Nearest Neighbors (k=5), and RBF-kernel Support Vector Classifier.
- Each model uses a scikit-learn Pipeline with median imputation and StandardScaler. Scaling is fitted only on the training portion of each pipeline, preventing preprocessing leakage.
- Select the model by validation accuracy, refit it on all development data, and evaluate once on held-out test data.

### Regression

- Dataset: 20 synthetic observations.
- Feature: `study_sessions` (numeric input).
- Target: `numeric_score` (continuous numeric output).
- Same 75% development / 25% held-out split for all models.
- Compare a mean DummyRegressor, LinearRegression, and a degree-2 PolynomialFeatures + LinearRegression pipeline on the same development data.
- Choose by development RMSE, then report selected model metrics on held-out data.

## Why outputs differ

Classification predicts a category (wine class), so accuracy and a classification report are suitable. Regression predicts a quantity, so predictions are numeric and MAE, RMSE, and R² are used. The dummy regressor predicts a constant development-set mean and provides a baseline. Polynomial regression can model curvature that a straight line cannot.

## Observations and limitations

- The synthetic regression target includes a quadratic component, so a degree-2 model can capture curvature; performance depends on the sample and split.
- The Wine dataset is a small, clean teaching dataset. Its held-out score should not be interpreted as performance on unrelated real-world wine or production data.
- Synthetic regression data are illustrative, not measured outcomes.
- A single random split gives one estimate; cross-validation and external validation would be needed for stronger conclusions.
- Walkthrough scripts use explicit teaching arrays. They are reproducible examples; replace their arrays with the exact Sheet 3 inputs if those differ.
