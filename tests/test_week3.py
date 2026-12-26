import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from supervised_comparison import make_regression_data, classification_experiment, regression_experiment

def test_synthetic_data_has_expected_rows_and_numeric_target():
    df = make_regression_data()
    assert len(df) == 20
    assert pd.api.types.is_numeric_dtype(df["numeric_score"])

def test_classification_returns_valid_accuracy():
    result = classification_experiment()
    assert 0 <= result["heldout_accuracy"] <= 1
    assert result["selected_model"] in {"Logistic Regression", "KNN (k=5)", "SVM (RBF)"}

def test_regression_models_compared():
    result = regression_experiment()
    names = {r["model"] for r in result["comparison"]}
    assert names == {"Dummy mean baseline", "Linear Regression", "Polynomial Regression (degree 2)"}
    assert result["heldout"]["heldout_rows"] == 5

def test_empty_prediction_input_rejected_by_estimator():
    X = np.array([[1.], [2.], [3.], [4.]])
    y = np.array([0, 0, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    try:
        model.predict(np.empty((0, 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty prediction input")

def test_single_sample_prediction_shape():
    X = np.array([[1.], [2.], [3.], [4.]])
    y = np.array([0, 0, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    pred = model.predict([[2.5]])
    assert pred.shape == (1,)

def test_duplicate_rows_are_accepted():
    X = np.array([[1.], [1.], [2.], [3.]])
    y = np.array([0, 0, 1, 1])
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    assert model.predict([[1.]]).shape == (1,)
