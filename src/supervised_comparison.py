from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
RANDOM_STATE = 42

def classification_experiment():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=y_dev
    )
    models = {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
        ),
        "KNN (k=5)": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),
        "SVM (RBF)": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            SVC(kernel="rbf")
        ),
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = accuracy_score(y_val, pred)
        rows.append({"model": name, "validation_accuracy": score})
        fitted[name] = model
    results = pd.DataFrame(rows).sort_values(
        ["validation_accuracy", "model"], ascending=[False, True]
    ).reset_index(drop=True)
    chosen_name = results.loc[0, "model"]

    # Refit selected pipeline on all development data only after model selection.
    selected = models[chosen_name]
    selected.fit(X_dev, y_dev)
    test_pred = selected.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    report = classification_report(
        y_test, test_pred, target_names=wine.target_names, output_dict=True, zero_division=0
    )
    results.to_csv(OUT/"classification_validation.csv", index=False)
    pd.DataFrame({
        "actual_class": [wine.target_names[i] for i in y_test],
        "predicted_class": [wine.target_names[i] for i in test_pred],
        "correct": np.asarray(y_test) == test_pred,
    }).to_csv(OUT/"classification_heldout_predictions.csv", index=False)
    return {
        "dataset": "scikit-learn built-in Wine dataset",
        "features": list(X.columns),
        "target": "wine cultivar class (0, 1, 2)",
        "development_rows": int(len(X_dev)),
        "heldout_rows": int(len(X_test)),
        "validation": results.to_dict(orient="records"),
        "selected_model": chosen_name,
        "heldout_accuracy": float(test_accuracy),
        "heldout_classification_report": report,
    }

def make_regression_data():
    # Synthetic fictional data: 20 observations; target is numeric.
    x = np.arange(1, 21, dtype=float)
    y = 12 + 3.2*x + 0.18*(x**2) + np.array(
        [0.4, -1.0, 0.7, -0.5, 1.1, -0.8, 0.2, 0.9, -1.2, 0.5,
         -0.3, 1.0, -0.6, 0.4, -0.9, 0.8, -0.2, 0.6, -0.7, 0.3]
    )
    df = pd.DataFrame({"study_sessions": x, "numeric_score": y})
    df.to_csv(DATA/"synthetic_regression.csv", index=False)
    return df

def regression_experiment():
    df = make_regression_data()
    X, y = df[["study_sessions"]], df["numeric_score"]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    models = {
        "Dummy mean baseline": make_pipeline(SimpleImputer(strategy="median"), DummyRegressor(strategy="mean")),
        "Linear Regression": make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
        "Polynomial Regression (degree 2)": make_pipeline(
            SimpleImputer(strategy="median"), PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
    }
    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_dev, y_dev)
        pred = model.predict(X_dev)
        rows.append({
            "model": name,
            "development_MAE": mean_absolute_error(y_dev, pred),
            "development_RMSE": mean_squared_error(y_dev, pred) ** 0.5,
            "development_R2": r2_score(y_dev, pred),
        })
        fitted[name] = model
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"regression_development_comparison.csv", index=False)
    # Select by development RMSE; held-out test remains untouched until now.
    selected_name = results.sort_values(["development_RMSE", "model"]).iloc[0]["model"]
    selected = models[selected_name]
    test_pred = selected.predict(X_test)
    heldout = {
        "selected_model": selected_name,
        "heldout_MAE": float(mean_absolute_error(y_test, test_pred)),
        "heldout_RMSE": float(mean_squared_error(y_test, test_pred) ** 0.5),
        "heldout_R2": float(r2_score(y_test, test_pred)),
        "heldout_rows": int(len(y_test)),
    }
    pd.DataFrame({
        "study_sessions": X_test["study_sessions"].values,
        "actual_numeric_score": y_test.values,
        "predicted_numeric_score": test_pred,
    }).to_csv(OUT/"regression_heldout_predictions.csv", index=False)

    xx = np.linspace(X.study_sessions.min(), X.study_sessions.max(), 200).reshape(-1, 1)
    plt.figure()
    plt.scatter(X_dev.values.ravel(), y_dev.values, label="Development observations")
    plt.scatter(X_test.values.ravel(), y_test.values, marker="x", label="Held-out observations")
    for name in models:
        plt.plot(xx.ravel(), models[name].predict(xx), label=name)
    plt.xlabel("Study sessions (synthetic feature)")
    plt.ylabel("Numeric score (synthetic target)")
    plt.title("Regression model comparison")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT/"regression_model_comparison.png", dpi=160)
    plt.close()
    return {
        "data_provenance": "Self-created synthetic dataset of 20 fictional observations.",
        "feature": "study_sessions (numeric count)",
        "target": "numeric_score (continuous numeric value)",
        "development_rows": int(len(X_dev)),
        "comparison": results.to_dict(orient="records"),
        "heldout": heldout,
    }

def run_all():
    result = {
        "classification": classification_experiment(),
        "regression": regression_experiment(),
    }
    (OUT/"results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "WEEK 3 - SUPERVISED PREDICTION COMPARISON",
        "",
        "CLASSIFICATION (Wine dataset)",
        f"Selected model: {result['classification']['selected_model']}",
        f"Held-out accuracy: {result['classification']['heldout_accuracy']:.4f}",
        "Validation results:",
    ]
    for row in result["classification"]["validation"]:
        lines.append(f"  {row['model']}: {row['validation_accuracy']:.4f}")
    lines += ["", "REGRESSION (synthetic 20-row dataset)", "Development comparison:"]
    for row in result["regression"]["comparison"]:
        lines.append(
            f"  {row['model']}: MAE={row['development_MAE']:.4f}, "
            f"RMSE={row['development_RMSE']:.4f}, R2={row['development_R2']:.4f}"
        )
    h = result["regression"]["heldout"]
    lines += [
        f"Selected model: {h['selected_model']}",
        f"Held-out MAE={h['heldout_MAE']:.4f}, RMSE={h['heldout_RMSE']:.4f}, R2={h['heldout_R2']:.4f}",
        "",
        "Observation: polynomial regression can represent curvature in this synthetic target; "
        "the dummy model is a baseline that predicts the development-set mean.",
        "Classification predicts a discrete wine class; regression predicts a numeric score.",
        "These small teaching experiments do not establish performance in a real deployment.",
    ]
    output = "\n".join(lines) + "\n"
    (OUT/"actual_output.txt").write_text(output, encoding="utf-8")
    return output

if __name__ == "__main__":
    print(run_all(), end="")
