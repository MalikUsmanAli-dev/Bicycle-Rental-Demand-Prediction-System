"""
CS-402L Lab 12
Bicycle Rental Demand Prediction
Downloads the UCI hourly bike-sharing dataset, investigates it,
compares regression/classification models, and saves both pipelines.
"""

from pathlib import Path
import urllib.request
import zipfile
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error, recall_score, precision_score, accuracy_score,
    confusion_matrix, f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
CSV_PATH = DATA_DIR / "hour.csv"
MODEL_PATH = MODEL_DIR / "models.joblib"
CUTOFF = 100
RANDOM_SEED = 42

# Features available to the website. These do not reveal the target.
FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed"
]
CATEGORICAL = ["season", "mnth", "hr", "weekday", "weathersit"]
NUMERIC = ["holiday", "workingday", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"


def download_dataset():
    """Download and extract the official UCI dataset if hour.csv is absent."""
    DATA_DIR.mkdir(exist_ok=True)
    if CSV_PATH.exists():
        print(f"Dataset already exists: {CSV_PATH}")
        return

    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    zip_path = DATA_DIR / "bike_sharing_dataset.zip"
    print("Downloading the official UCI Bike Sharing dataset...")
    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        member = next(
            (name for name in archive.namelist() if name.endswith("hour.csv")),
            None
        )
        if member is None:
            raise FileNotFoundError("hour.csv was not found inside the UCI archive.")
        CSV_PATH.write_bytes(archive.read(member))

    zip_path.unlink(missing_ok=True)
    print("Dataset downloaded and extracted.")


def make_preprocessor(scale_numeric=True):
    """Build preprocessing that is fitted only on each model's training rows."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])


def main():
    download_dataset()

    print("\n========== 1. LOAD AND INVESTIGATE DATA ==========")
    df = pd.read_csv(CSV_PATH)
    print("First five rows:")
    print(df.head())
    print("\nDataset information:")
    df.info()
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    rows_before = len(df)
    # Exact duplicate records are redundant, so remove them.
    df = df.drop_duplicates().copy()
    rows_after = len(df)
    print(f"\nRows before cleaning: {rows_before}")
    print(f"Rows after cleaning:  {rows_after}")
    print("Cleaning decision: removed exact duplicate rows only.")
    print("Missing values are handled inside the training pipelines.")

    # Keep the chronological order for a realistic future-demand test.
    df["dteday"] = pd.to_datetime(df["dteday"])
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)

    # casual + registered = cnt, so these columns must not be predictors.
    X = df[FEATURES].copy()
    y = df[TARGET].astype(float).copy()
    y_class = (y >= CUTOFF).astype(int)

    print("\n========== 2. TRAIN / VALIDATION / TEST SPLIT ==========")
    n = len(df)
    train_end = int(n * 0.60)
    valid_end = int(n * 0.80)

    X_train, X_valid, X_test = (
        X.iloc[:train_end], X.iloc[train_end:valid_end], X.iloc[valid_end:]
    )
    y_train, y_valid, y_test = (
        y.iloc[:train_end], y.iloc[train_end:valid_end], y.iloc[valid_end:]
    )
    yc_train, yc_valid, yc_test = (
        y_class.iloc[:train_end],
        y_class.iloc[train_end:valid_end],
        y_class.iloc[valid_end:]
    )

    for name, labels in [
        ("Training", yc_train), ("Validation", yc_valid), ("Testing", yc_test)
    ]:
        print(f"{name} rows: {len(labels)}")
        print(f"{name} class counts:\n{labels.value_counts().sort_index()}")
        if labels.nunique() < 2:
            raise ValueError(f"Both classes are not present in the {name} split.")

    print("\nTraining data grouped summary (average rentals by hour):")
    print(pd.DataFrame({"hour": X_train["hr"], "rentals": y_train})
          .groupby("hour")["rentals"].mean().round(1))

    # Save a simple plot as evidence for the README/report.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hourly_means = pd.DataFrame({
        "hour": X_train["hr"], "rentals": y_train
    }).groupby("hour")["rentals"].mean()
    plt.figure(figsize=(9, 4))
    hourly_means.plot(kind="bar")
    plt.title("Average Bicycle Rentals by Hour (Training Data)")
    plt.xlabel("Hour of day")
    plt.ylabel("Average rentals")
    plt.tight_layout()
    plt.savefig(ROOT / "hourly_rentals.png", dpi=150)
    plt.close()

    print("\n========== 3. LINEAR REGRESSION ==========")
    regression = Pipeline([
        ("preprocess", make_preprocessor(scale_numeric=True)),
        ("model", LinearRegression())
    ])
    regression.fit(X_train, y_train)
    valid_reg_pred = regression.predict(X_valid)

    median_baseline_value = float(y_train.median())
    baseline_pred = np.full(len(y_valid), median_baseline_value)
    regression_mae = mean_absolute_error(y_valid, valid_reg_pred)
    baseline_mae = mean_absolute_error(y_valid, baseline_pred)

    print(f"Validation Linear Regression MAE: {regression_mae:.2f} rentals")
    print(f"Validation median baseline MAE:  {baseline_mae:.2f} rentals")

    print("\n========== 4. CLASSIFIER COMPARISON ==========")
    classifiers = {
        "Logistic Regression": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),
        "Decision Tree": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeClassifier(
                max_depth=12, min_samples_leaf=5,
                class_weight="balanced", random_state=RANDOM_SEED
            ))
        ]),
        "Random Forest": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(
                n_estimators=250, min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED, n_jobs=-1
            ))
        ]),
        "Support Vector Machine (SVM)": Pipeline([
            ("preprocess", make_preprocessor(scale_numeric=True)),
            ("model", SVC(
                kernel="rbf", C=1.0, class_weight="balanced"
            ))
        ])
    }

    comparison = []
    fitted_classifiers = {}

    for name, pipeline in classifiers.items():
        pipeline.fit(X_train, yc_train)
        pred = pipeline.predict(X_valid)
        recall = recall_score(yc_valid, pred, zero_division=0)
        precision = precision_score(yc_valid, pred, zero_division=0)
        accuracy = accuracy_score(yc_valid, pred)
        f1 = f1_score(yc_valid, pred, zero_division=0)

        comparison.append({
            "Classifier": name,
            "Validation Recall": recall,
            "Validation Precision": precision,
            "Validation Accuracy": accuracy,
            "Validation F1": f1
        })
        fitted_classifiers[name] = pipeline

    results = pd.DataFrame(comparison).sort_values(
        ["Validation Recall", "Validation Precision"],
        ascending=False
    )
    print(results.to_string(index=False))

    # Recall is the primary metric because missing a capacity shortage
    # is considered more costly than issuing an unnecessary alert.
    selected_name = results.iloc[0]["Classifier"]
    selected_classifier = fitted_classifiers[selected_name]
    print(f"\nSelected classifier: {selected_name}")
    print("Selection reason: highest validation recall; precision breaks ties.")

    print("\n========== 5. FINAL TEST EVALUATION ==========")
    test_reg_pred = regression.predict(X_test)
    test_class_pred = selected_classifier.predict(X_test)
    test_mae = mean_absolute_error(y_test, test_reg_pred)
    test_recall = recall_score(yc_test, test_class_pred, zero_division=0)
    test_precision = precision_score(yc_test, test_class_pred, zero_division=0)
    test_accuracy = accuracy_score(yc_test, test_class_pred)
    cm = confusion_matrix(yc_test, test_class_pred, labels=[0, 1])

    print(f"Test Regression MAE: {test_mae:.2f} rentals")
    print(f"Test classifier: {selected_name}")
    print(f"Test Recall: {test_recall:.3f}")
    print(f"Test Precision: {test_precision:.3f}")
    print(f"Test Accuracy: {test_accuracy:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "regression_model": regression,
        "classifier_model": selected_classifier,
        "classifier_name": selected_name,
        "input_columns": FEATURES,
        "cutoff": CUTOFF,
        "class_labels": {0: "Below capacity", 1: "Capacity alert"},
        "units": "rentals per hour",
        "median_baseline": median_baseline_value
    }
    joblib.dump(bundle, MODEL_PATH)

    # A report file makes it easy to transfer actual results into README.
    report = f"""CS-402L LAB 12 - ACTUAL TRAINING RESULTS
Rows before cleaning: {rows_before}
Rows after cleaning: {rows_after}
Train rows: {len(X_train)}
Validation rows: {len(X_valid)}
Test rows: {len(X_test)}
Cutoff: {CUTOFF} rentals per hour

REGRESSION
Validation Linear Regression MAE: {regression_mae:.3f}
Validation median baseline MAE: {baseline_mae:.3f}
Test Linear Regression MAE: {test_mae:.3f}

CLASSIFIER VALIDATION COMPARISON
{results.to_string(index=False)}

Selected classifier: {selected_name}
Primary metric: Recall
Test Recall: {test_recall:.4f}
Test Precision: {test_precision:.4f}
Test Accuracy: {test_accuracy:.4f}
Confusion matrix [[TN, FP], [FN, TP]]:
{cm}

Saved model: model/models.joblib
"""
    (ROOT / "metrics_report.txt").write_text(report, encoding="utf-8")

    print(f"\nSaved both pipelines to: {MODEL_PATH}")
    print("Saved hourly_rentals.png and metrics_report.txt")
    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
