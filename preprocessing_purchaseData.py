"""
Section 4 - Data Preprocessing (Member 3)
Online Shoppers Purchasing Intention Dataset

Sequence of steps (the order matters, see report Section 4):
  1. Load the original CSV and validate its structure
  2. Fix data types (booleans -> 0/1)
  3. Data-quality check: missing values and duplicates
  4. Stratified train/test split (BEFORE any fitted transformation)
  5. Fit the preprocessing pipeline on the TRAINING set only:
       - impute missing values (safeguard)
       - one-hot encode nominal categorical attributes
       - standardise numeric attributes
  6. Apply the fitted pipeline to the test set
  7. Verify and export results (tables, figure, files for Members 4-6)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # Allows running without a desktop graphics window.
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "online_shoppers_intention.csv"
RESULTS = BASE / "results"
FIGURES = BASE / "figures"
OUTPUT = BASE / "processed"
for folder in (RESULTS, FIGURES, OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)

# Same attribute groups as the Section 3 script (Member 2).
NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
# Nominal categories (the numeric codes are identifiers, not quantities).
NOMINAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
BINARY = ["Weekend"]
TARGET = "Revenue"

RANDOM_STATE = 42   # fixed so that all members obtain exactly the same split
TEST_SIZE = 0.20


def save_csv(frame, name, index=False):
    frame.to_csv(RESULTS / name, index=index, encoding="utf-8-sig", float_format="%.6f")


def main():
    # ---- Step 1: load and validate ------------------------------------------------
    df = pd.read_csv(DATA)
    expected = NUMERIC + NOMINAL + BINARY + [TARGET]
    missing_cols = set(expected) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")
    n_rows = len(df)

    # ---- Step 2: data types -------------------------------------------------------
    for c in [TARGET] + BINARY:
        if df[c].dtype == object:
            df[c] = df[c].map({"TRUE": True, "FALSE": False, "True": True, "False": False})
        df[c] = df[c].astype(int)
    # Category identifiers stored as numbers must be treated as text categories,
    # otherwise a model would wrongly read Browser 10 as "larger" than Browser 2.
    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        df[c] = df[c].astype(str)

    # ---- Step 3: data-quality check ----------------------------------------------
    quality = pd.DataFrame([
        ("Total sessions", n_rows),
        ("Missing cells (all attributes)", int(df.isna().sum().sum())),
        ("Rows with at least one missing value", int(df.isna().any(axis=1).sum())),
        ("Identical duplicate rows (retained, as in Section 3)", int(df.duplicated().sum())),
    ], columns=["Check", "Result"])
    save_csv(quality, "09_preprocessing_quality_check.csv")

    # ---- Step 4: stratified train/test split --------------------------------------
    X = df[NUMERIC + NOMINAL + BINARY]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    split_table = pd.DataFrame({
        "Set": ["Training", "Test"],
        "Sessions": [len(X_train), len(X_test)],
        "Purchases (Revenue=1)": [int(y_train.sum()), int(y_test.sum())],
        "Purchase rate (%)": [y_train.mean() * 100, y_test.mean() * 100],
    })
    save_csv(split_table, "10_train_test_split.csv")

    # Unscaled, unencoded cleaned versions (useful for Member 4's outlier analysis).
    train_clean = X_train.assign(**{TARGET: y_train})
    test_clean = X_test.assign(**{TARGET: y_test})
    train_clean.to_csv(OUTPUT / "train_clean_unscaled.csv", index=False)
    test_clean.to_csv(OUTPUT / "test_clean_unscaled.csv", index=False)

    # ---- Step 5: preprocessing pipeline (fitted on training data only) ------------
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # safeguard: no missing values found
        ("scale", StandardScaler()),                    # mean 0, standard deviation 1
    ])
    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", nominal_pipe, NOMINAL),
        ("bin", "passthrough", BINARY),                 # Weekend is already 0/1
    ], verbose_feature_names_out=False)

    X_train_p = preprocessor.fit_transform(X_train)
    # ---- Step 6: apply to test set with the SAME fitted parameters -----------------
    X_test_p = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_p = pd.DataFrame(X_train_p, columns=feature_names, index=X_train.index)
    X_test_p = pd.DataFrame(X_test_p, columns=feature_names, index=X_test.index)

    # ---- Step 7: verification and export ------------------------------------------
    assert not X_train_p.isna().any().any() and not X_test_p.isna().any().any()
    num_check = X_train_p[NUMERIC].agg(["mean", "std"]).T
    num_check.index.name = "Attribute"
    save_csv(num_check.reset_index(), "11_scaled_numeric_check_train.csv")

    encoding_table = pd.DataFrame({
        "Attribute": NOMINAL,
        "Categories (training set)": [X_train[c].nunique() for c in NOMINAL],
        "Encoded columns": [sum(f.startswith(c + "_") for f in feature_names) for c in NOMINAL],
    })
    save_csv(encoding_table, "12_encoding_summary.csv")

    shape_table = pd.DataFrame([
        ("Original predictors", X.shape[1]),
        ("Numeric (scaled)", len(NUMERIC)),
        ("Nominal one-hot columns", int(encoding_table["Encoded columns"].sum())),
        ("Binary (Weekend)", len(BINARY)),
        ("Final number of features", X_train_p.shape[1]),
    ], columns=["Item", "Count"])
    save_csv(shape_table, "13_feature_count.csv")

    X_train_p.assign(**{TARGET: y_train.values}).to_csv(OUTPUT / "train_preprocessed.csv", index=False)
    X_test_p.assign(**{TARGET: y_test.values}).to_csv(OUTPUT / "test_preprocessed.csv", index=False)
    joblib.dump(preprocessor, OUTPUT / "preprocessor.joblib")

    # Figure: effect of scaling on the numeric ranges (training data).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].boxplot([X_train[c] for c in NUMERIC], tick_labels=NUMERIC,
                    showfliers=False)
    axes[0].set_yscale("symlog")
    axes[0].set_title("Before scaling (original units, symlog axis)")
    axes[1].boxplot([X_train_p[c] for c in NUMERIC], tick_labels=NUMERIC,
                    showfliers=False)
    axes[1].set_title("After standardisation (mean 0, SD 1)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
    fig.suptitle("Effect of feature scaling on the numeric attributes (outliers hidden for display only)")
    fig.tight_layout()
    plt.savefig(FIGURES / "figure_08_scaling_effect.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close()

    print("Preprocessing completed.")
    print(f"Missing cells: {int(df.isna().sum().sum())}; duplicate rows kept: {int(df.duplicated().sum())}")
    print(f"Train: {X_train_p.shape}, Test: {X_test_p.shape}")
    print(f"Purchase rate - train: {y_train.mean()*100:.2f}%  test: {y_test.mean()*100:.2f}%")
    print(encoding_table.to_string(index=False))
    print(f"Final number of features: {X_train_p.shape[1]}")
    print("Scaled numeric check (train):")
    print(num_check.round(3).to_string())


if __name__ == "__main__":
    main()
