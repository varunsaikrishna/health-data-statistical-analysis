from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import shap
import os


# ---------- DATA LOADING & CLEANING ----------

def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """
    Load the original diabetic_data.csv from the Diabetes 130-US hospitals dataset.
    Treat '?' as missing values.
    """
    print(f"[INFO] Loading data from: {csv_path}")
    df = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
    print("[INFO] Raw shape:", df.shape)
    return df


def basic_cleaning(df: pd.DataFrame):
    """
    Basic cleaning:
    - Drop ID-like columns
    - Remove encounters where the patient died (so readmission is meaningful)
    - Create binary target for 30-day readmission
    - Keep a subset of clinically meaningful features (numeric + categorical)
    """
    df = df.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")

    # Remove patients who died so readmission is meaningful
    if "discharge_disposition_id" in df.columns:
        death_codes = [11, 13, 14, 19, 20, 21]
        before = df.shape[0]
        df = df[~df["discharge_disposition_id"].isin(death_codes)]
        print(f"[INFO] Removed {before - df.shape[0]} rows with death dispositions.")

    # Create binary target: 1 = readmitted within 30 days, 0 = otherwise
    df = df[df["readmitted"].notna()].copy()
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)
    print("[INFO] Distribution of readmitted_30:\n", df["readmitted_30"].value_counts())

    feature_cols_numeric = [
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "number_diagnoses",
    ]

    feature_cols_categorical = [
        "race",
        "gender",
        "age",
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
    ]

    keep_cols = feature_cols_numeric + feature_cols_categorical + ["readmitted_30"]
    df = df[keep_cols].copy()

    print("[INFO] Shape after column selection:", df.shape)

    return df, feature_cols_numeric, feature_cols_categorical


# ---------- PREPROCESSOR ----------

def build_preprocessor(numeric_features, categorical_features):
    """
    Build a preprocessing transformer:
    - Numeric: median imputation
    - Categorical: most frequent imputation + one-hot
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


# ---------- MODEL TRAINING ----------

def train_models_with_preprocessing(
    df: pd.DataFrame,
    num_cols,
    cat_cols,
):
    """
    Split data, fit preprocessor, train RandomForest + XGBoost,
    evaluate both, and return all objects needed for SHAP.
    """
    X = df[num_cols + cat_cols]
    y = df["readmitted_30"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("[INFO] Train shape:", X_train.shape, "Test shape:", X_test.shape)

    preprocessor = build_preprocessor(num_cols, cat_cols)

    # Fit preprocessor on train, transform train & test
    print("[INFO] Fitting preprocessor...")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_train_proc.shape[1])]

    # Handle class imbalance for XGBoost scale_pos_weight
    pos = y_train.sum()
    neg = len(y_train) - pos
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"[INFO] scale_pos_weight for XGBoost: {scale_pos_weight:.2f}")

    # --- RandomForest ---
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("[INFO] Training RandomForest...")
    rf.fit(X_train_proc, y_train)

    print("[INFO] Evaluating RandomForest...")
    rf_pred = rf.predict(X_test_proc)
    rf_proba = rf.predict_proba(X_test_proc)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_proba)

    print("\n[RESULTS] RandomForest - classification report:\n")
    print(classification_report(y_test, rf_pred))
    print("[RESULTS] RandomForest - ROC-AUC:", round(rf_auc, 3))
    print("\n[RESULTS] RandomForest - Confusion matrix:\n", confusion_matrix(y_test, rf_pred))

    # --- XGBoost ---
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        use_label_encoder=False,
    )

    print("\n[INFO] Training XGBoost...")
    xgb.fit(X_train_proc, y_train)

    print("[INFO] Evaluating XGBoost...")
    xgb_pred = xgb.predict(X_test_proc)
    xgb_proba = xgb.predict_proba(X_test_proc)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_proba)

    print("\n[RESULTS] XGBoost - classification report:\n")
    print(classification_report(y_test, xgb_pred))
    print("[RESULTS] XGBoost - ROC-AUC:", round(xgb_auc, 3))
    print("\n[RESULTS] XGBoost - Confusion matrix:\n", confusion_matrix(y_test, xgb_pred))

    return (
        preprocessor,
        rf,
        xgb,
        X_train,
        X_test,
        X_train_proc,
        X_test_proc,
        y_train,
        y_test,
        feature_names,
    )


# ---------- SHAP EXPLAINABILITY ----------

def ensure_plots_dir(root: Path) -> Path:
    plots_dir = root / "plots"
    plots_dir.mkdir(exist_ok=True)
    return plots_dir


def explain_with_shap(
    model_name: str,
    model,
    X_test_proc,
    feature_names,
    plots_dir: Path,
    is_random_forest: bool = True,
):
    """
    Compute SHAP values using TreeExplainer and save summary plots.
    """
    print(f"\n[INFO] Computing SHAP values for {model_name}...")

    # Convert to dense array for SHAP
    if hasattr(X_test_proc, "toarray"):
        X_test_arr = X_test_proc.toarray()
    else:
        X_test_arr = np.array(X_test_proc)

    # Use TreeExplainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_arr)

    # For RandomForestClassifier, shap_values is list [class0, class1].
    # We'll focus on class 1 (readmitted).
    if is_random_forest and isinstance(shap_values, list):
        shap_vals_to_use = shap_values[1]
    else:
        shap_vals_to_use = shap_values

    # Summary dot plot
    plt.figure()
    shap.summary_plot(
        shap_vals_to_use,
        X_test_arr,
        feature_names=feature_names,
        show=False,
        max_display=20,
    )
    out_path = plots_dir / f"{model_name}_shap_summary.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[INFO] Saved SHAP summary plot to: {out_path}")

    # Bar plot
    plt.figure()
    shap.summary_plot(
        shap_vals_to_use,
        X_test_arr,
        feature_names=feature_names,
        show=False,
        plot_type="bar",
        max_display=20,
    )
    out_path_bar = plots_dir / f"{model_name}_shap_bar.png"
    plt.tight_layout()
    plt.savefig(out_path_bar, dpi=200)
    plt.close()
    print(f"[INFO] Saved SHAP bar plot to: {out_path_bar}")


# ---------- MAIN ----------

def main():
    #shap.initjs()  # safe to call; needed for some SHAP visuals (in notebooks mostly)

    ROOT = Path(__file__).resolve().parent.parent
    DATA_PATH = ROOT / "data" / "diabetic_data.csv"

    df_raw = load_raw_data(DATA_PATH)
    df_clean, num_cols, cat_cols = basic_cleaning(df_raw)

    (
        preprocessor,
        rf_model,
        xgb_model,
        X_train,
        X_test,
        X_train_proc,
        X_test_proc,
        y_train,
        y_test,
        feature_names,
    ) = train_models_with_preprocessing(df_clean, num_cols, cat_cols)

    plots_dir = ensure_plots_dir(ROOT)

    # Explain RandomForest
    explain_with_shap(
        model_name="random_forest",
        model=rf_model,
        X_test_proc=X_test_proc,
        feature_names=feature_names,
        plots_dir=plots_dir,
        is_random_forest=True,
    )

    # Explain XGBoost
    explain_with_shap(
        model_name="xgboost",
        model=xgb_model,
        X_test_proc=X_test_proc,
        feature_names=feature_names,
        plots_dir=plots_dir,
        is_random_forest=False,
    )

    print("\n[INFO] All done. Check the 'plots' folder for SHAP visualizations.")


if __name__ == "__main__":
    main()
