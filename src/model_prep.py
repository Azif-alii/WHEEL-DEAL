"""Author: Azif Ali | Role: Team Lead, Model Preparation, Linear Regression and K-Means | Project: WheelDeal

Shared Phase 2 model preparation utilities for the WheelDeal project.
Provides a fixed VIN-grouped train/test split, leakage-free feature lists,
a scikit-learn preprocessing ColumnTransformer, evaluation metrics,
JSON result savers, and unsupervised matrix builders.

Never modifies anything inside data/raw/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==============================================================================
# Project Paths & Team Rules for Phase 2
# ==============================================================================

# Resolve paths relative to wheeldeal/ so imports work from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "car_prices_features.csv"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

SUPERVISED_RESULTS_DIR = PROJECT_ROOT / "reports" / "results" / "supervised"
UNSUPERVISED_RESULTS_DIR = PROJECT_ROOT / "reports" / "results" / "unsupervised"

# Shared target column and random seed used by all team members.
TARGET_COLUMN = "sellingprice"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Columns always dropped from supervised features (IDs, raw dates, leakage, repeat counts).
ALWAYS_DROP_COLUMNS = [
    "vin",
    "saledate",
    "price_gap",
    "price_gap_pct",
    "vin_sale_count",
]

# Allowed supervised feature set names.
VALID_FEATURE_SETS = ["with_mmr", "no_mmr"]

# Low-cardinality text columns (few unique values -> one-hot encode).
ONE_HOT_COLUMNS = [
    "body",
    "transmission",
    "color",
    "interior",
    "state",
    "odometer_band",
    "condition_band",
    "make",
]

# High-cardinality text columns (many unique values -> frequency encode).
FREQ_ENCODE_COLUMNS = [
    "model",
    "trim",
    "seller",
]

# Numeric columns used for supervised modelling (mmr is kept only in 'with_mmr').
BASE_NUMERIC_COLUMNS = [
    "year",
    "condition",
    "odometer",
    "condition_missing",
    "sale_year",
    "sale_month",
    "sale_dayofweek",
    "vehicle_age",
    "mileage_per_year",
    "is_premium_brand",
    "seller_sales_count",
]

# Columns used for unsupervised learning (segmentation and anomaly detection).
UNSUPERVISED_COLUMNS = [
    "vehicle_age",
    "odometer",
    "condition",
    "mmr",
    "sellingprice",
    "mileage_per_year",
    "seller_sales_count",
    "is_premium_brand",
]


# ==============================================================================
# Custom Frequency Encoder (Learned From Training Data Only)
# ==============================================================================

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace text categories with how often each value appears in training data.

    Purpose: Handle high-cardinality columns (model, trim, seller) without
        creating thousands of one-hot columns. Unseen values in test data get 0.
    Inputs:
        X (array-like or pd.DataFrame): High-cardinality text columns.
    Output:
        np.ndarray: 2D float array containing training counts for each cell.
    """

    def fit(self, X, y=None):
        """Learn value counts for every column from training data only.

        Purpose: Store each category's frequency count without touching test data.
        Inputs:
            X (array-like or pd.DataFrame): Training text columns.
            y (ignored): Present only for scikit-learn Pipeline compatibility.
        Output:
            FrequencyEncoder: The fitted encoder (self).
        """
        # Convert input to a DataFrame so column loops work for both arrays and DataFrames.
        df = pd.DataFrame(X)
        self.count_maps_ = []

        # Build one {category: count} dictionary per column.
        for col_idx in range(df.shape[1]):
            series = df.iloc[:, col_idx].fillna("missing").astype(str)
            counts = series.value_counts().to_dict()
            self.count_maps_.append(counts)

        # Save number of input columns so get_feature_names_out works cleanly.
        self.n_features_in_ = df.shape[1]
        return self

    def transform(self, X):
        """Map each category to the count learned during fit().

        Purpose: Convert text values into numeric frequencies; unseen values become 0.
        Inputs:
            X (array-like or pd.DataFrame): Text columns to transform.
        Output:
            np.ndarray: 2D float64 array of frequency counts.
        """
        df = pd.DataFrame(X)
        encoded_columns = []

        # Replace each value with its training count (0.0 if never seen during training).
        for col_idx in range(df.shape[1]):
            series = df.iloc[:, col_idx].fillna("missing").astype(str)
            count_map = self.count_maps_[col_idx]
            mapped = series.map(count_map).fillna(0.0).to_numpy(dtype=float)
            encoded_columns.append(mapped)

        return np.column_stack(encoded_columns)

    def get_feature_names_out(self, input_features=None):
        """Return readable output feature names for scikit-learn inspection.

        Purpose: Allow ColumnTransformer.get_feature_names_out() to list columns.
        Inputs:
            input_features (list or array, optional): Names of the input columns.
        Output:
            np.ndarray: Array of output column names ending with '_freq'.
        """
        if input_features is None:
            return np.array([f"freq_{i}" for i in range(self.n_features_in_)])
        return np.array([f"{name}_freq" for name in input_features])


# ==============================================================================
# 1. Train / Test Split (Grouped by VIN)
# ==============================================================================

def make_split():
    """Create and save an 80/20 train/test split grouped by VIN.

    Purpose: Keep all sales of the same car (same VIN) on one side of the split
        so the model never sees the same car in both training and testing.
    Inputs:
        None: Reads from data/processed/car_prices_features.csv.
    Output:
        tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df), both saved to
            data/processed/train.csv and data/processed/test.csv with vin kept.
    """
    # Load the cleaned, feature-engineered dataset.
    df = pd.read_csv(FEATURES_PATH)

    # Split 80% train / 20% test while keeping identical VINs in the same group.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(splitter.split(df, groups=df["vin"]))

    # Copy train and test tables (keeping the vin column inside both CSV files).
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Save both splits into data/processed/ (never inside data/raw/).
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    # Check that zero VINs appear in both train and test.
    train_vins = set(train_df["vin"])
    test_vins = set(test_df["vin"])
    overlap_count = len(train_vins.intersection(test_vins))

    print(f"Train shape: {train_df.shape[0]:,} rows x {train_df.shape[1]} columns ({len(train_vins):,} unique VINs)")
    print(f"Test shape : {test_df.shape[0]:,} rows x {test_df.shape[1]} columns ({len(test_vins):,} unique VINs)")
    print(f"VINs in BOTH train and test: {overlap_count}")

    if overlap_count != 0:
        raise ValueError(f"Data leakage detected: {overlap_count} VINs appear in both splits!")

    print(f"Saved train split to: {TRAIN_PATH}")
    print(f"Saved test split to : {TEST_PATH}")
    return train_df, test_df


# ==============================================================================
# 2. Load Saved Train / Test Split
# ==============================================================================

def load_split():
    """Load the saved train.csv and test.csv files from data/processed/.

    Purpose: Let every team member start from the exact same train/test split.
    Inputs:
        None: Reads data/processed/train.csv and data/processed/test.csv.
    Output:
        tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df).
    """
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "train.csv or test.csv not found in data/processed/. "
            "Run make_split() first."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, test_df


# ==============================================================================
# 3. Supervised Feature Lists
# ==============================================================================

def get_feature_columns(feature_set):
    """Return the supervised feature column list for 'with_mmr' or 'no_mmr'.

    Purpose: Ensure every model drops sellingprice, vin, saledate, price_gap,
        price_gap_pct, and vin_sale_count (plus mmr when feature_set='no_mmr').
    Inputs:
        feature_set (str): Either 'with_mmr' or 'no_mmr'.
    Output:
        list[str]: Ordered list of safe input feature column names.
    """
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}. Expected one of {VALID_FEATURE_SETS}."
        )

    # Start with numeric columns and include mmr only in the 'with_mmr' set.
    numeric_cols = list(BASE_NUMERIC_COLUMNS)
    if feature_set == "with_mmr":
        numeric_cols.append("mmr")

    # Combine numeric, one-hot categorical, and frequency-encoded categorical columns.
    feature_cols = numeric_cols + list(ONE_HOT_COLUMNS) + list(FREQ_ENCODE_COLUMNS)

    # Safety check: guarantee no target or forbidden column slipped into the list.
    forbidden = set(ALWAYS_DROP_COLUMNS + [TARGET_COLUMN])
    for col in feature_cols:
        if col in forbidden:
            raise ValueError(f"Forbidden column found in feature list: {col}")

    return feature_cols


# ==============================================================================
# 4. Shared Scikit-Learn Preprocessor
# ==============================================================================

def get_preprocessor(feature_set, scale=False):
    """Build a scikit-learn ColumnTransformer for a supervised feature set.

    Purpose: Prepare all column types safely inside a Pipeline so encoders and
        scalers learn ONLY from training data:
        (a) One-hot encode low-cardinality text (handle_unknown='ignore').
        (b) Frequency-encode high-cardinality text (model, trim, seller).
        (c) Pass numeric columns through (with median safety imputation).
        (d) Apply StandardScaler to numeric columns only when scale=True.
    Inputs:
        feature_set (str): Either 'with_mmr' or 'no_mmr'.
        scale (bool): If True, apply StandardScaler to numeric columns.
    Output:
        ColumnTransformer: Unfitted scikit-learn preprocessor ready for a Pipeline.
    """
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}. Expected one of {VALID_FEATURE_SETS}."
        )

    # Build the numeric column list for the chosen feature set.
    numeric_cols = list(BASE_NUMERIC_COLUMNS)
    if feature_set == "with_mmr":
        numeric_cols.append("mmr")

    # (a) One-hot encoding branch for low-cardinality text columns.
    #     Fill missing color/interior values with 'missing' before encoding.
    one_hot_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # (b) Frequency encoding branch for high-cardinality text columns.
    freq_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", FrequencyEncoder()),
    ])

    # (c) & (d) Numeric branch: pass values through, or scale with StandardScaler.
    if scale:
        numeric_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        numeric_transformer = SimpleImputer(strategy="median")

    # Combine all three branches into one ColumnTransformer.
    preprocessor = ColumnTransformer(
        transformers=[
            ("one_hot", one_hot_pipeline, ONE_HOT_COLUMNS),
            ("freq", freq_pipeline, FREQ_ENCODE_COLUMNS),
            ("num", numeric_transformer, numeric_cols),
        ],
        remainder="drop",
    )
    return preprocessor


# ==============================================================================
# 5. Supervised Model Evaluation
# ==============================================================================

def evaluate(y_true, y_pred):
    """Compute MAE, RMSE, R2, and share of predictions within 10% of true price.

    Purpose: Give every team member the exact same 4 metrics for fair comparison.
    Inputs:
        y_true (array-like): Actual sellingprice values from the test set.
        y_pred (array-like): Predicted sellingprice values from a model.
    Output:
        dict: Keys 'MAE', 'RMSE', 'R2', and 'within_10pct' (float from 0.0 to 1.0).
    """
    true_vals = np.asarray(y_true, dtype=float)
    pred_vals = np.asarray(y_pred, dtype=float)

    # Calculate the 3 standard regression metrics.
    mae = float(mean_absolute_error(true_vals, pred_vals))
    rmse = float(root_mean_squared_error(true_vals, pred_vals))
    r2 = float(r2_score(true_vals, pred_vals))

    # Calculate the share of cars whose prediction is within 10% of the true price.
    # Avoid dividing by zero if any true value were 0.
    safe_true = np.where(np.abs(true_vals) == 0, np.nan, np.abs(true_vals))
    pct_error = np.abs(true_vals - pred_vals) / safe_true
    within_10pct = float(np.nanmean(pct_error <= 0.10))

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 6),
        "within_10pct": round(within_10pct, 6),
    }


# ==============================================================================
# 6. Save Supervised Results JSON
# ==============================================================================

def save_results(model_name, feature_set, metrics, train_seconds, n_train_rows):
    """Save supervised evaluation results to reports/results/supervised/.

    Purpose: Store every model's metrics in one shared JSON format for comparison.
    Inputs:
        model_name (str): Short model name (for example 'linear_regression').
        feature_set (str): Either 'with_mmr' or 'no_mmr'.
        metrics (dict): Dictionary returned by evaluate(y_true, y_pred).
        train_seconds (float): Training runtime in seconds.
        n_train_rows (int): Number of training rows used to fit the model.
    Output:
        Path: Path to the saved JSON file.
    """
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}. Expected one of {VALID_FEATURE_SETS}."
        )

    SUPERVISED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SUPERVISED_RESULTS_DIR / f"{model_name}_{feature_set}.json"

    result = {
        "model": model_name,
        "feature_set": feature_set,
        "MAE": float(metrics["MAE"]),
        "RMSE": float(metrics["RMSE"]),
        "R2": float(metrics["R2"]),
        "within_10pct": float(metrics["within_10pct"]),
        "train_seconds": round(float(train_seconds), 4),
        "n_train_rows": int(n_train_rows),
    }

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out_path


# ==============================================================================
# 7. Unsupervised Feature List
# ==============================================================================

def get_unsupervised_features():
    """Return the shared list of numeric columns for unsupervised modelling.

    Purpose: Provide one consistent feature set for vehicle clustering and
        unusual-sale detection.
    Inputs:
        None.
    Output:
        list[str]: Copy of the 8 unsupervised feature column names.
    """
    return list(UNSUPERVISED_COLUMNS)


# ==============================================================================
# 8. Unsupervised Feature Matrix Builder
# ==============================================================================

def get_unsupervised_matrix(df, extra_columns=None):
    """Select unsupervised columns (plus optional extras) and median-fill gaps.

    Purpose: Return a clean numeric DataFrame with no missing values ready for
        clustering or anomaly detection algorithms.
    Inputs:
        df (pd.DataFrame): Input dataset containing the unsupervised columns.
        extra_columns (list[str], optional): Extra column names to include.
    Output:
        pd.DataFrame: Copy containing selected columns with NaNs filled by median.
    """
    # Start with the 8 standard unsupervised columns.
    selected_cols = get_unsupervised_features()

    # Append any requested extra columns while avoiding duplicate column names.
    if extra_columns is not None:
        for col in extra_columns:
            if col not in selected_cols:
                selected_cols.append(col)

    # Make sure every requested column exists in the DataFrame.
    missing = [col for col in selected_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for unsupervised matrix: {missing}")

    matrix = df[selected_cols].copy()

    # Fill any remaining missing numeric values with that column's median.
    for col in matrix.columns:
        if matrix[col].isna().any():
            median_val = matrix[col].median()
            matrix[col] = matrix[col].fillna(median_val)

    return matrix


# ==============================================================================
# 9. Save Unsupervised Results JSON
# ==============================================================================

def save_unsupervised_results(model_name, params, metrics, train_seconds, n_rows_used):
    """Save unsupervised run results to reports/results/unsupervised/.

    Purpose: Store parameters, metrics, runtime, and row count in a shared JSON format.
    Inputs:
        model_name (str): Short model name (for example 'kmeans').
        params (dict): Hyperparameters used for the model run.
        metrics (dict): Evaluation metrics (for example silhouette score).
        train_seconds (float): Training runtime in seconds.
        n_rows_used (int): Number of rows used to train/evaluate the model.
    Output:
        Path: Path to the saved JSON file.
    """
    UNSUPERVISED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = UNSUPERVISED_RESULTS_DIR / f"{model_name}.json"

    result = {
        "model": model_name,
        "params": params,
        "metrics": metrics,
        "train_seconds": round(float(train_seconds), 4),
        "n_rows_used": int(n_rows_used),
    }

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out_path
