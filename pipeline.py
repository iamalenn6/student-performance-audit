"""Reusable ML pipeline for Student Performance regression."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Performance Index"
NUMERIC_FEATURES = [
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]
CATEGORICAL_FEATURES = ["Extracurricular Activities"]
REQUIRED_COLUMNS = [
    "Hours Studied",
    "Previous Scores",
    "Extracurricular Activities",
    "Sleep Hours",
    "Sample Question Papers Practiced",
    TARGET,
]


def load_data(path):
    """Read CSV and validate its schema and values."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл данных не найден: {path}")
    df = pd.read_csv(path)
    validate_data(df)
    return df


def validate_data(df):
    """Raise ValueError with the problematic column named."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {', '.join(missing)}")

    for col in NUMERIC_FEATURES + [TARGET]:
        converted = pd.to_numeric(df[col], errors="coerce")
        invalid = converted.isna() & df[col].notna()
        if invalid.any():
            raise ValueError(f"Недопустимые значения в столбце '{col}'")
        if np.isinf(converted.dropna()).any():
            raise ValueError(f"Недопустимые значения в столбце '{col}'")

    values = set(df["Extracurricular Activities"].dropna().unique())
    allowed_text = {"Yes", "No"}
    allowed_numeric = {0, 1}
    valid = values.issubset(allowed_text) or values.issubset(allowed_numeric)
    invalid_categories = pd.Series(not valid, index=df.index)
    if invalid_categories.any():
        raise ValueError("Недопустимые значения в столбце 'Extracurricular Activities'")

    if df[TARGET].isna().any():
        raise ValueError(f"Пропуски в целевом столбце '{TARGET}' недопустимы")
    return True


def split_data(df, test_size=0.2, random_state=42):
    """Split features and target while preserving row indices."""
    validate_data(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


def build_model():
    """Create preprocessing + regression estimator as one sklearn pipeline."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])


def evaluate_model(y_true, y_pred):
    """Return the project's primary regression metric: MAE."""
    return mean_absolute_error(y_true, y_pred)


def run_pipeline(path, test_size=0.2, random_state=42):
    """Run loading, validation, split, fitting, prediction and evaluation."""
    df = load_data(path)
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=test_size, random_state=random_state
    )
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "model": model,
        "predictions": predictions,
        "y_test": y_test,
        "mae": evaluate_model(y_test, predictions),
    }
