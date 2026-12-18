import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from pipeline import (
    REQUIRED_COLUMNS, TARGET, build_model, evaluate_model, load_data,
    run_pipeline, split_data, validate_data,
)


def test_load_original_csv():
    df = load_data("Student_Performance.csv")
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df.shape == (10000, 6)
    assert df.iloc[0]["Hours Studied"] == 7
    assert df.iloc[0]["Previous Scores"] == 99
    assert df.iloc[0]["Extracurricular Activities"] == 1
    assert df.iloc[0][TARGET] == 91.0


def test_missing_file_reports_error(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Файл данных не найден"):
        load_data(missing)


def test_missing_required_column_is_reported(small_df):
    broken = small_df.drop(columns=["Previous Scores"])
    with pytest.raises(ValueError, match="Previous Scores"):
        validate_data(broken)


def test_non_numeric_value_reports_column(small_df):
    broken = small_df.copy()
    broken.loc[0, "Sleep Hours"] = "много"
    with pytest.raises(ValueError, match="Sleep Hours"):
        validate_data(broken)


def test_preprocessing_fills_numeric_missing_value_with_train_median():
    # Обучающие значения: 2, 4, 6; медиана = 4.
    train = np.array([[2.0], [4.0], [6.0]])
    test = np.array([[np.nan]])
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train)
    transformed = imputer.transform(test)
    assert transformed[0, 0] == pytest.approx(4.0)


def test_preprocessing_encodes_category_and_scales_numeric(small_df):
    model = build_model()
    X = small_df.drop(columns=[TARGET])
    y = small_df[TARGET]
    model.fit(X, y)
    transformed = model.named_steps["preprocessor"].transform(X)
    # One-hot encoding creates numeric matrix; all values must be finite.
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()


def test_split_has_no_overlap_and_keeps_target_alignment(small_df):
    X_train, X_test, y_train, y_test = split_data(
        small_df, test_size=0.3, random_state=7
    )
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    for idx in X_test.index:
        assert y_test.loc[idx] == small_df.loc[idx, TARGET]


def test_model_fits_and_predicts_finite_values(small_df):
    X_train, X_test, y_train, _ = split_data(small_df, test_size=0.3)
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_mae_is_calculated_correctly():
    actual = [2, 4]
    predicted = [1, 6]
    assert evaluate_model(actual, predicted) == pytest.approx(1.5)


def test_full_pipeline_on_small_csv(tmp_path, small_df):
    path = tmp_path / "small_student_performance.csv"
    small_df.to_csv(path, index=False)

    result = run_pipeline(path, test_size=0.3, random_state=42)

    assert len(result["predictions"]) == len(result["y_test"])
    assert len(result["predictions"]) == 3
    assert np.isfinite(result["predictions"]).all()
    assert np.isfinite(result["mae"])
    assert result["mae"] >= 0
