import pandas as pd
import pytest
from train_regression import generate_booking_housing_data, train_and_evaluate, validate_dataframe


def test_normal_training_and_mse():
    df = generate_booking_housing_data(num_samples=120, random_seed=42)
    metrics = train_and_evaluate(df, test_size=0.25, random_seed=42)
    assert metrics["mse"] > 0
    assert metrics["test_rows"] == 30


def test_edge_case_minimum_rows():
    df = pd.DataFrame({
        "booking_accessibility_index": [100.0, 200.0, 300.0, 400.0, 500.0],
        "housing_price": [100000.0, 120000.0, 140000.0, 160000.0, 180000.0],
    })
    metrics = train_and_evaluate(df, test_size=0.2, random_seed=42)
    assert metrics["test_rows"] == 1


def test_error_on_missing_values():
    df = pd.DataFrame({
        "booking_accessibility_index": [100.0, None, 300.0, 400.0, 500.0],
        "housing_price": [100000.0, 120000.0, 140000.0, 160000.0, 180000.0],
    })
    with pytest.raises(ValueError, match="NaN"):
        validate_dataframe(df)


def test_error_on_invalid_test_size():
    df = generate_booking_housing_data(num_samples=50, random_seed=42)
    with pytest.raises(ValueError, match="test_size"):
        train_and_evaluate(df, test_size=1.5, random_seed=42)
