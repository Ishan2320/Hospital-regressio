import os
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


def get_config() -> dict:
    """Load settings from environment variables outside the code."""
    test_size_raw = os.getenv("TEST_SIZE", "0.2")
    seed_raw = os.getenv("RANDOM_SEED", "42")
    samples_raw = os.getenv("NUM_SAMPLES", "250")

    try:
        test_size = float(test_size_raw)
        random_seed = int(seed_raw)
        num_samples = int(samples_raw)
    except ValueError as exc:
        raise ValueError("Environment variables TEST_SIZE, RANDOM_SEED, and NUM_SAMPLES must be valid numbers.") from exc

    if not (0.05 <= test_size <= 0.9):
        raise ValueError("TEST_SIZE must be between 0.05 and 0.9.")
    if num_samples < 10:
        raise ValueError("NUM_SAMPLES must be at least 10.")

    return {
        "test_size": test_size,
        "random_seed": random_seed,
        "num_samples": num_samples,
    }


def generate_booking_housing_data(num_samples: int, random_seed: int) -> pd.DataFrame:
    """Generate synthetic hospital-booking & housing-price feature data."""
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 10:
        raise ValueError("num_samples must be an integer >= 10.")

    rng = np.random.default_rng(random_seed)
    # Feature: clinic proximity / booking demand index (sq ft equivalent / accessibility score)
    booking_accessibility_index = np.round(rng.uniform(500.0, 3500.0, size=num_samples), 2)
    noise = rng.normal(0.0, 25000.0, size=num_samples)
    housing_price = np.round(80000.0 + 120.0 * booking_accessibility_index + noise, 2)

    return pd.DataFrame({
        "booking_accessibility_index": booking_accessibility_index,
        "housing_price": housing_price,
    })


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate input data types, missing values, and finite numbers."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input dataset must be a non-empty pandas DataFrame.")

    required_cols = ["booking_accessibility_index", "housing_price"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if len(df) < 5:
        raise ValueError("Dataset must contain at least 5 rows to train and evaluate.")

    for col in required_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric.")
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains NaN/missing values.")
        if not np.isfinite(df[col].to_numpy()).all():
            raise ValueError(f"Column '{col}' contains infinite values.")


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2, random_seed: int = 42) -> dict:
    """Train simple linear regression and return MSE and model parameters."""
    validate_dataframe(df)

    if not (0.05 <= test_size <= 0.9):
        raise ValueError("test_size must be between 0.05 and 0.9.")

    x = df[["booking_accessibility_index"]].to_numpy()
    y = df["housing_price"].to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_seed
    )

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    mse = float(mean_squared_error(y_test, predictions))

    return {
        "mse": round(mse, 4),
        "slope": round(float(model.coef_[0]), 4),
        "intercept": round(float(model.intercept_), 4),
        "test_rows": int(len(y_test)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hospital Appointment Booking - Simple Linear Regression")
    parser.add_argument("--csv", type=str, default=None, help="Optional safe path to a local CSV file.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_time = time.perf_counter()
    try:
        args = parse_args(argv)
        cfg = get_config()

        if args.csv:
            # Prevent path traversal and restrict to safe local CSV files
            clean_path = os.path.abspath(args.csv)
            if ".." in args.csv or not clean_path.lower().endswith(".csv"):
                raise ValueError("Invalid CSV path provided.")
            if not os.path.isfile(clean_path):
                raise FileNotFoundError(f"CSV file not found: {clean_path}")
            df = pd.read_csv(clean_path)
        else:
            df = generate_booking_housing_data(cfg["num_samples"], cfg["random_seed"])

        result = train_and_evaluate(df, test_size=cfg["test_size"], random_seed=cfg["random_seed"])
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        print(f"MSE: {result['mse']} | Slope: {result['slope']} | Intercept: {result['intercept']} | Time: {elapsed_ms} ms")
        return 0
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        print(f"Error ({elapsed_ms} ms): {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
