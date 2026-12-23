
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from config import system_config as cfg
except ImportError:
    cfg = None


# ============================================================
# Column normalisation
# ============================================================

def _get_column(data, candidates, description):
    normalised = {
        str(column).strip().lower(): column
        for column in data.columns
    }

    for candidate in candidates:
        match = normalised.get(candidate.strip().lower())
        if match is not None:
            return match

    raise ValueError(
        f"Could not find {description}. "
        f"Expected one of: {candidates}. "
        f"Available columns: {list(data.columns)}"
    )


def _normalise_columns(data):
    data = data.copy()

    aliases = {
        "timestamp": [
            "timestamp", "datetime", "date_time"
        ],
        "solar_generation_kwh": [
            "solar_generation_kwh", "pv_generation_kwh"
        ],
        "ev_demand_kwh": [
            "ev_demand_kwh", "ev_charging_demand_kwh"
        ],
        "irradiance_w_m2": [
            "irradiance_w_m2",
            "solar_irradiance_w_m2",
            "solar_irradiance_wm2",
            "irradiance"
        ],
        "cloud_cover": [
            "cloud_cover", "cloud_cover_fraction"
        ],
        "ambient_temperature_c": [
            "ambient_temperature_c",
            "ambient_temp_c",
            "temperature_c"
        ]
    }

    rename_map = {}

    for standard_name, candidates in aliases.items():
        source_name = _get_column(
            data, candidates, standard_name
        )

        if source_name != standard_name:
            rename_map[source_name] = standard_name

    data = data.rename(columns=rename_map)

    duplicated = data.columns[data.columns.duplicated()].tolist()

    if duplicated:
        raise ValueError(
            f"Duplicate columns after normalisation: {duplicated}"
        )

    return data


# ============================================================
# Historical dataset loading
# ============================================================

def load_historical_data(data_path):
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {data_path}"
        )

    data = pd.read_csv(data_path)
    data = _normalise_columns(data)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="raise"
    )

    data = data.sort_values("timestamp").reset_index(drop=True)

    if data["timestamp"].duplicated().any():
        raise ValueError(
            "Historical dataset contains duplicate timestamps."
        )

    numeric_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    if data[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found in required columns."
        )

    return data


# ============================================================
# Feature engineering
# ============================================================

def create_features(data):
    data = _normalise_columns(data)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="raise"
    )

    data = data.sort_values("timestamp").reset_index(drop=True)

    if len(data) <= 24:
        raise ValueError(
            "At least 25 hourly observations are required."
        )

    if data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    # Calendar / diurnal features
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["day_of_year"] = data["timestamp"].dt.dayofyear
    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Lag and rolling-window features for targets
    for target in [
        "solar_generation_kwh",
        "ev_demand_kwh"
    ]:
        for lag in [1, 2, 24]:
            data[f"{target}_lag_{lag}"] = (
                data[target].shift(lag)
            )

        data[f"{target}_rolling_mean_24"] = (
            data[target]
            .shift(1)
            .rolling(window=24, min_periods=24)
            .mean()
        )

    # Leak-free lagged weather features
    for weather_col in [
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c"
    ]:
        data[f"{weather_col}_lag_1"] = (
            data[weather_col].shift(1)
        )
        data[f"{weather_col}_lag_24"] = (
            data[weather_col].shift(24)
        )

    # Remove initial warmup rows
    data = data.dropna().reset_index(drop=True)

    # Solar forecasting features
    solar_features = [
        "hour",
        "day_of_week",
        "day_of_year",
        "is_weekend",
        "irradiance_w_m2_lag_1",
        "irradiance_w_m2_lag_24",
        "cloud_cover_lag_1",
        "cloud_cover_lag_24",
        "ambient_temperature_c_lag_1",
        "ambient_temperature_c_lag_24",
        "solar_generation_kwh_lag_1",
        "solar_generation_kwh_lag_2",
        "solar_generation_kwh_lag_24",
        "solar_generation_kwh_rolling_mean_24"
    ]

    # EV demand forecasting features
    ev_features = [
        "hour",
        "day_of_week",
        "day_of_year",
        "is_weekend",
        "ev_demand_kwh_lag_1",
        "ev_demand_kwh_lag_2",
        "ev_demand_kwh_lag_24",
        "ev_demand_kwh_rolling_mean_24"
    ]

    missing_features = [
        col for col in solar_features + ev_features
        if col not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing engineered features: {missing_features}"
        )

    return data, solar_features, ev_features


# ============================================================
# Chronological splitting
# ============================================================

def chronological_split(
    data,
    train_samples=None,
    validation_samples=None,
    warmup_samples=24
):
    if cfg is not None:
        if train_samples is None:
            train_samples = cfg.TRAIN_SAMPLES

        if validation_samples is None:
            validation_samples = cfg.VALIDATION_SAMPLES

    if train_samples is None:
        train_samples = 60 * 24

    if validation_samples is None:
        validation_samples = 15 * 24

    train_end = train_samples - warmup_samples

    validation_end = (
        train_samples
        + validation_samples
        - warmup_samples
    )

    train = data.iloc[:train_end].copy()

    validation = data.iloc[
        train_end:validation_end
    ].copy()

    test = data.iloc[validation_end:].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(
            "An empty chronological split was produced. "
            "Check dataset size and split configuration."
        )

    return train, validation, test


# ============================================================
# Hyperparameter tuning
# ============================================================

def create_search(
    model_seed=None,
    n_iter=20,
    cv_splits=4,
    n_jobs=-1
):
    if model_seed is None:
        model_seed = (
            cfg.RANDOM_SEED if cfg is not None else 42
        )

    estimator = RandomForestRegressor(
        random_state=model_seed,
        n_jobs=1
    )

    parameter_distributions = {
        "n_estimators": [100, 150, 200, 300, 500],
        "max_depth": [8, 12, 16, 20, None],
        "min_samples_split": [2, 4, 6, 8, 10],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": [0.6, 0.8, 0.9, 1.0],
        "bootstrap": [True, False]
    }

    return RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_distributions,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=cv_splits),
        random_state=model_seed,
        n_jobs=n_jobs,
        verbose=1,
        refit=True,
        return_train_score=True
    )


# ============================================================
# Model evaluation
# ============================================================

def calculate_metrics(actual, predicted, baseline):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "r2": r2_score(actual, predicted),
        "baseline_mae": mean_absolute_error(
            actual, baseline
        ),
        "baseline_rmse": np.sqrt(
            mean_squared_error(actual, baseline)
        ),
        "baseline_r2": r2_score(actual, baseline)
    }


def evaluate_model(
    model,
    data,
    feature_columns,
    target_column
):
    actual = data[target_column].to_numpy(dtype=float)

    predicted = np.maximum(
        model.predict(data[feature_columns]),
        0.0
    )

    baseline = data[
        f"{target_column}_lag_24"
    ].to_numpy(dtype=float)

    metrics = calculate_metrics(
        actual, predicted, baseline
    )

    return metrics, predicted


# ============================================================
# Future weather persistence estimation
# ============================================================

def estimate_future_weather(history, future_timestamps):
    history = _normalise_columns(history)

    history["timestamp"] = pd.to_datetime(
        history["timestamp"], errors="raise"
    )

    history = history.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    previous_day = history.tail(24).copy()

    if len(previous_day) < 24:
        raise ValueError(
            "At least 24 historical observations are required."
        )

    previous_day["hour"] = (
        previous_day["timestamp"].dt.hour
    )

    if previous_day["hour"].duplicated().any():
        raise ValueError(
            "The last 24 observations must contain one "
            "observation for each hour."
        )

    previous_day = previous_day.set_index("hour")

    rows = []

    for timestamp in pd.to_datetime(future_timestamps):
        hour = timestamp.hour
        previous = previous_day.loc[hour]

        cloud_cover = float(previous["cloud_cover"])
        temperature = float(
            previous["ambient_temperature_c"]
        )

        daylight_factor = max(
            0.0,
            np.sin(np.pi * (hour - 6) / 12)
        )

        irradiance = (
            900.0
            * daylight_factor
            * (1.0 - 0.75 * cloud_cover)
        )

        irradiance = float(
            np.clip(irradiance, 0.0, 1000.0)
        )

        rows.append({
            "timestamp": timestamp,
            "irradiance_w_m2": irradiance,
            "cloud_cover": cloud_cover,
            "ambient_temperature_c": temperature
        })

    return pd.DataFrame(rows)


# ============================================================
# Recursive 24-hour forecasting
# ============================================================

def forecast_next_24_hours(
    solar_model,
    ev_model,
    history,
    future_timestamps,
    solar_features,
    ev_features,
    solar_capacity_kwh=None,
    ev_capacity_kwh=None
):
    if solar_capacity_kwh is None:
        solar_capacity_kwh = (
            cfg.PV_INVERTER_CAPACITY_KW * cfg.TIME_STEP_HOURS
            if cfg is not None else 60.0
        )

    if ev_capacity_kwh is None:
        ev_capacity_kwh = (
            cfg.TOTAL_EV_CHARGING_OUTPUT_KW * cfg.TIME_STEP_HOURS
            if cfg is not None else 164.0
        )

    history = _normalise_columns(history)

    history["timestamp"] = pd.to_datetime(
        history["timestamp"], errors="raise"
    )

    history = history.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    future_timestamps = pd.to_datetime(
        future_timestamps
    )

    if len(future_timestamps) != 24:
        raise ValueError(
            "Exactly 24 future timestamps are required."
        )

    if len(history) < 24:
        raise ValueError(
            "At least 24 historical observations are required."
        )

    if not future_timestamps.is_monotonic_increasing:
        raise ValueError(
            "Future timestamps must be in chronological order."
        )

    weather = estimate_future_weather(
        history, future_timestamps
    )

    solar_history = (
        history["solar_generation_kwh"]
        .astype(float)
        .tolist()
    )

    ev_history = (
        history["ev_demand_kwh"]
        .astype(float)
        .tolist()
    )

    irradiance_history = (
        history["irradiance_w_m2"]
        .astype(float)
        .tolist()
    )

    cloud_history = (
        history["cloud_cover"]
        .astype(float)
        .tolist()
    )

    temp_history = (
        history["ambient_temperature_c"]
        .astype(float)
        .tolist()
    )

    output = []

    for i, timestamp in enumerate(future_timestamps):
        hour = int(timestamp.hour)
        day_of_week = int(timestamp.dayofweek)
        day_of_year = int(timestamp.dayofyear)
        is_weekend = int(day_of_week >= 5)

        weather_row = weather.iloc[i]

        solar_row = {
            "hour": hour,
            "day_of_week": day_of_week,
            "day_of_year": day_of_year,
            "is_weekend": is_weekend,
            "irradiance_w_m2_lag_1": irradiance_history[-1],
            "irradiance_w_m2_lag_24": irradiance_history[-24],
            "cloud_cover_lag_1": cloud_history[-1],
            "cloud_cover_lag_24": cloud_history[-24],
            "ambient_temperature_c_lag_1": temp_history[-1],
            "ambient_temperature_c_lag_24": temp_history[-24],
            "solar_generation_kwh_lag_1": solar_history[-1],
            "solar_generation_kwh_lag_2": solar_history[-2],
            "solar_generation_kwh_lag_24": solar_history[-24],
            "solar_generation_kwh_rolling_mean_24": float(
                np.mean(solar_history[-24:])
            )
        }

        ev_row = {
            "hour": hour,
            "day_of_week": day_of_week,
            "day_of_year": day_of_year,
            "is_weekend": is_weekend,
            "ev_demand_kwh_lag_1": ev_history[-1],
            "ev_demand_kwh_lag_2": ev_history[-2],
            "ev_demand_kwh_lag_24": ev_history[-24],
            "ev_demand_kwh_rolling_mean_24": float(
                np.mean(ev_history[-24:])
            )
        }

        solar_input = pd.DataFrame(
            [solar_row]
        )[solar_features]

        ev_input = pd.DataFrame(
            [ev_row]
        )[ev_features]

        solar_prediction = float(
            np.clip(
                solar_model.predict(solar_input)[0],
                0.0,
                solar_capacity_kwh
            )
        )

        # Enforce zero generation outside daylight hours
        if hour < 6 or hour >= 18:
            solar_prediction = 0.0

        ev_prediction = float(
            np.clip(
                ev_model.predict(ev_input)[0],
                0.0,
                ev_capacity_kwh
            )
        )

        # Update recursive histories
        solar_history.append(solar_prediction)
        ev_history.append(ev_prediction)

        irradiance_history.append(
            float(weather_row["irradiance_w_m2"])
        )

        cloud_history.append(
            float(weather_row["cloud_cover"])
        )

        temp_history.append(
            float(weather_row["ambient_temperature_c"])
        )

        output.append({
            "timestamp": timestamp,
            "solar_generation_forecast_kwh": solar_prediction,
            "ev_demand_forecast_kwh": ev_prediction,
            "forecast_irradiance_w_m2": float(
                weather_row["irradiance_w_m2"]
            ),
            "forecast_cloud_cover": float(
                weather_row["cloud_cover"]
            ),
            "forecast_ambient_temperature_c": float(
                weather_row["ambient_temperature_c"]
            )
        })

    return pd.DataFrame(output)
