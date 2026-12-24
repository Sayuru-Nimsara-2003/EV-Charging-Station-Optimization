
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import randint, uniform, loguniform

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

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    if data["timestamp"].duplicated().any():
        raise ValueError(
            "Historical dataset contains duplicate timestamps."
        )

    numeric_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c",
        "ev_arrivals",
        "active_ev_sessions"
    ]

    missing_columns = [
        column for column in numeric_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required dataset columns: {missing_columns}"
        )

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    if data[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found in required columns."
        )

    if not np.isfinite(
        data[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Infinite values found in required columns."
        )

    if (
        data[
            ["solar_generation_kwh", "ev_demand_kwh"]
        ] < 0
    ).any().any():
        raise ValueError(
            "Negative solar generation or EV demand found."
        )

    if (
        data[
            ["ev_arrivals", "active_ev_sessions"]
        ] < 0
    ).any().any():
        raise ValueError(
            "Negative EV arrivals or active sessions found."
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

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    required_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c",
        "ev_arrivals",
        "active_ev_sessions"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required feature columns: {missing_columns}"
        )

    if len(data) <= 168:
        raise ValueError(
            "At least 169 hourly observations are required "
            "for seven-day historical features."
        )

    if data["timestamp"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps found."
        )

    if not data["timestamp"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Feature engineering requires continuous hourly observations."
        )

    numeric_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c",
        "ev_arrivals",
        "active_ev_sessions"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    if data[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found during feature engineering."
        )

    # --------------------------------------------------------
    # Calendar features
    # --------------------------------------------------------

    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["day_of_year"] = data["timestamp"].dt.dayofyear

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # --------------------------------------------------------
    # Cyclical time features
    # --------------------------------------------------------

    data["hour_sin"] = np.sin(
        2 * np.pi * data["hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["hour"] / 24
    )

    data["day_of_week_sin"] = np.sin(
        2 * np.pi * data["day_of_week"] / 7
    )

    data["day_of_week_cos"] = np.cos(
        2 * np.pi * data["day_of_week"] / 7
    )

    # --------------------------------------------------------
    # Solar lag features
    # --------------------------------------------------------

    for lag in [1, 2, 24]:
        data[f"solar_generation_kwh_lag_{lag}"] = (
            data["solar_generation_kwh"].shift(lag)
        )

    # --------------------------------------------------------
    # EV demand lag features
    # --------------------------------------------------------

    for lag in [1, 2, 3, 24, 48, 168]:
        data[f"ev_demand_kwh_lag_{lag}"] = (
            data["ev_demand_kwh"].shift(lag)
        )

    # --------------------------------------------------------
    # Solar rolling features
    # --------------------------------------------------------

    data["solar_generation_kwh_rolling_mean_24"] = (
        data["solar_generation_kwh"]
        .shift(1)
        .rolling(
            window=24,
            min_periods=24
        )
        .mean()
    )

    # --------------------------------------------------------
    # EV demand rolling features
    # --------------------------------------------------------

    shifted_demand = (
        data["ev_demand_kwh"].shift(1)
    )

    data["ev_demand_kwh_rolling_mean_6"] = (
        shifted_demand
        .rolling(window=6, min_periods=6)
        .mean()
    )

    data["ev_demand_kwh_rolling_mean_24"] = (
        shifted_demand
        .rolling(window=24, min_periods=24)
        .mean()
    )

    data["ev_demand_kwh_rolling_std_6"] = (
        shifted_demand
        .rolling(window=6, min_periods=6)
        .std()
    )

    # --------------------------------------------------------
    # Historical EV arrivals and occupancy features
    # --------------------------------------------------------

    # Shift by 24 hours before calculating rolling statistics.
    # This ensures all activity features remain available
    # throughout a 24-hour forecasting horizon.

    for column in [
        "ev_arrivals",
        "active_ev_sessions"
    ]:
        for lag in [24, 48, 168]:
            data[f"{column}_lag_{lag}"] = (
                data[column].shift(lag)
            )

        shifted_activity = data[column].shift(24)

        data[f"{column}_rolling_mean_6"] = (
            shifted_activity
            .rolling(window=6, min_periods=6)
            .mean()
        )

        data[f"{column}_rolling_mean_24"] = (
            shifted_activity
            .rolling(window=24, min_periods=24)
            .mean()
        )

        data[f"{column}_rolling_std_6"] = (
            shifted_activity
            .rolling(window=6, min_periods=6)
            .std()
        )

    # --------------------------------------------------------
    # Lagged weather features
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Remove initial warm-up rows
    # --------------------------------------------------------

    data = data.dropna().reset_index(drop=True)

    # --------------------------------------------------------
    # Solar forecasting features
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # EV demand forecasting features
    # --------------------------------------------------------

    ev_features = [
        "hour",
        "day_of_week",
        "day_of_year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",

        "ev_demand_kwh_lag_1",
        "ev_demand_kwh_lag_2",
        "ev_demand_kwh_lag_3",
        "ev_demand_kwh_lag_24",
        "ev_demand_kwh_lag_48",
        "ev_demand_kwh_lag_168",

        "ev_demand_kwh_rolling_mean_6",
        "ev_demand_kwh_rolling_mean_24",
        "ev_demand_kwh_rolling_std_6",

        "ev_arrivals_lag_24",
        "ev_arrivals_lag_48",
        "ev_arrivals_lag_168",
        "ev_arrivals_rolling_mean_6",
        "ev_arrivals_rolling_mean_24",
        "ev_arrivals_rolling_std_6",

        "active_ev_sessions_lag_24",
        "active_ev_sessions_lag_48",
        "active_ev_sessions_lag_168",
        "active_ev_sessions_rolling_mean_6",
        "active_ev_sessions_rolling_mean_24",
        "active_ev_sessions_rolling_std_6"
    ]

    missing_features = [
        column
        for column in solar_features + ev_features
        if column not in data.columns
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
    warmup_samples=168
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

    if warmup_samples < 168:
        raise ValueError(
            "Warm-up must be at least 168 hours "
            "for the seven-day lag features."
        )

    train_end = (
        train_samples - warmup_samples
    )

    validation_end = (
        train_samples
        + validation_samples
        - warmup_samples
    )

    if train_end <= 0 or validation_end <= train_end:
        raise ValueError(
            "Invalid chronological split configuration."
        )

    train = data.iloc[:train_end].copy()

    validation = data.iloc[
        train_end:validation_end
    ].copy()

    test = data.iloc[validation_end:].copy()

    if min(
        len(train),
        len(validation),
        len(test)
    ) == 0:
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
    n_iter=150,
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
        "n_estimators": randint(150, 701),
        "max_depth": [
            None, 8, 12, 16, 20, 25, 30, 40, 50
        ],
        "min_samples_split": randint(2, 21),
        "min_samples_leaf": randint(1, 11),
        "max_features": uniform(0.4, 0.6),
        "max_leaf_nodes": [
            None, 20, 40, 60, 80, 120, 160, 240, 320
        ],
        "bootstrap": [True, False],
        "criterion": [
            "squared_error",
            "absolute_error"
        ],
        "ccp_alpha": loguniform(1e-8, 1e-2),
        "min_impurity_decrease": loguniform(1e-9, 1e-4)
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
        return_train_score=True,
        error_score="raise"
    )


# ============================================================
# Model evaluation
# ============================================================

def calculate_metrics(actual, predicted, baseline):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    return {
        "mae": mean_absolute_error(
            actual, predicted
        ),
        "rmse": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "r2": r2_score(
            actual, predicted
        ),
        "baseline_mae": mean_absolute_error(
            actual, baseline
        ),
        "baseline_rmse": np.sqrt(
            mean_squared_error(actual, baseline)
        ),
        "baseline_r2": r2_score(
            actual, baseline
        )
    }


def evaluate_model(
    model,
    data,
    feature_columns,
    target_column
):
    actual = data[target_column].to_numpy(
        dtype=float
    )

    predicted = np.maximum(
        model.predict(data[feature_columns]),
        0.0
    )

    baseline = data[
        f"{target_column}_lag_24"
    ].to_numpy(dtype=float)

    metrics = calculate_metrics(
        actual,
        predicted,
        baseline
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

        cloud_cover = float(
            previous["cloud_cover"]
        )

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

    future_timestamps = pd.DatetimeIndex(
        pd.to_datetime(future_timestamps)
    )

    if len(future_timestamps) != 24:
        raise ValueError(
            "Exactly 24 future timestamps are required."
        )

    if len(history) < 168:
        raise ValueError(
            "At least 168 historical observations are required."
        )

    if not future_timestamps.is_monotonic_increasing:
        raise ValueError(
            "Future timestamps must be in chronological order."
        )

    if future_timestamps.has_duplicates:
        raise ValueError(
            "Future timestamps contain duplicates."
        )

    if not future_timestamps.to_series().diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Future timestamps must be continuous hourly observations."
        )

    last_timestamp = history["timestamp"].iloc[-1]

    if future_timestamps[0] != (
        last_timestamp + pd.Timedelta(hours=1)
    ):
        raise ValueError(
            "The first future timestamp must immediately follow history."
        )

    if not history["timestamp"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "History must contain continuous hourly observations."
        )

    required_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "irradiance_w_m2",
        "cloud_cover",
        "ambient_temperature_c",
        "ev_arrivals",
        "active_ev_sessions"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in history.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing historical forecasting columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Weather estimation
    # --------------------------------------------------------

    weather = estimate_future_weather(
        history,
        future_timestamps
    )

    # --------------------------------------------------------
    # Historical values used by recursive forecasting
    # --------------------------------------------------------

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

    # Historical arrivals and occupancy indexed by timestamp.
    historical_reference = history.set_index(
        "timestamp"
    )

    output = []

    # --------------------------------------------------------
    # Recursive forecasting loop
    # --------------------------------------------------------

    for i, timestamp in enumerate(future_timestamps):
        hour = int(timestamp.hour)
        day_of_week = int(timestamp.dayofweek)
        day_of_year = int(timestamp.dayofyear)

        is_weekend = int(
            day_of_week >= 5
        )

        weather_row = weather.iloc[i]

        # ----------------------------------------------------
        # Solar features
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # EV demand features
        # ----------------------------------------------------

        ev_row = {
            "hour": hour,
            "day_of_week": day_of_week,
            "day_of_year": day_of_year,
            "is_weekend": is_weekend,

            "hour_sin": np.sin(
                2 * np.pi * hour / 24
            ),

            "hour_cos": np.cos(
                2 * np.pi * hour / 24
            ),

            "day_of_week_sin": np.sin(
                2 * np.pi * day_of_week / 7
            ),

            "day_of_week_cos": np.cos(
                2 * np.pi * day_of_week / 7
            ),

            "ev_demand_kwh_lag_1": ev_history[-1],
            "ev_demand_kwh_lag_2": ev_history[-2],
            "ev_demand_kwh_lag_3": ev_history[-3],
            "ev_demand_kwh_lag_24": ev_history[-24],
            "ev_demand_kwh_lag_48": ev_history[-48],
            "ev_demand_kwh_lag_168": ev_history[-168],

            "ev_demand_kwh_rolling_mean_6": float(
                np.mean(ev_history[-6:])
            ),

            "ev_demand_kwh_rolling_mean_24": float(
                np.mean(ev_history[-24:])
            ),

            "ev_demand_kwh_rolling_std_6": float(
                np.std(ev_history[-6:], ddof=1)
            )
        }

        # ----------------------------------------------------
        # Historical arrival and occupancy features
        # ----------------------------------------------------

        for column in [
            "ev_arrivals",
            "active_ev_sessions"
        ]:
            # Historical lags
            for lag in [24, 48, 168]:
                reference_timestamp = (
                    timestamp - pd.Timedelta(hours=lag)
                )

                if reference_timestamp not in historical_reference.index:
                    raise ValueError(
                        f"Missing historical {column} reference "
                        f"for {reference_timestamp}."
                    )

                reference_value = historical_reference.loc[
                    reference_timestamp, column
                ]

                ev_row[f"{column}_lag_{lag}"] = float(
                    reference_value
                )

            # Historical rolling features.
            # These use only observations from at least 24 hours ago.
            for window in [6, 24]:
                reference_timestamps = [
                    timestamp - pd.Timedelta(
                        hours=24 + offset
                    )
                    for offset in range(window)
                ]

                if not all(
                    reference in historical_reference.index
                    for reference in reference_timestamps
                ):
                    raise ValueError(
                        f"Insufficient historical {column} "
                        f"observations for rolling window."
                    )

                values = historical_reference.loc[
                    reference_timestamps,
                    column
                ].to_numpy(dtype=float)

                ev_row[
                    f"{column}_rolling_mean_{window}"
                ] = float(
                    np.mean(values)
                )

                if window == 6:
                    ev_row[
                        f"{column}_rolling_std_6"
                    ] = float(
                        np.std(values, ddof=1)
                    )

        # ----------------------------------------------------
        # Prepare model inputs
        # ----------------------------------------------------

        solar_input = pd.DataFrame(
            [solar_row]
        )[solar_features]

        ev_input = pd.DataFrame(
            [ev_row]
        )[ev_features]

        # ----------------------------------------------------
        # Solar prediction
        # ----------------------------------------------------

        solar_prediction = float(
            np.clip(
                solar_model.predict(solar_input)[0],
                0.0,
                solar_capacity_kwh
            )
        )

        # Enforce zero generation outside daylight hours.
        if hour < 6 or hour >= 18:
            solar_prediction = 0.0

        # ----------------------------------------------------
        # EV demand prediction
        # ----------------------------------------------------

        ev_prediction = float(
            np.clip(
                ev_model.predict(ev_input)[0],
                0.0,
                ev_capacity_kwh
            )
        )

        # ----------------------------------------------------
        # Update recursive histories
        # ----------------------------------------------------

        solar_history.append(
            solar_prediction
        )

        ev_history.append(
            ev_prediction
        )

        irradiance_history.append(
            float(weather_row["irradiance_w_m2"])
        )

        cloud_history.append(
            float(weather_row["cloud_cover"])
        )

        temp_history.append(
            float(weather_row["ambient_temperature_c"])
        )

        # ----------------------------------------------------
        # Store forecast
        # ----------------------------------------------------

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
