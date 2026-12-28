# Machine Learning Forecasting Utilities (`forecasting_utils.py`)

## 1. Module Overview & Architectural Role

`forecasting_utils.py` is the core Machine Learning pipeline module for the **EV Charging Station Energy Management System (EMS)**. Within the hierarchical microgrid control architecture, the rolling-horizon Genetic Algorithm (GA) optimizer requires 24-hour-ahead trajectories of both **renewable supply (Solar PV generation)** and **station electrical load (EV charging demand)** to schedule battery energy storage (BESS) charging/discharging, utility grid power imports, and backup diesel generator dispatch under Sri Lankan time-of-use (**PUCSL EVC-2**) electricity tariffs.

Rather than relying on static historical averages or brittle single-step models, this module provides a complete, leakage-free time-series forecasting toolkit that supports:

1. **Schema-Resilient Data Ingestion & Validation:** Normalises column names and enforces strict chronological, numerical, and physical bounds on historical time-series logs.
2. **Causal Temporal Feature Engineering:** Constructs strictly leak-free lagged, rolling-window, and cyclical features over a 7-day (`168`-hour) lookback horizon.
3. **Chronological Data Partitioning:** Splits historical data into sequential training, validation, and test blocks without random shuffling.
4. **Time-Series Cross-Validated Hyperparameter Optimization:** Uses expanding-window cross-validation (`TimeSeriesSplit`) with randomized search across 10 Random Forest hyperparameters.
5. **Baseline Benchmarking:** Evaluates model accuracy (**MAE**, **RMSE**, **R²**) directly against a 24-hour seasonal persistence benchmark.
6. **Recursive 24-Hour Multi-Step Inference:** Generates physically bounded 24-hour forecasts at every simulation step using an autoregressive feedback loop coupled with a diurnal persistence weather estimator.

---

## 2. Imports & Optional Configuration Fallback

```python
try:
    from config import system_config as cfg
except ImportError:
    cfg = None
```

- **Core Scientific & ML Stack:** Uses `pathlib.Path` for cross-platform file handling, `numpy` and `pandas` for vectorized time-series operations, `scikit-learn` (`RandomForestRegressor`, `RandomizedSearchCV`, `TimeSeriesSplit`, regression metrics), and `scipy.stats` (`randint`, `uniform`, `loguniform`) for continuous/discrete hyperparameter sampling distributions.
- **Decoupled Config Pattern:** Attempts to import `config.system_config as cfg` to read project-wide constants (`TRAIN_SAMPLES`, `VALIDATION_SAMPLES`, `RANDOM_SEED`, `PV_INVERTER_CAPACITY_KW`, `TOTAL_EV_CHARGING_OUTPUT_KW`, `TIME_STEP_HOURS`). If `config` is unavailable (e.g., during standalone unit testing), `cfg` gracefully falls back to `None` and functions use explicit default values (`60 * 24`, `15 * 24`, `42`, `60.0`, `164.0`).

---

## 3. Detailed Function-by-Function Reference

### 3.1 `_get_column(data, candidates, description)`

- **Type:** Internal helper function
- **Parameters:**
  - `data` (`pd.DataFrame`): Input dataframe whose columns are being inspected.
  - `candidates` (`list[str]`): Ordered list of acceptable column name variations.
  - `description` (`str`): Human-readable field label used in error messages.
- **Returns:** `str` — The exact matching column name present in `data.columns`.

**How It Works:**

Builds a case-insensitive, whitespace-stripped lookup dictionary (`{str(col).strip().lower(): col}`) from `data.columns` and iterates through `candidates` in priority order. If no candidate matches, it raises a `ValueError` listing both the expected aliases and the actual columns found in the dataframe.

### 3.2 `_normalise_columns(data)`

- **Type:** Internal helper function
- **Parameters:** `data` (`pd.DataFrame`)
- **Returns:** `pd.DataFrame` — A copy of `data` with standardized column names.

**How It Works:**

Resolves six core dataset columns against known naming variations so that CSVs from different generators or logs work seamlessly.

| Canonical Name | Accepted Input Aliases | Physical Quantity |
|---|---|---|
| `timestamp` | `timestamp`, `datetime`, `date_time` | Hourly observation timestamp |
| `solar_generation_kwh` | `solar_generation_kwh`, `pv_generation_kwh` | AC solar PV energy generated (kWh) |
| `ev_demand_kwh` | `ev_demand_kwh`, `ev_charging_demand_kwh` | Total station EV charging energy drawn (kWh) |
| `irradiance_w_m2` | `irradiance_w_m2`, `solar_irradiance_w_m2`, `solar_irradiance_wm2`, `irradiance` | Global horizontal solar irradiance (W/m²) |
| `cloud_cover` | `cloud_cover`, `cloud_cover_fraction` | Fractional cloud cover (0.0–1.0) |
| `ambient_temperature_c` | `ambient_temperature_c`, `ambient_temp_c`, `temperature_c` | Ambient air temperature (°C) |

**Safety Guard:**

After applying `data.rename(columns=rename_map)`, checks `data.columns.duplicated()` and raises a `ValueError` if two source columns collapse into the same canonical name.

### 3.3 `load_historical_data(data_path)`

- **Type:** Public data-ingestion function
- **Parameters:** `data_path` (`str | Path`) — Filesystem path to `historical_hourly.csv`.
- **Returns:** `pd.DataFrame` — Cleaned, chronologically sorted, and validated historical dataset.

**Step-by-Step Execution:**

1. **File Existence Check:** Converts `data_path` to a `Path` object and raises `FileNotFoundError` if missing.
2. **Ingestion & Timestamp Sorting:** Reads the CSV, normalises column names via `_normalise_columns()`, parses `timestamp` via `pd.to_datetime(..., errors="raise")`, sorts ascending by timestamp, and resets the index.
3. **Duplicate Timestamp Guard:** Raises `ValueError` if `data["timestamp"].duplicated().any()` is `True`.
4. **Required Numeric Schema Validation:** Verifies the presence of all seven core numeric series:
   - `solar_generation_kwh`
   - `ev_demand_kwh`
   - `irradiance_w_m2`
   - `cloud_cover`
   - `ambient_temperature_c`
   - `ev_arrivals`
   - `active_ev_sessions`
5. **Numeric Coercion & Finiteness Checks:** Coerces each required column with `pd.to_numeric(..., errors="coerce")`, raising `ValueError` if any `NaN` values appear or if `np.isfinite(...)` detects `inf` / `-inf`.
6. **Physical Non-Negativity Assertions:** Rejects datasets containing negative values (`< 0`) in `solar_generation_kwh`, `ev_demand_kwh`, `ev_arrivals`, or `active_ev_sessions`.

### 3.4 `create_features(data)`

- **Type:** Public feature-engineering function
- **Parameters:** `data` (`pd.DataFrame`) — Hourly historical observations.
- **Returns:** `tuple[pd.DataFrame, list[str], list[str]]` — `(engineered_data, solar_features, ev_features)`.

#### Pre-Flight Data Integrity Checks

Before computing any features, `create_features()` enforces three structural guarantees:

- **Minimum History Length:** Requires `len(data) > 168` (at least 169 rows) so that 7-day (`168`-hour) lags produce at least one complete non-NaN training row.
- **No Duplicate Timestamps:** Rejects duplicate timestamps.
- **Strict Hourly Continuity:** Checks `data["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()` to ensure there are no missing hours or irregular intervals. If any gap exists, lag indices (`shift(24)`, `shift(168)`) would silently misalign in real time, so a `ValueError` is raised immediately.

#### Anti-Leakage Architecture

Every engineered predictor obeys strict operational causality so offline training matches online 24-hour recursive inference:

1. **No Concurrent Weather Leakage:** Target-hour weather (`irradiance_w_m2(t)`, `cloud_cover(t)`, `ambient_temperature_c(t)`) is excluded; only `lag_1` (`t-1`) and `lag_24` (`t-24`) weather values are permitted.
2. **1-Hour Shifted Rolling Windows:** All rolling means and standard deviations on target variables apply `.shift(1)` prior to `.rolling(...)` so target `y(t)` is never averaged into its own feature vector.
3. **24-Hour Shifted Station Activity:** Auxiliary station traffic variables (`ev_arrivals` and `active_ev_sessions`) are **not** predicted by auxiliary ML models during the 24-hour forecast loop. Instead, all lags (`24`, `48`, `168`) and rolling statistics (`rolling_mean_6`, `rolling_mean_24`, `rolling_std_6`) on these two series are computed after `.shift(24)`. Because they look back at least 24 hours, every single arrival and occupancy feature remains observable from ground-truth history across all 24 forecast steps (`h = 1 ... 24`).

#### Engineered Feature Groups

**1. Calendar Features (4 features)**

- `hour` (0–23)
- `day_of_week` (0–6)
- `day_of_year` (1–365)
- `is_weekend` (1 if Saturday/Sunday, otherwise 0)

**2. Cyclical Time Encodings (4 features — used by EV model)**

- `hour_sin` = sin(2π × hour / 24)
- `hour_cos` = cos(2π × hour / 24)
- `day_of_week_sin` = sin(2π × day_of_week / 7)
- `day_of_week_cos` = cos(2π × day_of_week / 7)

These preserve circular adjacency across midnight (`23:00` → `00:00`) and weekly continuity across Sunday → Monday.

**3. Solar PV Autoregressive & Rolling Features (4 features)**

- `solar_generation_kwh_lag_1`
- `solar_generation_kwh_lag_2`
- `solar_generation_kwh_lag_24`
- `solar_generation_kwh_rolling_mean_24` — mean over `[t-24, t-1]`.

**4. Lagged Weather Features (6 features — used by Solar model)**

- `irradiance_w_m2_lag_1`, `irradiance_w_m2_lag_24`
- `cloud_cover_lag_1`, `cloud_cover_lag_24`
- `ambient_temperature_c_lag_1`, `ambient_temperature_c_lag_24`

**5. EV Demand Autoregressive & Rolling Features (9 features)**

- Short-term momentum lags: `ev_demand_kwh_lag_1`, `lag_2`, `lag_3`.
- Periodic diurnal/weekly lags: `ev_demand_kwh_lag_24`, `lag_48`, `lag_168`.
- Shifted rolling statistics:
  - `ev_demand_kwh_rolling_mean_6`
  - `ev_demand_kwh_rolling_mean_24`
  - `ev_demand_kwh_rolling_std_6`

These capture multi-hour charging sessions, recurring daily/weekly demand patterns, and intra-day surge volatility.

**6. 24-Hour Shifted Station Activity Features (12 features — used by EV model)**

For both `ev_arrivals` and `active_ev_sessions`:

- `lag_24`
- `lag_48`
- `lag_168`
- `rolling_mean_6`
- `rolling_mean_24`
- `rolling_std_6`

All features are computed using `data[column].shift(24)` to ensure their availability throughout the recursive forecast horizon.

**Final Feature Output:**

After dropping the initial 168 warm-up rows using `data.dropna().reset_index(drop=True)`, the function returns:

- **Solar features (14 columns):** 4 calendar features, 6 lagged weather features, 3 solar lag features, and 1 solar rolling feature.
- **EV features (29 columns):** 4 calendar features, 4 cyclical time features, 6 EV demand lags, 3 EV demand rolling features, 6 arrival activity features, and 6 active session occupancy features.

### 3.5 `chronological_split(data, train_samples=None, validation_samples=None, warmup_samples=168)`

- **Type:** Public dataset-splitting function
- **Parameters:**
  - `data` (`pd.DataFrame`): Post-warm-up engineered dataframe returned by `create_features()`.
  - `train_samples` (`int | None`): Raw training sample count before warm-up subtraction (defaults to `cfg.TRAIN_SAMPLES = 1440`).
  - `validation_samples` (`int | None`): Validation sample count (defaults to `cfg.VALIDATION_SAMPLES = 360`).
  - `warmup_samples` (`int`): Number of initial rows dropped during feature engineering (must be at least 168; default 168).
- **Returns:** `tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` — `(train, validation, test)`.

**How It Works:**

Computes exact slice indices accounting for the warm-up offset so validation and test boundaries align with exact calendar days in the original dataset:

- `train_end = train_samples - warmup_samples`
  - 1440 − 168 = 1272 rows (Days 8–60).
- `validation_end = train_samples + validation_samples - warmup_samples`
  - 1440 + 360 − 168 = 1632 rows (Days 61–75).
- `test = data.iloc[validation_end:]`
  - 360 rows (Days 76–90).

Validates that none of the three splits is empty before returning.

### 3.6 `create_search(model_seed=None, n_iter=150, cv_splits=4, n_jobs=-1)`

- **Type:** Public hyperparameter-tuning factory function
- **Parameters:**
  - `model_seed` (`int | None`): Random seed (defaults to `cfg.RANDOM_SEED` or 42).
  - `n_iter` (`int`): Number of random parameter combinations sampled (default 150).
  - `cv_splits` (`int`): Number of expanding-window `TimeSeriesSplit` folds (default 4).
  - `n_jobs` (`int`): Parallel CPU worker count for `RandomizedSearchCV` (default -1, all cores).
- **Returns:** `sklearn.model_selection.RandomizedSearchCV`.

**How It Works:**

- Instantiates `RandomForestRegressor(random_state=model_seed, n_jobs=1)`. Setting `n_jobs=1` inside the estimator prevents thread contention while `RandomizedSearchCV` parallelizes across `n_jobs=-1`.
- Uses `TimeSeriesSplit(n_splits=cv_splits)` so every cross-validation fold strictly evaluates future observations after past training observations.
- Optimizes `scoring="neg_root_mean_squared_error"` (penalizing large peak forecast errors) with `refit=True` and `return_train_score=True`.
- Samples across 10 hyperparameter distributions:

| Hyperparameter | Search Distribution | Purpose |
|---|---|---|
| `n_estimators` | Uniform integer range: 150–700 | Ensemble size |
| `max_depth` | `None`, 8, 12, 16, 20, 25, 30, 40, 50 | Tree depth |
| `max_leaf_nodes` | `None`, 20, 40, 60, 80, 120, 160, 240, 320 | Tree complexity |
| `min_samples_split` | Integer range: 2–20 | Minimum samples required to split |
| `min_samples_leaf` | Integer range: 1–10 | Leaf regularisation |
| `max_features` | Continuous uniform range: 0.4–1.0 | Feature subsampling |
| `bootstrap` | `True`, `False` | Bootstrap sampling |
| `criterion` | `squared_error`, `absolute_error` | Split-quality criterion |
| `ccp_alpha` | Log-uniform: 10⁻⁸–10⁻² | Cost-complexity pruning |
| `min_impurity_decrease` | Log-uniform: 10⁻⁹–10⁻⁴ | Minimum impurity reduction |

### 3.7 `calculate_metrics(actual, predicted, baseline)` & `evaluate_model(model, data, feature_columns, target_column)`

- **Type:** Public model-evaluation functions
- **Parameters:**
  - `model`: Fitted scikit-learn regressor (`RandomForestRegressor` or `RandomizedSearchCV`).
  - `data` (`pd.DataFrame`): Evaluation split (train, validation, or test).
  - `feature_columns` (`list[str]`): Feature column list (`solar_features` or `ev_features`).
  - `target_column` (`str`): Ground-truth target column (`solar_generation_kwh` or `ev_demand_kwh`).
- **Returns:** `tuple[dict[str, float], np.ndarray]` — `(metrics, predicted)`.

**How It Works:**

1. Generates model predictions and clips negative values to zero using `np.maximum(model.predict(...), 0.0)`.
2. Extracts the 24-hour seasonal persistence baseline from `data[f"{target_column}_lag_24"]`, assuming power/demand at hour `t` equals the value observed 24 hours earlier at `t-24`.
3. Computes MAE, RMSE, and R² for both the ML model and the persistence baseline.

Returned metric keys:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| ML model | `mae` | `rmse` | `r2` |
| Persistence baseline | `baseline_mae` | `baseline_rmse` | `baseline_r2` |

### 3.8 `estimate_future_weather(history, future_timestamps)`

- **Type:** Public weather-estimation helper for multi-step forecasting
- **Parameters:**
  - `history` (`pd.DataFrame`): Historical observations containing at least the last 24 hours.
  - `future_timestamps` (`pd.DatetimeIndex | Sequence`): Next 24 hourly timestamps.
- **Returns:** `pd.DataFrame` — 24-row weather trajectory containing `timestamp`, `irradiance_w_m2`, `cloud_cover`, and `ambient_temperature_c`.

**How It Works:**

Because `solar_features` uses `lag_1` weather features (`irradiance_w_m2_lag_1`, `cloud_cover_lag_1`, `ambient_temperature_c_lag_1`) at every step of the 24-hour forecast, step `h ≥ 2` requires estimated weather for step `h-1`.

1. Extracts `history.tail(24)` and verifies it contains 24 unique hours (0–23).
2. For each future timestamp, looks up the matching hour from the previous day (`previous_day.loc[hour]`) and carries forward cloud cover and ambient temperature using diurnal persistence.
3. Reconstructs clear-sky solar geometry between 06:00 and 18:00, attenuated by cloud cover.

**Daylight Factor:**

$$
\text{daylight\_factor}
=
\max\left(
0.0,
\sin\left(\frac{\pi(\text{hour}-6)}{12}\right)
\right)
$$

**Estimated Solar Irradiance:**

$$
\hat{I}(t)
=
\operatorname{clip}
\left(
900.0 \cdot \text{daylight\_factor}
\cdot (1.0-0.75\cdot\hat{C}(t)),
0.0,
1000.0
\right)
$$

### 3.9 `forecast_next_24_hours(...)`

- **Type:** Public recursive multi-step forecasting function
- **Signature:**

```python
forecast_next_24_hours(
    solar_model,
    ev_model,
    history,
    future_timestamps,
    solar_features,
    ev_features,
    solar_capacity_kwh=None,
    ev_capacity_kwh=None
)
```

- **Returns:** `pd.DataFrame` — 24-row forecast table for the rolling horizon.

#### Strict Pre-Flight Guards

1. **Horizon & History Size:** Requires `len(future_timestamps) == 24` and `len(history) >= 168`.
2. **Continuity & Alignment:** Verifies that history is contiguous hourly, `future_timestamps` is strictly increasing and contiguous hourly, and:

   ```python
   future_timestamps[0] == (
       history["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
   )
   ```

   This prevents any gap or overlap between history and forecast.
3. **Capacity Bounds:** Defaults:
   - `solar_capacity_kwh` to `cfg.PV_INVERTER_CAPACITY_KW * cfg.TIME_STEP_HOURS` (60.0 kWh).
   - `ev_capacity_kwh` to `cfg.TOTAL_EV_CHARGING_OUTPUT_KW * cfg.TIME_STEP_HOURS` (164.0 kWh).

#### Autoregressive Step-by-Step Execution Loop (`i = 0 ... 23`)

**1. Initialization**

Copies `solar_generation_kwh`, `ev_demand_kwh`, `irradiance_w_m2`, `cloud_cover`, and `ambient_temperature_c` from history into mutable Python lists (`*_history`) and indexes history by timestamp (`historical_reference`).

**2. Feature Construction at Step `i`**

- **Solar row (`solar_row`):**
  - Reads `lag_1`, `lag_2`, `lag_24`, and `rolling_mean_24` directly from the rolling history lists.
  - These lists seamlessly combine ground-truth observations for `t ≤ 0` with earlier model predictions for `t > 0`.

- **EV row (`ev_row`):**
  - Computes cyclical time features.
  - Reads EV history lags (`[-1]`, `[-2]`, `[-3]`, `[-24]`, `[-48]`, `[-168]`) and rolling statistics (`[-6:]`, `[-24:]`).
  - Queries `historical_reference` at exact past timestamps (`timestamp - Timedelta(hours=24 + offset)`) for all `ev_arrivals` and `active_ev_sessions` features.

**3. Inference & Physical Post-Processing**

- **Solar PV:**
  - Predicts via `solar_model.predict(solar_input)[0]`.
  - Clips predictions to `[0.0, solar_capacity_kwh]`.
  - Hard-zeros predictions outside daylight hours (`hour < 6` or `hour >= 18`) to eliminate night-time tree variance.

- **EV Demand:**
  - Predicts via `ev_model.predict(ev_input)[0]`.
  - Clips predictions to `[0.0, ev_capacity_kwh]`.

**4. Recursive Buffer Update**

Appends `solar_prediction`, `ev_prediction`, and step `i`'s weather estimates (`irradiance_w_m2`, `cloud_cover`, `ambient_temperature_c`) to their respective `*_history` lists so step `i+1` consumes them as lag-1 inputs.

#### Output DataFrame Schema

| Column | Data Type | Unit | Description |
|---|---|---|---|
| `timestamp` | `datetime64[ns]` | — | Target forecast timestamp (`t+1` through `t+24`). |
| `solar_generation_forecast_kwh` | `float` | kWh | Recursively predicted AC PV generation, clipped to [0, 60.0] and zeroed at night. |
| `ev_demand_forecast_kwh` | `float` | kWh | Recursively predicted EV charging demand, clipped to [0, 164.0]. |
| `forecast_irradiance_w_m2` | `float` | W/m² | Persistence-estimated solar irradiance used in the solar feature vector. |
| `forecast_cloud_cover` | `float` | 0.0–1.0 | Persistence-estimated cloud cover fraction. |
| `forecast_ambient_temperature_c` | `float` | °C | Persistence-estimated ambient temperature. |

---

## 4. End-to-End Pipeline Integration

### Upstream Data Source

Consumes:

- `historical_hourly.csv` (generated by `generate_dataset.py`) during offline training and evaluation.
- The trailing 168-hour or longer rolling observation window from `simulation_hourly.csv` during online EMS simulation.

### Offline Training Workflow

1. `load_historical_data()` → Loads and validates `historical_hourly.csv`.
2. `create_features()` → Generates the 14-feature solar matrix and 29-feature EV matrix.
3. `chronological_split()` → Splits into 60-day training, 15-day validation, and 15-day test sets.
4. `create_search()` → Tunes `RandomForestRegressor` hyperparameters via 4-fold `TimeSeriesSplit`.
5. `evaluate_model()` → Benchmarks against 24-hour persistence and exports `.joblib` models to `cfg.MODEL_DIR`.

### Online EMS Simulation Workflow

At each simulation hour `t`, the EMS controller passes the trailing historical observation window into `forecast_next_24_hours()` to obtain the baseline 24-hour PV and EV trajectories. These forecasts are subsequently perturbed into stochastic scenarios for the Genetic Algorithm (GA) dispatch optimizer.