# Forecasting Model Development & Evaluation (`forecasting.ipynb`)

## Overview
`forecasting.ipynb` is the end-to-end machine learning workflow for the **EV Charging Station Energy Management System (EMS)**. Its primary role is to explore the historical station data, engineer leak-free temporal features, train and tune two **Random Forest Regressors**—one for **Solar PV generation** and one for **EV charging demand**—and export the finalized models for use in the rolling-horizon Genetic Algorithm (GA) optimizer.

---

## 1. Environment Setup & Data Loading
The notebook begins by resolving the repository root (`PROJECT_ROOT`) dynamically so imports from `config.system_config` and `ml.forecasting_utils` work reliably regardless of the active working directory. It sets `RANDOM_SEED = 42` for reproducibility and configures the hyperparameter search budget (`N_ITER = 20`, `CV_SPLITS = 4`).

Using `load_historical_data()`, the notebook ingests `data/datasets/historical_hourly.csv`, which contains **2,160 hourly observations** spanning 90 days (`2026-01-01 00:00:00` to `2026-03-31 23:00:00`) across 22 columns. All nine hardware availability flags (`grid_available`, `pv_system_available`, `battery_available`, `generator_available`, and the five chargers) are verified to be `1`, confirming the dataset reflects normal, fault-free station operation.

---

## 2. Feature Engineering & Chronological Partitioning
Calling `create_features()` transforms the raw hourly series into **14 predictors** for Solar PV (`solar_features`) and **29 predictors** for EV charging demand (`ev_features`). Because the longest lookback feature reaches back seven days (`lag_168`), the first 168 hours (Days 1–7) serve as a warm-up buffer and are dropped, leaving **1,992 complete rows** across 57 columns.

Rather than shuffling rows randomly—which would allow future weather or traffic patterns to bleed into earlier training samples—`chronological_split()` partitions the timeline sequentially:
* **Training Set (`train_data`):** `1,272` rows (Days 8–60)
* **Validation Set (`validation_data`):** `360` rows (Days 61–75)
* **Test Set (`test_data`):** `360` rows (Days 76–90)

---

## 3. Exploratory Data Analysis (EV Charging Demand)
Before tuning the EV demand model, the notebook examines the statistical behavior of `ev_demand_kwh` across the 90-day dataset to guide feature selection and tree regularization:

* **Overall Distribution & Volatility:** Hourly demand averages **26.58 kWh** with a standard deviation of **21.35 kWh** (ranging from `0.00 kWh` up to `78.07 kWh` during overlapping DC fast-charging sessions). Total daily energy consumption averages **638.02 kWh/day** ($\sigma = 79.46$).
* **Zero-Demand Hours:** Exactly **18.06%** of all hours (`390` out of `2,160`) record zero charging demand. These occur overwhelmingly overnight between `01:00` and `05:00` (peaking at `80.0%` zeros at `03:00`), whereas daytime and evening hours (`08:00–19:00`) experience `0%` zero-demand intervals.
* **Diurnal & Weekly Cycles:** Demand follows a pronounced two-peak daily rhythm—a morning commuter rise around `08:00–09:00` (`~43.0 kWh` mean) and a stronger evening peak at `17:00–18:00` (`48.94 kWh` mean). Weekdays average **27.25 kWh/h** compared to **24.89 kWh/h** on weekends, with weekend arrivals shifting toward midday retail hours (`11:00–14:00`).
* **Autocorrelation & Station Traffic Drivers:** Demand exhibits strong autocorrelation at **1 hour** ($r = 0.532$), **24 hours** ($r = 0.545$), and **168 hours / 7 days** ($r = 0.572$), alongside high linear correlation with `ev_arrivals` ($r = 0.799$) and `active_ev_sessions` ($r = 0.778$). These patterns motivate including multi-day lags (`24h`, `48h`, `168h`), cyclical sine/cosine time encodings, and 24-hour shifted arrival/occupancy statistics in `ev_features`.
* **Stationarity Across Splits:** Mean hourly demand remains steady across the training (`26.85 kWh`), validation (`26.11 kWh`), and test (`26.00 kWh`) partitions, confirming that the underlying traffic distribution does not drift unexpectedly over time.

---

## 4. Hyperparameter Tuning via Time-Series Cross-Validation
Both models are tuned independently on `train_data` using `RandomizedSearchCV` (`n_iter=20`) paired with a 4-fold expanding-window `TimeSeriesSplit` (`scoring="neg_root_mean_squared_error"`). Optimizing RMSE places greater weight on large peak-hour errors, which are the most costly during peak-tariff battery and generator scheduling.

### Solar PV Random Forest
* **Best Hyperparameters:** `n_estimators=347`, `max_depth=40`, `max_leaf_nodes=120`, `max_features=0.543`, `min_samples_split=3`, `min_samples_leaf=4`, `bootstrap=True`, `criterion="squared_error"`.
* **Best 4-Fold CV RMSE:** `3.259 kWh`.

### EV Demand Random Forest
* **Best Hyperparameters:** `n_estimators=262`, `max_depth=12`, `max_leaf_nodes=240`, `max_features=0.562`, `min_samples_split=10`, `min_samples_leaf=6`, `bootstrap=True`, `criterion="squared_error"`.
* **Best 4-Fold CV RMSE:** `14.419 kWh`.
* **Modeling Insight:** Compared to the solar model, the search naturally favors a shallower tree depth (`max_depth=12`) and larger leaf size (`min_samples_leaf=6`), which prevents individual trees from memorizing isolated single-vehicle DC fast-charging spikes.

---

## 5. Validation & Test Set Evaluation
After selecting the optimal hyperparameters on `train_data`, both models are evaluated on the unseen **Validation** (Days 61–75) and held-out **Test** (Days 76–90) sets. Performance is benchmarked directly against a **24-hour seasonal persistence baseline** (`lag_24`), which assumes generation or load at hour $t$ equals the value observed 24 hours earlier:

| Partition | Target | Model MAE (`kWh`) | Model RMSE (`kWh`) | Model $R^2$ | Baseline MAE | Baseline RMSE | Baseline $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** | **Solar PV** | `1.68` | `3.15` | `0.953` | `2.81` | `5.68` | `0.848` |
| **Validation** | **EV Demand** | `10.98` | `13.95` | `0.595` | `14.73` | `20.57` | `0.120` |
| **Test** | **Solar PV** | `1.84` | `3.47` | `0.945` | `2.84` | `5.35` | `0.869` |
| **Test** | **EV Demand** | `10.83` | `13.63` | `0.595` | `13.95` | `19.88` | `0.139` |

* **Generalization:** Validation and test errors are virtually identical for both targets, indicating strong generalization without overfitting.
* **Skill Over Persistence:** On the held-out test set, the Solar Random Forest reduces RMSE by **35.2%** (`3.47` vs. `5.35 kWh`) and achieves an $R^2$ of **0.945**. The EV Demand Random Forest reduces RMSE by **31.4%** (`13.63` vs. `19.88 kWh`) and improves $R^2$ from **0.139** to **0.595**.

---

## 6. Operational 24-Hour Lookahead Verification
To verify end-to-end readiness for the EMS simulation, the notebook executes `forecast_next_24_hours()` using the trailing historical window ending `2026-03-31 23:00:00` to forecast the first 24 hours of the independent simulation period (`2026-04-01 00:00:00` to `23:00:00`). The resulting trajectory confirms expected physical behavior: solar forecasts remain strictly `0.00 kWh` outside `06:00–18:00` and peak at midday (`37.12 kWh` at `12:00`), while EV demand captures both the morning commuter rise (`41.27 kWh` at `08:00`) and evening peak (`47.18 kWh` at `19:00`).

---

## 7. Exported Artifacts
Running the notebook saves all trained models, feature schemas, and evaluation logs to disk for downstream modules:

| Artifact Path | Contents |
| :--- | :--- |
| `ml/models/solar_model.joblib` | Final tuned `RandomForestRegressor` for Solar PV generation. |
| `ml/models/ev_model.joblib` | Final tuned `RandomForestRegressor` for EV charging demand. |
| `ml/models/forecast_features.json` | JSON dictionary storing the exact ordered `solar_features` (14) and `ev_features` (29) lists. |
| `results/forecasting_metrics.csv` | Validation and test metrics (MAE, RMSE, $R^2$) compared against the 24-hour persistence baseline. |
| `results/solar_hyperparameter_search.csv` | Full `RandomizedSearchCV` cross-validation log for the Solar PV model. |
| `results/ev_hyperparameter_search.csv` | Full `RandomizedSearchCV` cross-validation log for the EV demand model. |
| `results/forecast_24h.csv` | Sample 24-hour recursive forecast for `2026-04-01`. |
