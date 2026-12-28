# Main Rolling-Horizon EMS Pipeline (`main.py`)

## Overview
The `main.py` module serves as the primary end-to-end execution pipeline for the **ML-GA EV Charging Station Energy Management System (EMS)**. It integrates synthetic dataset generation, pre-trained Random Forest (RF) forecasting models, supervisory fault-management control, stochastic Genetic Algorithm (GA) dispatch optimization, and physical microgrid simulation into a closed-loop **Model Predictive Control (MPC) / rolling-horizon** workflow.

---

## 1. Execution Pipeline Stages (`main()`)

When invoked directly (`python main.py`), the pipeline executes eight sequential stages:

1. **Dataset Generation (`generate_datasets`):**
   Invokes `python -m data.generate_dataset` via `subprocess.run(..., check=True)` to synthesize `historical_hourly.csv` and `simulation_hourly.csv` matching `cfg.SIMULATION_DAYS` and `cfg.SIMULATION_INTERVALS`.
2. **Dataset Loading & Normalization (`load_dataset`):**
   Parses ISO timestamps, enforces chronological ordering, checks for duplicate timestamps, and normalizes irradiance column aliases (`solar_irradiance_wm2` / `solar_irradiance_w_m2` $\rightarrow$ `irradiance_w_m2`).
3. **Schema Validation (`validate_columns`):**
   Verifies that historical data contains all 8 weather/load/EV session columns and that simulation data additionally includes `tariff_period` plus all 9 component availability columns.
4. **Timeline Continuity Verification (`validate_simulation_timeline`):**
   * Confirms exact interval count (`len(simulation_data) == cfg.SIMULATION_INTERVALS`) and minimum horizon length.
   * Verifies strictly consecutive `1-hour` intervals across both datasets.
   * Enforces zero gap and zero overlap between datasets:
     $$t_{\text{sim}}[0] = t_{\text{hist}}[-1] + 1\text{ hour}$$
5. **Forecasting Artifact Loading (`load_forecasting_artifacts`):**
   Loads `solar_model.joblib`, `ev_model.joblib`, and `forecast_features.json` from `cfg.MODEL_DIR`.
6. **Closed-Loop Rolling Simulation (`run_rolling_simulation`):**
   Steps through every interval in `simulation_data`, optimizing a 24-hour lookahead schedule and executing the first hour's control action.
7. **Result Persistence (`save_results`):**
   Exports time-series logs, forecasts, convergence trajectories, and summary metrics to `cfg.RESULTS_DIR`.
8. **Console Summary Reporting:**
   Prints final financial/energy metrics, total GA optimizations executed, event-triggered re-optimizations, and total intervals spent in `"failure_aware"` mode.

---

## 2. Hourly Rolling-Horizon Control Loop (`run_rolling_simulation`)

At each simulation interval $t$, `run_rolling_simulation()` executes an **11-step closed-loop cycle**:

1. **Telemetry Ingestion:** Reads current component availability via `event_manager.get_state(t)` and updates `FailureMonitor(recovery_confirmation_hours=2)`.
2. **Supervisory Mode Evaluation:** Calls `adaptive_controller.evaluate(monitor_state, t)` to determine `"normal"` vs. `"failure_aware"` mode and log fault/announcement triggers.
3. **24-Hour ML Forecasting (`generate_rolling_forecast`):** Runs recursive multi-step RF inference (`forecast_next_24_hours`) over `[t, ..., t + 23h]` using strictly past `history`.
4. **Scenario Construction (`create_component_availability` & `generate_rolling_scenarios`):**
   * Masks confirmed `active_failures` across the horizon and overlays `0` flags starting at `disconnection_time` for scheduled announcements within the 24-hour window.
   * Maps hourly CEB ToU tariffs (`create_tariff_horizon`) and expands the forecast into `cfg.SCENARIO_COUNT` (5) weighted stochastic scenarios.
5. **GA Dispatch Optimization (`run_optimisation`):** Runs `optimize_dispatch()` using either full production hyperparameters (`cfg.GA_POPULATION_SIZE`, `cfg.GA_MAX_GENERATIONS`) or lightweight debug settings (`10` individuals, `3` generations) controlled by `USE_FULL_GA_CONFIGURATION = True`.
6. **Receding-Horizon Execution (`simulate_hour`):** Extracts only **hour 0** (`best_dispatch.iloc[0]`) and simulates physical plant response against actual irradiance, EV demand, and `effective_availability`, updating `battery_energy`.
7. **Dispatch Logging:** Appends executed hour-0 setpoints to `dispatch_records`.
8. **Optimization Logging:** Records mode, trigger reason, active/new failures, recoveries, announcements, battery energy before/after, best fitness, generations completed, and solver runtime.
9. **Control Event Logging:** Logs controller mode transitions and announced vs. unannounced grid outage indicators.
10. **Convergence Logging:** Appends generation-by-generation fitness history (`best_fitness`, `mean_fitness`, `global_best_fitness`).
11. **History Roll-Forward (`append_observation_to_history`):** Appends the observed interval's weather, solar, and EV telemetry to `history` only *after* dispatch execution so subsequent forecasts remain strictly causal.

---

## 3. Exported Results & Artifacts (`cfg.RESULTS_DIR`)

| File Name | Format | Contents |
| :--- | :--- | :--- |
| `rolling_dispatch.csv` | CSV | Executed hour-0 dispatch setpoints (battery charge/discharge, generator status/output, grid import) per simulation timestamp. |
| `rolling_simulation_results.csv` | CSV | Full physical simulation telemetry (actual PV, EV delivered/unserved, battery SoC, fuel used, hourly costs, constraint violations). |
| `rolling_forecasts.csv` | CSV | Stacked 24-hour solar and EV load forecasts indexed by `optimisation_timestamp`. |
| `rolling_optimisation_log.csv` | CSV | Per-step GA solver performance, fitness values, runtime, battery transitions, and JSON-encoded fault context. |
| `rolling_control_events.csv` | CSV | Supervisory controller mode log, re-optimization flags, fault categories, and grid outage classifications. |
| `rolling_convergence_history.csv` | CSV | Complete generational convergence curves for every rolling-horizon GA run. |
| `rolling_simulation_metrics.json` | JSON | Aggregate physical and financial KPIs returned by `calculate_simulation_metrics()`. |
| `rolling_optimisation_summary.json` | JSON | Run metadata summarizing simulation duration, GA configuration, total optimizations, event-triggered runs, and `failure_aware` interval count. |

---

## 4. Core Functions Reference

| Function | Purpose | Returns |
| :--- | :--- | :--- |
| `generate_datasets()` | Runs `data.generate_dataset` as a subprocess and verifies output CSV creation. | `None` |
| `load_dataset(path)` | Loads CSV time-series data, parses timestamps, standardizes irradiance column names, and checks uniqueness. | `pd.DataFrame` |
| `validate_columns(data, required_columns, dataset_name)` | Ensures all required schema columns exist in a dataset. | `None` (raises `ValueError` if missing) |
| `validate_simulation_timeline(historical_data, simulation_data)` | Enforces 1-hour step continuity and seamless boundary alignment between historical and simulation periods. | `None` |
| `load_forecasting_artifacts()` | Loads serialized solar/EV Random Forest models and feature lists from `MODEL_DIR`. | `tuple` (`solar_model`, `ev_model`, `solar_features`, `ev_features`) |
| `create_tariff_horizon(simulation_data, future_timestamps)` | Maps each future timestamp hour (`0`–`23`) to its modal CEB ToU `tariff_period`. | `list[str]` |
| `create_component_availability(...)` | Combines confirmed active failures with scheduled future disconnection announcements across the 24h horizon. | `tuple[pd.DataFrame, dict]` (`availability`, `effective_current`) |
| `generate_rolling_forecast(...)` | Generates a 24-hour recursive ML forecast starting at `current_timestamp`. | `tuple[pd.DataFrame, pd.DatetimeIndex]` (`forecast`, `future_timestamps`) |
| `generate_rolling_scenarios(...)` | Attaches ToU tariffs and component availability to build the 5 weighted stochastic scenarios. | `list[pd.DataFrame]` |
| `run_optimisation(scenarios, initial_battery_energy, random_seed)` | Wraps `optimize_dispatch()` with configured population/generation limits and wall-clock timing. | `tuple[dict, float]` (`optimisation`, `execution_time`) |
| `prepare_actual_interval(simulation_row, effective_availability)` | Builds the ground-truth interval dictionary passed to `simulate_hour()`. | `dict` |
| `append_observation_to_history(history, simulation_row)` | Validates and appends the newly observed interval to `history` for future rolling forecasts. | `pd.DataFrame` |
| `run_rolling_simulation(...)` | Executes the complete closed-loop MPC simulation across all intervals. | `dict` (DataFrames and summary metrics) |
| `save_results(results)` | Writes all 6 CSV logs and 2 JSON summary reports to `RESULTS_DIR`. | `None` |
