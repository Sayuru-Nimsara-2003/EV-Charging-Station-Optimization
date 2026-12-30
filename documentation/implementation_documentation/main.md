

# Main Rolling-Horizon & Failure-Aware Energy Management Orchestrator (`main.py`)

## Overview

The `main.py` module serves as the primary end-to-end entry point for the Machine Learning and Genetic Algorithm (ML-GA) Electric Vehicle (EV) charging station energy management system. It coordinates dataset generation, data and timeline validation, pre-trained ML forecasting model loading, adaptive fault monitoring, stochastic 24-hour GA dispatch optimization, real-time recourse execution, and experiment artifact persistence.

Operating in a closed-loop receding-horizon architecture, `main.py` advances hour-by-hour across the entire simulation period (`cfg.SIMULATION_DAYS`). At each time step, it updates component health states, generates a fresh 24-hour ML solar and EV demand forecast, constructs availability-aware operating scenarios, optimizes a 24-hour dispatch plan via the GA, executes only the immediate first hour with real-time power-balance recourse, and feeds realized observations back into the forecasting history.

## 1. Initialization, Validation & Artifact Loading

### 1.1 Dataset Generation & Schema Validation

**Functions:** `generate_datasets()`, `load_dataset()`, `validate_columns()`, `validate_simulation_timeline()`

Before executing the control loop, `main()` generates and verifies both historical and simulation time-series datasets:

1. **Subprocess Generation (`generate_datasets()`):** Invokes `python -m data.generate_dataset` and verifies that `historical_hourly.csv` and `simulation_hourly.csv` exist in `cfg.DATA_DIR`.
2. **Timestamp & Schema Normalization (`load_dataset()`, `validate_columns()`):** Parses timestamps chronologically, rejects duplicate timestamps, normalizes irradiance column aliases (`solar_irradiance_wm2` / `solar_irradiance_w_m2` → `irradiance_w_m2`), and confirms all required meteorological, EV load, tariff, and component availability columns are present.
3. **Timeline Continuity (`validate_simulation_timeline()`):** Enforces that:
   - `len(simulation_data) == cfg.SIMULATION_INTERVALS` (`>= cfg.FORECAST_HORIZON`).
   - Both historical and simulation datasets maintain strict 1-hour consecutive intervals (`pd.Timedelta(hours=1)`).
   - The simulation period begins immediately one hour after the final historical observation.

### 1.2 Pre-Trained Forecasting Artifacts

**Function:** `load_forecasting_artifacts()`

Loads serialized ML models and feature definitions from `cfg.MODEL_DIR`:

- `solar_model.joblib` & `ev_model.joblib`: Trained regression models predicting hourly PV generation and EV charging demand.
- `forecast_features.json`: JSON manifest specifying `solar_features` and `ev_features` lists required by the recursive forecaster.

## 2. Rolling-Horizon Control & Recourse Loop

**Function:** `run_rolling_simulation()`

`run_rolling_simulation()` instantiates three control-layer components—`EventManager`, `FailureMonitor` (`recovery_confirmation_hours = 2`), and `AdaptiveController`—and executes an 11-stage closed-loop cycle at every simulation interval \(t\).

### 2.1 Fault Monitoring & Availability-Aware Scenario Construction

1. **Component Health & Fault Evaluation (Stages 1–2):** Queries `event_manager.get_state(timestamp)`, filters transient signals through `failure_monitor.update()`, and determines the current operating mode (`normal` vs. `failure_aware`), active failures, confirmed recoveries, and newly announced outages via `adaptive_controller.evaluate()`.
2. **24-Hour ML Forecasting (Stage 3):** Calls `generate_rolling_forecast()`, invoking `forecast_next_24_hours()` over \([t, t + 24\text{ h})\) and validating against missing values.
3. **Component Availability & Scenario Expansion (Stage 4):**
   - `create_component_availability()` combines currently active failures (`0` across the horizon) with scheduled future disconnections from `event_manager.get_announced_disconnections()`.
   - `create_tariff_horizon()` maps each future hour to its modal Time-of-Use tariff period (`"peak"`, `"day"`, or `"off_peak"`).
   - `generate_rolling_scenarios()` calls `create_forecast_scenarios()` to build `cfg.SCENARIO_COUNT` weighted operating scenarios incorporating solar/EV forecast error and outage restoration buffers.

### 2.2 24-Hour GA Optimization & Real-Time First-Hour Recourse

4. **Evolutionary Dispatch Search (Stage 5):** Calls `run_optimisation()`, executing `optimize_dispatch()` with deterministic per-hour seeding (`cfg.RANDOM_SEED + index`). Population size and generation limits toggle between production (`cfg.GA_POPULATION_SIZE`, `cfg.GA_MAX_GENERATIONS`) and fast smoke-test (`TEST_POPULATION_SIZE = 10`, `TEST_GENERATIONS = 3`) via `USE_FULL_GA_CONFIGURATION`.

5. **First-Hour Execution & Real-Time Recourse (Stage 6):** Extracts `best_dispatch.iloc[0]` and adjusts setpoints against realized interval conditions (`actual_interval`) before calling `simulate_hour()`:
   - **Realized EV Charging:** Caps `ev_charging_power_kw` at

     \[
     \min(P_{\text{EV,actual}}(t), P_{\text{chargers,avail}}(t))
     \]

     based on online charger capacity (`get_available_chargers()`).
   - **Outage & AC Net-Load Balancing:** Zeroes generator output if `generator_available == 0`, computes actual AC load accounting for charger efficiency,

     \[
     P_{\text{EV,AC}} = \frac{P_{\text{EV,eff}}}{\eta_{\text{charger}}}
     \]

     trims diesel output if residual load drops below `cfg.GENERATOR_MINIMUM_OUTPUT_KW`, prevents redundant battery discharge when PV + diesel already meet load, and recalculates `grid_import_kw` from residual power balance clipped to `[0, cfg.GRID_MAX_IMPORT_POWER_KW]`.
   - **Physical Step Simulation:** Advances battery energy (`battery_energy_end_kwh`) via `simulate_hour()`.

6. **Telemetry Logging & History Feedback (Stages 7–11):** Records executed dispatch, optimization metadata, control decisions, and per-generation convergence history, then appends the realized hourly observation to `history` via `append_observation_to_history()` so subsequent forecasts incorporate true realized measurements.

**Design justification:** Applying real-time power-balance recourse to the first-hour GA setpoint ensures that sudden intra-hour forecast deviations, such as an unexpected cloud drop or EV arrival spike, are absorbed cleanly by utility grid import or generator trimming rather than causing avoidable unserved load or wasted fuel burn.

## 3. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `generate_datasets()` | Runs `data.generate_dataset` subprocess and verifies CSV outputs exist. | None | `None`; raises `FileNotFoundError` if missing. |
| `load_dataset(path)` | Loads CSV, parses/sorts timestamps, standardizes irradiance column names, and checks uniqueness. | `path` (`Path`) | Cleaned `pd.DataFrame`. |
| `validate_columns(...)` | Verifies presence of all required columns in historical or simulation DataFrames. | `data`, `required_columns`, `dataset_name` | `None`; raises `ValueError` if columns are missing. |
| `validate_simulation_timeline(...)` | Confirms hourly continuity and seamless alignment between historical and simulation datasets. | `historical_data`, `simulation_data` | `None`; raises `ValueError` on timeline gaps or misalignment. |
| `load_forecasting_artifacts()` | Loads `solar_model.joblib`, `ev_model.joblib`, and `forecast_features.json`. | None | Tuple `(solar_model, ev_model, solar_features, ev_features)`. |
| `create_tariff_horizon(...)` | Maps a 24-hour timestamp horizon to modal hourly Time-of-Use tariff labels. | `simulation_data`, `future_timestamps` | `list[str]` of tariff periods. |
| `create_component_availability(...)` | Builds a 24-hour binary asset availability DataFrame combining active faults and announced outages. | `current_availability`, `active_failures`, `announcements`, `future_timestamps` | Tuple `(availability_df, effective_current)`. |
| `generate_rolling_forecast(...)` | Generates and validates a 24-hour recursive ML solar and EV demand forecast. | `history`, `current_timestamp`, `solar_model`, `ev_model`, `solar_features`, `ev_features` | Tuple `(forecast_df, future_timestamps)`. |
| `generate_rolling_scenarios(...)` | Expands a 24-hour forecast and availability schedule into weighted stochastic scenarios. | `forecast`, `simulation_data`, `future_timestamps`, `component_availability` | `list[pd.DataFrame]` of operating scenarios. |
| `run_optimisation(...)` | Executes `optimize_dispatch()` for one planning window and measures wall-clock runtime. | `scenarios`, `initial_battery_energy`, `random_seed` | Tuple `(optimisation_dict, execution_time)`. |
| `prepare_actual_interval(...)` | Packages realized solar/EV values, tariff period, and effective binary availability for `simulate_hour()`. | `simulation_row`, `effective_availability` | `dict` representing realized interval state. |
| `append_observation_to_history(...)` | Validates and appends realized hourly observations to the rolling ML history DataFrame. | `history`, `simulation_row` | Updated `pd.DataFrame` (`history`). |
| `run_rolling_simulation(...)` | Executes the complete hour-by-hour closed-loop ML-GA-control simulation and computes metrics. | `historical_data`, `simulation_data`, `solar_model`, `ev_model`, `solar_features`, `ev_features` | `dict` of DataFrames and aggregate simulation metrics. |
| `save_results(results)` | Exports all simulation CSV logs and JSON summary reports to `RESULTS_DIR`. | `results` (`dict`) | `None`; writes 8 output files. |
| `main()` | Top-level CLI entry point orchestrating dataset setup, validation, simulation, and reporting. | None | `None`. |

## 4. Saved Output Artifacts

`save_results()` writes eight structured files to:

```text
cfg.RESULTS_DIR / "main_results" / str(cfg.RANDOM_SEED)
```

| Output File | Format | Description |
|---|---|---|
| `rolling_dispatch.csv` | CSV | Executed hourly dispatch setpoints (`grid_import_kw`, `battery_charge_kw`, `battery_discharge_kw`, `generator_output_kw`, `generator_on`, `ev_charging_power_kw`). |
| `rolling_simulation_results.csv` | CSV | Physical step-by-step energy flows, battery SoC trajectory, costs, and violation logs from `simulate_hour()`. |
| `rolling_forecasts.csv` | CSV | Stacked 24-hour ML solar and EV demand forecasts indexed by `optimisation_timestamp`. |
| `rolling_optimisation_log.csv` | CSV | Per-interval GA fitness, generations completed, execution runtime, battery energy transitions, and active/recovered fault states. |
| `rolling_control_events.csv` | CSV | Supervisory controller log recording operating mode (`normal` vs. `failure_aware`), critical/charger failures, and grid outage flags. |
| `rolling_convergence_history.csv` | CSV | Generation-by-generation GA fitness trajectories across every hourly optimization run. |
| `rolling_simulation_metrics.json` | JSON | Aggregate horizon KPIs computed by `calculate_simulation_metrics()` (costs, fuel liters, unserved EV energy, renewable share). |
| `rolling_optimisation_summary.json` | JSON | Experiment configuration metadata, total optimization count, event-triggered re-optimization count, and failure-aware interval count. |

## 5. Pipeline Integration & Overall Role

`main.py` serves as the top-level system integrator uniting every subsystem of the repository:

| Module / Package | Integration Role |
|---|---|
| `config/system_config.py` | Supplies simulation horizon parameters, GA hyperparameters, battery initial energy, random seed, and directory paths. |
| `data/generate_dataset.py` | Executed as a subprocess in `generate_datasets()` to produce synchronized historical and simulation CSV datasets. |
| `ml/forecasting_utils.py` | Provides `forecast_next_24_hours()` for recursive multi-step solar and EV demand prediction. |
| `control/event_manager.py`, `failure_monitor.py`, `adaptive_controller.py` | Track announced/unannounced outages, confirm component recoveries, and govern `failure_aware` supervisory state transitions. |
| `ga/fitness.py` & `ga/optimizer.py` | Generate availability-aware stochastic scenarios and solve the 24-hour multi-scenario evolutionary dispatch problem at each step. |
| `simulation/energy_simulator.py` | Provides `get_available_chargers()`, `simulate_hour()`, and `calculate_simulation_metrics()` for real-time recourse, physical state progression, and final KPI evaluation. |

