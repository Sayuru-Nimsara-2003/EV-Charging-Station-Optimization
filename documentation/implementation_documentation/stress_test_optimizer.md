

# End-to-End Rolling-Horizon Stress Testing & Parallel GA Benchmark (`stress_test_optimizer.py`)

## Overview

The `stress_test_optimizer.py` module executes an end-to-end closed-loop stress benchmark of the microgrid and EV-charging Genetic Algorithm (GA) optimizer. It combines synthetic extreme-event dataset generation, pre-trained Machine Learning (ML) solar and EV demand forecasting, multi-scenario rolling-horizon optimization, and multiprocessing population evaluation across curated 24-hour crisis windows.

Rather than testing only on smooth nominal days, the harness automatically extracts high-stress 24-hour windows around announced maintenance, sudden blackouts, peak EV demand surges, and severe overcast periods. It advances hour-by-hour with realistic information visibility, exposing announced outages in advance while concealing unannounced faults until their onset.

## 1. Parallel Genetic Algorithm Execution Engine

### 1.1 Persistent Worker Pool & Population Evaluation

**Functions:** `_get_executor()`, `_eval_chromosome_worker()`, `evaluate_population()`

Multi-scenario fitness evaluation is parallelized across CPU cores using a persistent `ProcessPoolExecutor`:

```python
num_workers = min(max(1, cpu_count - 1), population_size)
```

The executor is registered with `atexit` for clean process teardown across consecutive hourly runs.

- **Generation 0:** Evaluates all \(N\) initial individuals via `evaluate_population()`.
- **Generations 1 ... max_generations - 1:** Evaluates only newly created offspring (`population[elitism_count:]`), reusing cached fitness values and evaluation dictionaries for preserved elite chromosomes to avoid redundant simulation overhead.

### 1.2 Single-Step Dispatch Optimization

**Function:** `optimize_dispatch()`

Executes the generational evolutionary loop for a single planning window (`horizon_hours = cfg.FORECAST_HORIZON`, default `24`):

1. **Initialization:** Seeds the population from `scenarios[0]` using `create_initial_population()`.
2. **Elitism:** Carries forward the top `cfg.GA_ELITISM_COUNT` chromosomes unchanged.
3. **Variation:** Generates offspring using `tournament_selection()`, `crossover()`, and `mutate()`, passing `availability=nominal_scenario` so physical outage constraints are enforced on every child.
4. **Stagnation Early Stopping:** Terminates early if `best_fitness` fails to improve for `BEST_STAGNATION_LIMIT` (`cfg.GA_STAGNATION_LIMIT`) consecutive generations.
5. **Decoding:** Decodes the incumbent global best vector via `decode_chromosome()` and returns the optimal 24-hour dispatch DataFrame alongside per-generation convergence telemetry.

## 2. Stress Window Extraction & Information Visibility

### 2.1 Curated 24-Hour Test Window Selection

**Functions:** `normalize_failure_events()`, `select_test_windows()`

From the 14-day synthetic stress dataset (`simulation_hourly.csv` and `simulation_events.csv`), `select_test_windows()` extracts independent 24-hour evaluation windows (`TEST_WINDOW_HOURS = 24`). Windows are merged whenever their start indices fall within `MIN_WINDOW_GAP_HOURS` (`12` hours), ensuring that compound same-day failures are evaluated jointly.

| Window Category | Selection Rule | Operational Purpose |
|---|---|---|
| **Fault & Outage Windows** | Anchored `PRE_EVENT_LEAD_HOURS = 8` hours prior to every recorded failure onset (`announced_*` and `unannounced_*`). | Captures off-peak battery pre-charging before outages, 6–12h fault survival, and post-fault recovery. |
| **Peak EV Demand Window** | 24-hour rolling maximum of `ev_demand_kwh` (`high_ev_demand_24h`). | Tests charger capacity allocation and peak-tariff grid/battery coordination under surge load. |
| **Minimum Solar Window** | 24-hour rolling minimum of `solar_generation_kwh` (`low_solar_generation_24h`). | Tests prolonged overcast endurance with minimal PV contribution. |
| **Normal Baseline Window** | Midpoint 24-hour period with zero component failures or event overlaps (`normal_operation_24h`). | Establishes a fault-free economic benchmark. |
| **Random Reproducible Samples** | Up to `RANDOM_WINDOWS = 2` non-overlapping windows sampled with `TEST_SEED` (`random_sample_24h`). | Prevents selection bias toward extreme events alone. |

### 2.2 Realistic Advance vs. Real-Time Fault Visibility

**Function:** `create_test_availability()`

At each simulated execution hour \(t_0\), the optimizer receives a 24-hour component availability forecast constructed under realistic operational information rules:

1. **Current State Observation:** Initializes all 9 monitored assets (`grid`, `pv_system`, `battery`, `generator`, `dc_charger_1`, `ac_charger_1`–`ac_charger_4`) across the 24-hour lookahead using their observed binary status at \(t_0\).
2. **Announced Schedule Lookahead:** Queries `events` for records where `announced == 1` overlapping \([t_0, t_0 + 24\text{ h})\) and sets those future intervals to `0`.
3. **Unannounced Fault Concealment:** Unannounced events (`announced == 0`) remain hidden from the future horizon until \(t_0\) reaches the actual failure timestamp. This tests the optimizer's ability to survive sudden blackouts using reserve battery energy and scenario outage buffers.

**Design justification:** Exposing only `announced == 1` outages ahead of time prevents data leakage from future random blackouts while allowing the GA to demonstrate proactive pre-charging ahead of scheduled maintenance.

## 3. Closed-Loop Rolling-Horizon Execution

**Functions:** `update_estimated_battery_energy()`, `calculate_charger_availability()`, `run_monthly_scenario_tests()`

For each selected 24-hour window, `run_monthly_scenario_tests()` executes 24 sequential hourly MPC-style steps:

```python
total_ga_runs = len(windows) * 24
```

1. **Dataset & Artifact Loading:** Runs `stress_gen.main()` to build the stress dataset, validates timeline continuity and binary availability columns, and loads historical lookback data (`>= 168` hours) plus trained ML models via `pipeline.load_forecasting_artifacts()`.
2. **Hourly Forecast & Scenario Generation:** Generates a rolling 24-hour ML solar/EV forecast (`pipeline.generate_rolling_forecast()`), builds component availability (`create_test_availability()`), and expands into weighted scenarios (`pipeline.generate_rolling_scenarios()`).
3. **GA Dispatch & First-Hour Execution:** Solves `optimize_dispatch()` using `seed = TEST_SEED + completed_ga_runs`, extracts `dispatch.iloc[0]`, and updates the battery State-of-Charge (`battery_energy`) using charging/discharging efficiencies:

   \[
   E_{\text{batt}}(t + 1) =
   \text{clip}\!\left(
   E_{\text{batt}}(t) +
   \left(
   P_{\text{chg}}(t)\,\eta_{\text{chg}}
   - \frac{P_{\text{dis}}(t)}{\eta_{\text{dis}}}
   \right)\Delta t,\;
   E_{\text{min}},\;
   E_{\text{max}}
   \right)
   \]

4. **History Feedback:** Appends the realized hourly observation to `history` via `pipeline.append_observation_to_history()` before advancing to \(t_0 + 1\).

## 4. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `_get_executor(num_workers)` | Initializes or retrieves a persistent `ProcessPoolExecutor` across runs. | `num_workers` (`int`) | `ProcessPoolExecutor` instance. |
| `evaluate_population(...)` | Evaluates a population of chromosomes sequentially or in parallel across scenarios. | `population`, `scenarios`, `initial_battery_energy`, `executor` | Tuple `(fitness_values, evaluations)`. |
| `optimize_dispatch(...)` | Runs single-horizon GA optimization with elitism, tournament selection, crossover, mutation, and stagnation stopping. | `scenarios`, `population_size`, `max_generations`, `initial_battery_energy`, `random_seed`, `verbose`, `horizon_hours` | `dict` with `best_chromosome`, `best_dispatch`, `best_fitness`, `best_evaluation`, and `history`. |
| `normalize_failure_events(events)` | Standardizes failure records to include `start_time`, `end_time`, and `outage_class`. | `events` (`pd.DataFrame`) | Normalized `pd.DataFrame` of failure events. |
| `select_test_windows(...)` | Selects and merges independent 24-hour test windows covering faults, demand/solar extremes, normal days, and random samples. | `simulation_data`, `events` | Sorted `list[dict]` of window definitions. |
| `calculate_charger_availability(window_data)` | Computes per-charger uptime hours/percentages and aggregate available bay statistics over a window. | `window_data` (`pd.DataFrame`) | `dict` of charger availability metrics. |
| `create_test_availability(...)` | Builds a 24-hour availability forecast combining current asset status with `announced == 1` future outages. | `current_row`, `current_timestamp`, `future_timestamps`, `events` | `pd.DataFrame` of binary availability flags. |
| `update_estimated_battery_energy(...)` | Advances battery energy (kWh) by one time step using first-hour charge/discharge dispatch and efficiencies. | `battery_energy`, `dispatch_row` | Clipped updated battery energy (`float`, kWh). |
| `run_monthly_scenario_tests()` | Orchestrates dataset generation, rolling-horizon GA stress runs across all selected windows, and report export. | None | Tuple `(optimisation_df, summary_df)`. |

## 5. Generated Output Artifacts

Running `run_monthly_scenario_tests()` writes five evaluation reports into:

```text
cfg.RESULTS_DIR / "optimizer_stress_tests_24h"
```

| Output File | Description |
|---|---|
| `optimisation_results.csv` | Hour-by-hour execution log across all windows (`best_fitness`, `weighted_operating_cost`, `weighted_unserved_ev_kwh`, battery trajectory, executed dispatch setpoints, charger availability, and runtime). |
| `convergence_history.csv` | Per-generation `best_fitness`, `mean_fitness`, and `global_best_fitness` across every GA run. |
| `charger_availability.csv` | Window-level charger availability hours, percentages, and zero-charger outage durations. |
| `monthly_scenario_summary.csv` | Scenario-grouped summary aggregating mean fitness, operating cost, unserved EV energy, GA runtime, and charger uptime. |
| `monthly_test_report.json` | Machine-readable JSON summary of configuration parameters, dataset/window counts, total/mean runtime, total unserved EV energy, and dataset-wide charger uptime. |

## 6. Pipeline Integration & Overall Role

`stress_test_optimizer.py` acts as the system-level validation harness uniting forecasting, evolutionary optimization, and synthetic fault injection.

| Module | Integration |
|---|---|
| `main.py` (`pipeline`) | Supplies dataset loaders, trained ML solar/EV models, `generate_rolling_forecast()`, `generate_rolling_scenarios()`, and `append_observation_to_history()`. |
| `ga/generate_stress_dataset.py` | Generates the 14-day extreme weather, EV surge, and compound outage dataset evaluated by the harness. |
| `ga/chromosome.py`, `ga/fitness.py`, `ga/operators.py` | Provide population seeding, multi-scenario fitness evaluation, evolutionary operators, and schedule decoding inside `optimize_dispatch()`. |
| `config/system_config.py` | Supplies GA hyperparameters (`GA_POPULATION_SIZE`, `GA_MAX_GENERATIONS`, `GA_ELITISM_COUNT`, `GA_STAGNATION_LIMIT`), battery limits/efficiencies, and output paths. |

By simulating closed-loop hourly re-optimization with realistic fault announcement visibility and parallelized fitness evaluation, `stress_test_optimizer.py` verifies both the computational feasibility and operational resilience of the dispatch optimizer prior to deployment.

