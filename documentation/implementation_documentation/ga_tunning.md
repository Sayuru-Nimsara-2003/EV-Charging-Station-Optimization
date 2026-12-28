# Genetic Algorithm Hyperparameter Tuning (`ga_tuning.py`)

## Overview
The `ga_tuning.py` module performs a **reproducible randomized hyperparameter search** to identify the optimal Genetic Algorithm (GA) configuration for the EV Charging Station Energy Management System (EMS). Rather than scoring candidates on static single-step fitness values, each candidate configuration is evaluated in a **closed-loop, rolling-horizon physical simulation** across two representative 6-hour stress windows—capturing real-time ML forecast updates, failure-monitor recovery logic, battery State-of-Charge (SoC) carry-over, and runtime constraints.

---

## 1. Search Space & Budget Configuration

Using a deterministic random generator (`RANDOM_SEARCH_SEED = 42`), `generate_candidates()` samples **20 unique configurations** (`TARGET_CANDIDATES = 20`) without replacement from the discrete hyperparameter grid:

| Hyperparameter | Candidate Values | Description |
| :--- | :--- | :--- |
| **`population_size`** | `[8, 10, 12, 15, 18, 20, 24]` | Number of candidate dispatch schedules evolved per generation. |
| **`max_generations`** | `[4, 5, 6, 8, 10, 12]` | Maximum evolutionary iterations per hourly rolling-horizon step. |
| **`mutation_probability`** | `[0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24]` | Per-gene mutation rate applied during offspring generation. |
| **`stagnation_limit`** | `[5, 8, 10]` | Consecutive generations without global best improvement before early stopping. |

### Execution Time Guardrails
* **Total Time Budget (`TIME_BUDGET_SECONDS`):** `18,000 s` (300 minutes / 5 hours).
* **Safety Buffer (`STOP_RESERVE_SECONDS`):** `60 s` reserve checked both between candidates and before every simulated hour. If `TimeoutError` is triggered mid-candidate, the partial evaluation is discarded so incomplete runs never skew final rankings.
* **Configuration Isolation:** `run_tuning()` caches `cfg.GA_MUTATION_PROBABILITY` and `cfg.GA_STAGNATION_LIMIT` before execution and restores them inside a `finally` block.

---

## 2. Evaluation Window Selection Strategy

To ensure every candidate is tested under identical, high-impact operating conditions while keeping runtime tractable, `select_evaluation_windows()` extracts two non-overlapping **6-hour windows** (`EVALUATION_WINDOW_HOURS = 6`) from `simulation_data`:

1. **`W1_Grid_Outage` (Grid Contingency Window):**
   Locates the first utility grid outage (`grid == 0`) in the simulation timeline and starts the 6-hour window **2 hours prior** (`max(0, outage_index - 2)`), testing pre-outage battery preparation, islanded operation, and post-outage restoration hedging.
2. **`W2_High_Net_Demand` (Peak Deficit Window):**
   Scans all remaining non-overlapping 6-hour blocks with 100% component availability and selects the window maximizing net energy deficit:
   $$\max \sum_{t=0}^{5} \left( E_{\text{EV demand}}(t) - E_{\text{PV}}(t) \right)$$
   *(Fallback: If no grid outage exists in the dataset, a single 6-hour window `W1_Random` is sampled using `WINDOW_SELECTION_SEED = 42`.)*

---

## 3. Closed-Loop Rolling-Horizon Evaluation

For each selected window, `evaluate_window()` executes an hour-by-hour closed-loop simulation (`6 hours` per window, `12 hours` total per candidate):

1. **State Reconstruction (`prepare_window_state`):**
   Concatenates historical data with simulation observations prior to `start_index` and replays historical availability through `FailureMonitor(recovery_confirmation_hours=2)` so fault timers match true system state at $t = 0$.
2. **Hourly Forecast & Scenario Generation (`prepare_hour_scenarios`):**
   At each hour $h$:
   * Updates `FailureMonitor` with current asset availability.
   * Generates a 24-hour recursive ML forecast (`generate_rolling_forecast`).
   * Combines active failures and scheduled disconnections (`get_announced_disconnections`) into `component_availability` and builds the 5 weighted stochastic scenarios.
3. **GA Optimization & Execution:**
   Runs `optimize_dispatch(..., horizon_hours=cfg.FORECAST_HORIZON)` starting from the current `battery_energy`, extracts hour-0 control actions (`best_dispatch.iloc[0]`), advances physical battery energy via `pipeline.simulate_hour()`, and appends the observed interval to `history`.

---

## 4. Candidate Ranking Criteria

After evaluating candidates, `analyse_results()` filters for `status == "success"` and ranks configurations using lexicographic sorting:

1. **Feasibility First:** Candidates with `constraint_violations == 0` are strictly prioritized over infeasible configurations.
2. **Primary Objective:** Lowest `total_operating_cost` (LKR) summed across both 6-hour evaluation windows.
3. **Tie-Breakers:** Lowest `total_ev_unserved_kwh`, followed by fastest `mean_ga_runtime_seconds` per hourly dispatch step.

*(If no candidate achieves zero constraint violations, all successful candidates are ranked by fewest `constraint_violations` first, then lowest `total_operating_cost`.)*

---

## 5. Output Artifacts (`results/ga_tuning/`)

Checkpoints are written after every completed candidate so progress is preserved if the time budget expires early:

| Artifact Path | Format | Contents |
| :--- | :--- | :--- |
| `results/ga_tuning/tuning_results.csv` | CSV | Raw per-candidate metrics, runtimes, status/error logs, and JSON-serialized per-window breakdowns (`window_results`). |
| `results/ga_tuning/tuning_summary.csv` | CSV | Ranked table of all successful candidates ordered by feasibility, cost, unserved EV energy, and runtime. |
| `results/ga_tuning/best_configuration.json` | JSON | Recommended hyperparameter dictionary (`population_size`, `max_generations`, `mutation_probability`, `stagnation_limit`) and performance summary for rank #1. |
| `results/ga_tuning/tuning_report.txt` | Text | Human-readable summary report containing the full ranked table and formatted JSON configuration. |

---

## 6. Core Functions Reference

| Function | Purpose | Returns |
| :--- | :--- | :--- |
| `load_tuning_data()` | Loads historical/simulation datasets, validates timeline continuity, and loads trained RF models and feature lists. | `tuple` (`historical_data`, `simulation_data`, `solar_model`, `ev_model`, `solar_features`, `ev_features`) |
| `select_evaluation_windows(simulation_data)` | Identifies `W1_Grid_Outage` and `W2_High_Net_Demand` 6-hour test windows. | `list[dict]` (window IDs, start timestamps, and indices) |
| `prepare_window_state(...)` | Rebuilds pre-window ML history and `FailureMonitor` state without lookahead leakage. | `tuple` (`history`, `failure_monitor`) |
| `prepare_hour_scenarios(...)` | Generates rolling 24-hour forecasts, failure-aware availability masks, and 5 stochastic scenarios for one step. | `tuple` (`scenarios`, `effective_current`) |
| `evaluate_window(...)` | Runs a 6-hour closed-loop rolling-horizon simulation for one candidate on one window. | `dict` (`metrics`, `dispatch`, `optimisation`, `simulation` DataFrames) |
| `generate_candidates()` | Samples `TARGET_CANDIDATES` unique hyperparameter combinations using `RANDOM_SEARCH_SEED`. | `list[dict]` |
| `evaluate_candidate(...)` | Evaluates one hyperparameter configuration across all windows and aggregates cost, fulfilment, fuel, and runtime metrics. | `dict` (complete candidate evaluation record) |
| `run_tuning()` | Manages the time-bounded random search loop, checkpoint saving, and config restoration. | `list[dict]` (all candidate records) |
| `analyse_results(records)` | Ranks completed candidates and writes `tuning_summary.csv`, `best_configuration.json`, and `tuning_report.txt`. | `tuple[pd.DataFrame, dict]` (`ranking`, `recommended`) |
