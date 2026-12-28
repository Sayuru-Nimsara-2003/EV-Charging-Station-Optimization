# Monthly Scenario Compatibility Test (`test_optimizer.py`)

## Overview
The `test_optimizer.py` module validates the tuned Genetic Algorithm configuration (**Candidate `C002`**) across a full monthly simulation dataset. It systematically extracts diverse 12-hour operating windows—covering every recorded announced and unannounced equipment failure, peak EV charging demand, minimum solar generation, normal operation, and random samples—and runs a rolling 24-hour lookahead optimization at every hour to verify convergence, runtime performance, and component-availability handling.

---

## 1. Tuned GA Configuration (`C002`)

The script locks in the optimal hyperparameter set identified during tuning (`C002`) alongside test window parameters:

| Parameter | Value | Description |
| :--- | :---: | :--- |
| **`BEST_POPULATION_SIZE`** | `15` | Number of candidate dispatch schedules evolved per generation. |
| **`BEST_MAX_GENERATIONS`** | `25` | Maximum evolutionary iterations per hourly rolling-horizon run. |
| **`BEST_MUTATION_PROBABILITY`** | `0.04` | Per-gene mutation rate applied during offspring creation. |
| **`BEST_STAGNATION_LIMIT`** | `7` | Consecutive generations without global best improvement before early stopping. |
| **`TEST_WINDOW_HOURS`** | `12` | Duration of each independent evaluation window (12 rolling steps per window). |
| **`PLANNING_HORIZON_HOURS`** | `24` | Lookahead horizon optimized at every hourly step. |
| **`RANDOM_WINDOWS`** | `3` | Number of additional non-overlapping random 12-hour windows sampled (`TEST_SEED = 42`). |

---

## 2. Automated Test Window Selection (`select_test_windows`)

Rather than evaluating only average operating days, `select_test_windows()` automatically constructs a comprehensive suite of 12-hour test windows from `simulation_data` and `simulation_events.csv` (merging duplicate start indices and combining scenario labels):

1. **Every Recorded Failure Event (`announced_<comp>_<class>` / `unannounced_<comp>_<class>`):**
   Finds every row in `simulation_events.csv` where `event_type == "failure"` and anchors a 12-hour window **6 hours before** the fault onset (`event_index - 6`) to capture pre-event preparation, fault response, and recovery.
2. **Peak EV Demand (`high_ev_demand`):**
   Identifies the 12-hour period with the maximum rolling sum of `ev_demand_kwh`.
3. **Minimum Solar Generation (`low_solar_generation`):**
   Identifies the 12-hour period with the minimum rolling sum of `solar_generation_kwh`.
4. **Normal Operation Baseline (`normal_operation`):**
   Selects the median 12-hour window in which all 9 microgrid/charger assets remain available (`1`) and no failure events overlap.
5. **Random Monthly Samples (`random_monthly_sample`):**
   Samples up to `3` additional distinct start indices without replacement using `TEST_SEED = 42`.

---

## 3. Information-Leakage Controls & Availability Modeling

To mirror real-world EMS deployment, `create_test_availability()` enforces strict causality when constructing the 24-hour availability matrix at each timestamp $t$:

* **Current Observation Carry-Forward:** Initializes all 9 tracked components (`grid`, `pv_system`, `battery`, `generator`, `dc_charger_1`, `ac_charger_1`–`4`) across the 24-hour lookahead using only their currently observed state (`current_row`). Future **unannounced** failures are deliberately hidden from the optimizer.
* **Scheduled Maintenance Integration:** Overlays `0` (unavailable) masks only for events marked `announced == 1` that overlap `[current_timestamp, future_timestamps[-1] + 1h)`.
* **Strict Historical Cutoff:** Each window initializes `history` using only `historical_data` plus `simulation_data` strictly prior to `start_index` (verifying $\ge 168$ hours of history), appending `current_row` only *after* that hour's forecast and optimization complete.

---

## 4. Battery State Progression (`update_estimated_battery_energy`)

Between consecutive hours within a 12-hour window, the stationary battery energy $E_{\text{batt}}$ (reset to `cfg.BATTERY_INITIAL_ENERGY_KWH` at the start of each independent window) is updated from hour-0 dispatch setpoints (`first_dispatch`):

$$E_{\text{batt}}(t+1) = \text{clip}\!\left(E_{\text{batt}}(t) + \left(P_{\text{charge}}(t)\,\eta_{\text{ch}} - \frac{P_{\text{discharge}}(t)}{\eta_{\text{dis}}}\right)\Delta t,\; E_{\min},\; E_{\max}\right)$$

---

## 5. Output Artifacts (`results/monthly_optimizer_tests/`)

Running `run_monthly_scenario_tests()` generates five structured output files for post-run analysis and thesis/report tables:

| Output File | Format | Contents |
| :--- | :--- | :--- |
| `monthly_optimisation_results.csv` | CSV | Hour-by-hour log of battery energy before/after dispatch, best fitness, weighted operating cost, unserved EV energy, generations completed, GA runtime, hour-0 control setpoints, and charger availability counts. |
| `monthly_convergence_history.csv` | CSV | Generation-by-generation fitness trajectories (`best_fitness`, `mean_fitness`, `global_best_fitness`) across all windows and timestamps. |
| `monthly_charger_availability.csv` | CSV | Per-window availability hours, availability percentages, mean available chargers, and full-availability / zero-availability hour counts across the 5 chargers (`dc_charger_1`, `ac_charger_1`–`4`). |
| `monthly_scenario_summary.csv` | CSV | Aggregated mean fitness, mean operating cost, mean unserved EV kWh, GA runtime, and charger availability grouped by scenario label. |
| `monthly_test_report.json` | JSON | Summary metadata covering `C002` parameters, total optimization count, runtime statistics, total unserved EV energy, and dataset-wide charger availability percentages. |

---

## 6. Core Functions Reference

| Function | Purpose | Returns |
| :--- | :--- | :--- |
| `evaluate_population(...)` | Evaluates every chromosome in the population across the 5 stochastic scenarios (`return_details=False`). | `tuple[np.ndarray, list[dict]]` (`fitness_values`, `evaluations`) |
| `optimize_dispatch(...)` | Executes the `C002` GA loop with elitism, tournament selection, crossover, mutation, and stagnation early stopping. | `dict` (`best_chromosome`, `best_dispatch`, `best_fitness`, `best_evaluation`, `history`, `generations_completed`, `horizon_hours`, `configuration`) |
| `select_test_windows(simulation_data, events)` | Extracts sorted, labeled 12-hour test windows covering failures, demand/solar extremes, normal operation, and random samples. | `list[dict]` |
| `calculate_charger_availability(window_data)` | Computes per-charger and fleet-wide availability hours and percentages over a 12-hour window. | `dict` |
| `create_test_availability(...)` | Builds a causal 24-hour component availability DataFrame from current telemetry and announced outage schedules. | `pd.DataFrame` |
| `update_estimated_battery_energy(battery_energy, dispatch_row)` | Updates battery state of energy (kWh) over one time step accounting for charge/discharge efficiencies and capacity bounds. | `float` |
| `run_monthly_scenario_tests()` | End-to-end monthly compatibility test runner that validates inputs, runs all windows, prints summaries, and saves CSV/JSON reports. | `tuple[pd.DataFrame, pd.DataFrame]` (`optimisation_df`, `summary_df`) |
