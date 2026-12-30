# Genetic Algorithm Optimization Engine & Rolling-Horizon Controller (`ga/optimizer.py`)

## Overview

The `ga/optimizer.py` module serves as the central orchestration engine for the Genetic Algorithm (GA) microgrid and EV-charging dispatch optimizer. It integrates population initialization, stochastic multi-scenario fitness evaluation, evolutionary selection/recombination/mutation operators, convergence monitoring, and multi-day rolling-horizon execution into a cohesive optimization pipeline.

In addition to single-window optimization (`optimize_schedule()`), the module implements a rolling-horizon dispatch controller (`run_rolling_horizon_optimization()`) that advances step-by-step across multi-day forecasts, locking in immediate control actions and propagating simulated physical battery State-of-Charge (SoC) between consecutive planning windows.

## 1. GA Hyperparameters & Configuration

### 1.1 `GAConfig` Dataclass

**Class:** `GAConfig`

`GAConfig` encapsulates all evolutionary search and termination parameters, defaulting to system-wide constants defined in `config/system_config.py`:

| Parameter | Default Source | Description |
|---|---|---|
| `population_size` | `cfg.GA_POPULATION_SIZE` | Number of candidate dispatch chromosomes evaluated per generation (\(N \geq 2\)). |
| `generations` | `cfg.GA_GENERATIONS` | Maximum number of evolutionary generations executed per optimization run. |
| `crossover_rate` | `cfg.GA_CROSSOVER_RATE` | Probability \(p_c \in [0, 1]\) of recombining selected parent pairs. |
| `mutation_rate` | `cfg.GA_MUTATION_RATE` | Per-gene mutation probability \(p_m \in [0, 1]\) applied to offspring. |
| `mutation_strength` | `cfg.GA_MUTATION_STRENGTH` | Standard deviation scaling factor \(\sigma_{\text{mut}} > 0\) relative to each gene's feasible range. |
| `tournament_size` | `cfg.GA_TOURNAMENT_SIZE` | Number of competitors \(k \in [1, N]\) drawn in tournament parent selection. |
| `elite_count` | `cfg.GA_ELITE_COUNT` | Number of top-performing individuals \(E \in [0, N - 1]\) preserved unchanged via elitism. |
| `crossover_method` | `"two_point"` | Recombination mode passed to `crossover()` (`"two_point"`, `"uniform"`, or `"blend"`). |
| `early_stopping_patience` | `30` (`None` disables) | Consecutive generations without fitness improvement before terminating early. |
| `improvement_tolerance` | `1e-4` | Minimum reduction in best fitness required to reset the stagnation counter. |
| `random_seed` | `cfg.RANDOM_SEED` | Seed passed to `np.random.default_rng()` for reproducible optimization runs. |

**Validation (`GAConfig.validate()`):** Verifies positive population/generation counts, valid probability intervals \([0, 1]\), strictly positive mutation strength, valid tournament and elite bounds relative to `population_size`, supported crossover method names, and positive patience/tolerance thresholds.

**Design justification:** Centralizing evolutionary hyperparameters inside a validated dataclass isolates algorithm tuning from physical system constants while supporting per-experiment overrides without modifying global configuration files.

## 2. Single-Horizon Optimization Loop

**Function:** `optimize_schedule()`

`optimize_schedule()` executes the complete evolutionary optimization workflow over a single forecast horizon (typically 24 hours).

### 2.1 Execution Pipeline

1. **Input Preparation & Scenario Construction:**
   - Extracts `tariff_periods` from `forecast["tariff_period"]` (if omitted) and auto-detects component/charger availability columns (`grid_available`, `pv_system_available`, `battery_available`, `generator_available`, `dc_charger_*_available`, `ac_charger_*_available`).
   - Calls `create_forecast_scenarios()` to construct the **5 weighted operating scenarios** representing solar/EV forecast uncertainty and grid outage restoration buffers.
   - Builds a repaired availability DataFrame aligned with the nominal scenario (`scenarios[0]`) for constraint repair during population initialization and mutation.

2. **Hybrid Population Initialization & Generation 0 Evaluation:**
   - Initializes \(N\) feasible chromosomes via `create_initial_population()` (40% random, 60% domain heuristics seeded from `scenarios[0]`).
   - Evaluates every candidate across all 5 scenarios using `evaluate_chromosome(..., return_details=False)` to minimize memory overhead during search.

3. **Generational Evolution (`gen = 1 ... generations`):**
   - **Elitism:** Preserves the top \(E\) individuals via `apply_elitism()`.
   - **Offspring Generation:** Repeatedly selects two parents via `tournament_selection()`, recombines them with `crossover()`, and perturbs/repairs each child with `mutate()` (passing `forecast=scenarios[0]` to enforce forecast-aware power balance).
   - **Population Replacement & Evaluation:** Evaluates the new generation, updates the global incumbent best chromosome whenever fitness improves by more than `improvement_tolerance`, and records per-generation telemetry (`best_fitness`, `mean_fitness`, `std_fitness`, `best_operating_cost`, `best_unserved_ev_kwh`, `best_constraint_violations`).

4. **Early Stopping & Final Detailed Decoding:**
   - Terminates early if `stagnant_generations >= early_stopping_patience`.
   - Re-evaluates the final winning chromosome once with `return_details=True` to capture complete per-scenario simulation DataFrames and metrics, and decodes the optimal hourly schedule via `decode_chromosome()`.

### 2.2 Output Structure

`optimize_schedule()` returns a structured dictionary containing:

- `best_chromosome` (`np.ndarray`) & `best_dispatch` (`pd.DataFrame`): Optimal decision vector and repaired hourly dispatch schedule.
- `best_fitness` (`float`): Minimum probability-weighted multi-scenario objective value achieved.
- `best_evaluation` (`dict`): Full multi-scenario evaluation including `scenario_results` and `simulation_results`.
- `history` (`pd.DataFrame`): Generation-by-generation convergence metrics.
- `scenarios` (`list[pd.DataFrame]`): The 5 generated operating scenarios used during evaluation.
- `generations_completed` (`int`), `converged_early` (`bool`), `runtime_seconds` (`float`), and `config` (`dict`).

## 3. Rolling-Horizon Multi-Day Optimization

**Function:** `run_rolling_horizon_optimization()`

For multi-day operational simulations (e.g., 7-day or 30-day evaluations), optimizing the entire time series in a single chromosome is intractable and unrealistic because future forecasts update continuously. `run_rolling_horizon_optimization()` implements a receding-horizon Model Predictive Control (MPC)-style wrapper around the GA.

### 3.1 Rolling Window Mechanics

Given a multi-day `forecast` DataFrame of total length \(T\), planning horizon \(H\) (`horizon_hours`, default `24`), and execution step \(S\) (`step_hours`, default `6`):

1. **Window Extraction:** At start index \(t_0 \in \{0, S, 2S, \dots\}\), slices `window_forecast = forecast.iloc[t_0 : t_0 + H]`. If the remaining tail is shorter than \(H\), the final window is padded by repeating the last row (`reindex`) so chromosome length remains fixed at \(H \times 6\).
2. **Window Optimization:** Calls `optimize_schedule()` using the current battery energy \(E_{\text{batt}}(t_0)\) as `initial_battery_energy` and deterministic per-window RNG seeding (`seed + window_idx`).
3. **Action Commitment (`step_hours`):** Extracts only the first \(K = \min(S, T - t_0)\) intervals of `best_dispatch` and appends them to the executed schedule.
4. **Physical State Propagation:** Simulates the \(K\) committed intervals under the **actual/nominal** window conditions (`window_actual`) using `simulate_schedule()` to obtain the realized ending battery energy:

\[
E_{\text{batt}}(t_0 + K) = E_{\text{batt,sim}}(K - 1)
\]

This realized energy becomes `initial_battery_energy` for the next rolling window starting at \(t_0 + S\).

**Design justification:** Re-optimizing every `step_hours` (e.g., every 6 hours) with a 24-hour lookahead allows the battery to pre-charge ahead of upcoming peak tariffs or scheduled grid outages while continuously correcting State-of-Charge drift caused by forecast errors in earlier steps.

## 4. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `GAConfig.validate()` | Validates all GA hyperparameters, rates, tournament/elite sizes, and stopping thresholds. | Instance attributes of `GAConfig` | `None`; raises `ValueError` on invalid settings. |
| `_extract_availability_df(...)` | Extracts valid binary component/charger availability columns from a forecast DataFrame. | `forecast` (`pd.DataFrame`) | `pd.DataFrame` of availability columns or `None`. |
| `optimize_schedule(...)` | Runs single-horizon multi-scenario GA optimization and returns the optimal schedule and history. | `forecast`, `tariff_periods`, `grid_availability`, `component_availability`, `initial_battery_energy`, `ga_config`, `verbose` | `dict` containing `best_dispatch`, `best_fitness`, `best_evaluation`, `history`, `scenarios`, and runtime stats. |
| `run_rolling_horizon_optimization(...)` | Executes receding-horizon GA optimization across multi-day forecasts with SoC state propagation. | `forecast`, `horizon_hours`, `step_hours`, `initial_battery_energy`, `ga_config`, `verbose` | `dict` containing concatenated `executed_dispatch`, `simulation_results`, `simulation_metrics`, and `window_summaries`. |

## 5. Pipeline Integration

`ga/optimizer.py` sits at the top of the `ga/` package, coordinating every component of the evolutionary optimization and simulation stack.

| Module | Integration |
|---|---|
| `config/system_config.py` | Provides default GA hyperparameters (`GA_POPULATION_SIZE`, `GA_GENERATIONS`, etc.), `BATTERY_INITIAL_ENERGY_KWH`, and `RANDOM_SEED`. |
| `ga/chromosome.py` | Supplies `create_initial_population()`, `prepare_availability()`, and `decode_chromosome()` for seeding and decoding schedules. |
| `ga/fitness.py` | Supplies `create_forecast_scenarios()` and `evaluate_chromosome()` for weighted multi-scenario objective evaluation. |
| `ga/operators.py` | Supplies `apply_elitism()`, `tournament_selection()`, `crossover()`, and `mutate()` for generational population evolution. |
| `simulation/energy_simulator.py` | Uses `simulate_schedule()` and `calculate_simulation_metrics()` in `run_rolling_horizon_optimization()` to propagate battery SoC between windows and evaluate the full multi-day executed schedule. |

## 6. Overall Role in the Optimization System

The optimizer module operationalizes the entire microgrid dispatch search. By combining seeded initialization, multi-scenario fitness evaluation, constrained evolutionary operators, early-stopping convergence control, and rolling-horizon state feedback, `ga/optimizer.py` transforms raw solar and EV demand forecasts into feasible, cost-effective, and outage-resilient dispatch schedules suitable for both single-day planning and continuous multi-day operation.