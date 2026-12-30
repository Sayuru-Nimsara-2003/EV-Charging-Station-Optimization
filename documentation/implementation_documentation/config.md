

# System Configuration & Physical Parameter Specifications (`config/system_config.py`)

## Overview

The `config/system_config.py` module serves as the single source of truth for all hardware capacities, operating limits, PUCSL EVC-2 electricity tariffs, stochastic scenario weights, Genetic Algorithm (GA) hyperparameters, fitness penalty rates, and workspace paths across the solar-battery-diesel-grid Electric Vehicle (EV) charging station Energy Management System (EMS).

Rather than hardcoding physical ratings or economic rates inside individual simulation, forecasting, or optimization modules, every subsystem imports `config.system_config` as `cfg`. On module import, `validate_configuration()` runs automatically to enforce physical, electrical, and mathematical consistency across all parameters.

---

## 1. Project Paths & Temporal Simulation Settings

### 1.1 Workspace Directory Paths

`BASE_DIR` is resolved dynamically relative to `config/system_config.py` using `Path(__file__).resolve().parent.parent`. Three core output directories are created on import via `mkdir(parents=True, exist_ok=True)`.

| Constant | Resolved Path | Role |
|---|---|---|
| `DATA_DIR` | `<BASE_DIR>/data/datasets` | Synthetic historical, simulation, and stress-test CSV datasets. |
| `MODEL_DIR` | `<BASE_DIR>/ml/models` | Serialized Machine Learning models (`solar_model.joblib`, `ev_model.joblib`) and feature manifests. |
| `RESULTS_DIR` | `<BASE_DIR>/results` | Closed-loop simulation logs, stress-test reports, and evaluation outputs. |

### 1.2 General & Historical Horizon Parameters

| Constant | Value | Units | Description |
|---|---:|---|---|
| `RANDOM_SEED` | 100 | — | Default global seed governing reproducible dataset generation and GA execution. |
| `SIMULATION_START_DATE` | `"2026-01-01"` | ISO Date | Start timestamp anchor for simulation runs. |
| `SIMULATION_DAYS` | 90 | days | Primary simulation horizon length. |
| `INTERVALS_PER_DAY` | 24 | steps/day | Number of discrete control intervals per 24-hour day. |
| `SIMULATION_INTERVALS` | 2160 | steps | Total simulation intervals (90 × 24). |
| `TIME_STEP_HOURS` | 1.0 | hours | Discrete simulation and dispatch interval duration (\(\Delta t\)). |
| `FORECAST_HORIZON` | 24 | hours | Receding lookahead window length for ML forecasts and GA chromosomes. |
| `HISTORICAL_DAYS` | 90 | days | Length of synthetic historical dataset (2,160 hourly intervals). |
| `TRAIN_DAYS` | 60 | days | Training split duration (`TRAIN_SAMPLES = 1,440`). |
| `VALIDATION_DAYS` | 15 | days | Validation split duration (`VALIDATION_SAMPLES = 360`). |
| `TEST_DAYS` | 15 | days | Test split duration (`TEST_SAMPLES = 360`; `TOTAL_HISTORICAL_SAMPLES = 2,160`). |

---

## 2. Microgrid Hardware & EV Charging Infrastructure Specifications

### 2.1 Solar Photovoltaic (PV) System

| Constant | Value | Units | Physical Role |
|---|---:|---|---|
| `PV_CAPACITY_KWP` | 60.5 | kWp | Installed DC nameplate capacity of the solar array. |
| `PV_INVERTER_CAPACITY_KW` | 60.0 | kW | Maximum AC active power output ceiling (inverter clipping limit). |
| `PV_SYSTEM_EFFICIENCY` | 0.95 | — | Aggregate PV system conversion efficiency factor. |

### 2.2 Stationary Battery Energy Storage System (BESS)

| Constant | Value | Units | Operational Constraint |
|---|---:|---|---|
| `BATTERY_CAPACITY_KWH` | 200.0 | kWh | Total nameplate storage capacity (\(E_{\text{batt,cap}}\)). |
| `BATTERY_MIN_ENERGY_KWH` | 40.0 | kWh | Minimum allowable stored energy (20% of total capacity, \(E_{\text{batt,min}}\)). |
| `BATTERY_MAX_ENERGY_KWH` | 200.0 | kWh | Maximum allowable stored energy (100% of total capacity, \(E_{\text{batt,max}}\)). |
| `BATTERY_INITIAL_ENERGY_KWH` | 120.0 | kWh | Default initial stored energy (60% State-of-Charge, \(E_{\text{batt,init}}\)). |
| `BATTERY_MAX_CHARGE_POWER_KW` | 100.0 | kW | Maximum continuous charging power rate. |
| `BATTERY_MAX_DISCHARGE_POWER_KW` | 100.0 | kW | Maximum continuous discharging power rate. |
| `BATTERY_CHARGE_EFFICIENCY` | 0.95 | — | One-way charging efficiency (\(\eta_{\text{chg}}\)). |
| `BATTERY_DISCHARGE_EFFICIENCY` | 0.95 | — | One-way discharging efficiency (\(\eta_{\text{dis}}\); round-trip efficiency ≈ 90.25%). |
| `BATTERY_DEGRADATION_COST_PER_KWH` | 15.0 | LKR/kWh | Throughput wear cost applied per kWh charged/discharged. |

**Design justification:** Enforcing a 40.0 kWh (20%) minimum energy floor preserves emergency reserve headroom and protects battery longevity while maintaining 160.0 kWh of usable energy swing (40–200 kWh).

### 2.3 Utility Grid Interconnection (CEB / LECO 11 kV / 400 V Bulk Supply)

| Constant | Value | Units | Specification |
|---|---:|---|---|
| `GRID_TRANSFORMER_CAPACITY_KVA` | 100.0 | kVA | Dedicated step-down transformer apparent power rating. |
| `GRID_POWER_FACTOR` | 0.85 | — | Operating power factor governing active power ceiling. |
| `GRID_MAX_IMPORT_POWER_KW` | 85.0 | kW | Maximum active import limit (100.0 kVA × 0.85 = 85.0 kW). |
| `GRID_EXPORT_ALLOWED` | `False` | bool | Zero-export interconnection policy (0.0 kW export). |

### 2.4 Backup Diesel Generator

| Constant | Value | Units | Specification |
|---|---:|---|---|
| `GENERATOR_STANDBY_CAPACITY_KVA` | 150.0 | kVA | Standby apparent power rating. |
| `GENERATOR_POWER_FACTOR` | 0.80 | — | Rated generator power factor (150.0 kVA × 0.80 = 120.0 kW). |
| `GENERATOR_PRIME_POWER_KW` | 120.0 | kW | Maximum continuous prime active power output (\(P_{\text{gen,prime}}\)). |
| `GENERATOR_MINIMUM_OUTPUT_KW` | 24.0 | kW | Minimum stable dispatch threshold (\(P_{\text{gen,min}}\)). |
| `GENERATOR_MINIMUM_OUTPUT_RATIO` | 0.20 | — | Derived minimum loading ratio (24.0 / 120.0 = 0.20). |
| `GENERATOR_FUEL_PRICE_PER_LITRE` | 350.0 | LKR/L | Baseline diesel fuel price as of 2026-01-01. |
| `GENERATOR_FUEL_CONSUMPTION_LITRES_PER_KWH` | 0.30 | L/kWh | Specific fuel consumption rate (105.0 LKR/kWh marginal fuel cost). |

### 2.5 EV Charging Infrastructure

| Asset Group | Constants | Per-Unit Rating | Total Capacity |
|---|---|---:|---:|
| DC Fast Charger | `DC_CHARGER_COUNT = 1`, `DC_CHARGER_OUTPUT_POWER_KW = 120.0`, `DC_CHARGER_EFFICIENCY = 0.94` | 120.0 kW | 120.0 kW (`TOTAL_DC_CHARGING_OUTPUT_KW`) |
| AC Level-2 Chargers | `AC_CHARGER_COUNT = 4`, `AC_CHARGER_OUTPUT_POWER_KW = 11.0`, `AC_CHARGER_EFFICIENCY = 0.92` | 11.0 kW | 44.0 kW (`TOTAL_AC_CHARGING_OUTPUT_KW`) |
| Station Aggregate | `TOTAL_EV_CHARGING_OUTPUT_KW`, `TOTAL_EV_BAYS = 6` | — | 164.0 kW (120.0 + 44.0 kW) |

---

## 3. PUCSL EVC-2 Electricity Tariff & Fitness Penalty Rates

All economic parameters are denominated in Sri Lankan Rupees (LKR), structured around the Public Utilities Commission of Sri Lanka (PUCSL) EVC-2 electric vehicle charging tariff category.

### 3.1 PUCSL EVC-2 Tariff Structure

| Parameter | Constant Name | Value | Units |
|---|---|---:|---|
| Peak Grid Import Tariff (18:30–22:30 / 18:00–21:59) | `GRID_TARIFF_PEAK_PER_KWH` | 70.0 | LKR/kWh |
| Daytime Grid Import Tariff | `GRID_TARIFF_DAY_PER_KWH` | 15.0 | LKR/kWh |
| Off-Peak Grid Import Tariff | `GRID_TARIFF_OFF_PEAK_PER_KWH` | 15.0 | LKR/kWh |
| Maximum Demand Charge | `GRID_MAX_DEMAND_CHARGE_PER_KVA` | 1500.0 | LKR/kVA |
| Monthly Fixed Charge | `GRID_FIXED_CHARGE_PER_MONTH` | 5000.0 | LKR/month |
| SSCL Tax Rate | `GRID_SSCL_TAX_RATE` | 0.025 | 2.5% |

### 3.2 Objective Function Penalty Weights

| Penalty Component | Constant Name | Value | Units |
|---|---|---:|---|
| Unserved EV Demand Penalty | `UNSERVED_EV_ENERGY_PENALTY_PER_KWH` | 500.0 | LKR/kWh |
| Physical Constraint Violation Penalty | `CONSTRAINT_VIOLATION_PENALTY` | 1,000,000.0 | LKR/violation |
| Terminal Battery Reserve Shortfall Penalty | `TERMINAL_BATTERY_PENALTY_PER_KWH` | 75.0 | LKR/kWh |
| Wasted / Unabsorbed Non-PV Energy Penalty | `WASTED_NON_PV_ENERGY_PENALTY_PER_KWH` | 250.0 | LKR/kWh |

**Economic Merit-Order Insight:** Under PUCSL EVC-2 rates (15.0 LKR/kWh day/off-peak vs. 70.0 LKR/kWh peak), charging the battery during day or off-peak windows (15.0 LKR/kWh + 15.0 LKR/kWh degradation) directly undercuts the 70.0 LKR/kWh evening peak tariff. Meanwhile, running the diesel generator (0.30 L/kWh × 350.0 LKR/L = 105.0 LKR/kWh) remains substantially cheaper than incurring the 500.0 LKR/kWh unserved EV demand penalty during grid blackouts.

---

## 4. Genetic Algorithm & Stochastic Scenario Parameters

### 4.1 GA Encoding & Search Hyperparameters

| Constant | Value | Description |
|---|---:|---|
| `GA_POPULATION_SIZE` | 30 | Number of candidate dispatch chromosomes evaluated per generation. |
| `GA_MAX_GENERATIONS` | 40 | Maximum evolutionary generations executed per optimization run. |
| `GA_STAGNATION_LIMIT` | 12 | Consecutive generations without fitness improvement before early stopping. |
| `GA_TOURNAMENT_SIZE` | 3 | Number of competitors sampled in tournament parent selection. |
| `GA_CROSSOVER_PROBABILITY` | 0.8 | Probability of recombining selected parent pairs. |
| `GA_MUTATION_PROBABILITY` | 0.08 | Per-gene mutation probability applied to offspring. |
| `GA_ELITISM_COUNT` | 2 | Top individuals preserved unchanged across generations. |
| `GA_CHROMOSOME_HOURS` | 24 | Planning horizon encoded in each chromosome. |
| `GA_GENES_PER_HOUR` | 6 | Decision variables per hour (`grid_import`, `batt_chg`, `batt_dis`, `gen_kw`, `gen_on`, `ev_kw`). |
| `GA_CHROMOSOME_LENGTH` | 144 | Total chromosome vector length (24 × 6). |

### 4.2 Stochastic Scenario Weights

| Constant | Value | Description |
|---|---|---|
| `SCENARIO_COUNT` | 5 | Number of stochastic forecast/outage scenarios evaluated per chromosome. |
| `SCENARIO_PROBABILITY_WEIGHTS` | `(0.20, 0.20, 0.20, 0.20, 0.20)` | Equal probability weighting (\(w_s = 0.20\) for \(s \in \{0,\dots,4\}\), summing to `1.0`). |

---

## 5. Import-Time Validation (`validate_configuration()`)

`validate_configuration()` executes automatically whenever `config/system_config.py` is imported and enforces ten assertions:

1. `SIMULATION_INTERVALS == SIMULATION_DAYS * INTERVALS_PER_DAY` (`2160 == 90 * 24`).
2. `TOTAL_HISTORICAL_SAMPLES == 2160`.
3. `BATTERY_MIN_ENERGY_KWH <= BATTERY_INITIAL_ENERGY_KWH <= BATTERY_MAX_ENERGY_KWH` (`40.0 <= 120.0 <= 200.0`).
4. `BATTERY_MAX_ENERGY_KWH == BATTERY_CAPACITY_KWH` (`200.0`).
5. `GRID_MAX_IMPORT_POWER_KW <= GRID_TRANSFORMER_CAPACITY_KVA * GRID_POWER_FACTOR` (`85.0 <= 100.0 * 0.85`).
6. `GENERATOR_PRIME_POWER_KW <= GENERATOR_STANDBY_CAPACITY_KVA * GENERATOR_POWER_FACTOR` (`120.0 <= 150.0 * 0.80`).
7. `len(SCENARIO_PROBABILITY_WEIGHTS) == SCENARIO_COUNT` (`5`).
8. `abs(sum(SCENARIO_PROBABILITY_WEIGHTS) - 1.0) < 1e-9`.
9. `GA_ELITISM_COUNT < GA_POPULATION_SIZE` (`2 < 30`) and `GA_CHROMOSOME_LENGTH == 144`.
10. All three grid tariff rates (`GRID_TARIFF_PEAK_PER_KWH`, `GRID_TARIFF_DAY_PER_KWH`, `GRID_TARIFF_OFF_PEAK_PER_KWH`) are strictly positive.

---

## 6. Pipeline Integration & Overall Role

`config/system_config.py` anchors every layer of the repository:

| Consuming Module | Parameters Imported |
|---|---|
| `data/generate_dataset.py` & `ga/generate_stress_dataset.py` | Directory paths (`DATA_DIR`), horizon settings (`HISTORICAL_DAYS`, `SIMULATION_DAYS`, `INTERVALS_PER_DAY`), PV ratings (`60.5 kWp` / `60.0 kW`), and charger capacities (`120 kW` DC, `4 × 11 kW` AC). |
| `ml/forecasting_utils.py` & Model Training | `MODEL_DIR`, `FORECAST_HORIZON`, `TRAIN_DAYS`/`VALIDATION_DAYS`/`TEST_DAYS`, and `RANDOM_SEED`. |
| `ga/chromosome.py`, `ga/operators.py`, `ga/fitness.py`, `ga/optimizer.py` | Gene counts (`6`), hardware ceilings (`85 kW` grid, `100 kW` battery, `120 kW` diesel, `164 kW` EV), GA hyperparameters (`30` pop, `40` gen, `12` stagnation), `SCENARIO_PROBABILITY_WEIGHTS`, and penalty rates. |
| `simulation/energy_simulator.py` | Hardware efficiencies, battery energy bounds (`40–200 kWh`), diesel fuel consumption (`0.30 L/kWh` at `350 LKR/L`), PUCSL EVC-2 tariffs (`70/15/15 LKR/kWh`), and penalty rates. |
| `main.py`, `stress_test_optimizer.py`, `EMS_Evaluation.ipynb` | Workspace paths, horizon lengths, GA parameters, and physical/economic constants for closed-loop execution and post-run evaluation. |

