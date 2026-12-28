# Configuration Module (`config.py`)

## Overview
This module serves as the centralized configuration hub for the **EV Charging Station Energy Management System (EMS)** simulation and optimization framework. It defines all filesystem paths, simulation horizons, physical microgrid hardware parameters (Solar PV, Battery Energy Storage System, Utility Grid, Diesel Generator, and EV Chargers), Sri Lankan utility tariff structures (PUCSL EVC-2), and Genetic Algorithm (GA) hyperparameters.

---

## 1. Project Directory Structure
Automatically resolves the repository root (`BASE_DIR`) and ensures required output directories exist upon import:

| Constant | Path | Purpose |
| :--- | :--- | :--- |
| `DATA_DIR` | `<BASE_DIR>/data/datasets` | Stores synthetic/historical datasets for solar, EV load, and grid events. |
| `MODEL_DIR` | `<BASE_DIR>/ml/models` | Stores trained Machine Learning forecasting models. |
| `RESULTS_DIR` | `<BASE_DIR>/results` | Stores simulation logs, GA dispatch schedules, and evaluation metrics. |

---

## 2. Simulation & Dataset Horizons

### General Simulation Parameters
* **`RANDOM_SEED` (`42`):** Fixed seed for reproducibility across data generation, ML training, and GA runs.
* **`SIMULATION_START_DATE` (`"2026-01-01"`):** Baseline start date for time-series indexing.
* **`SIMULATION_DAYS` (`90`):** Total evaluation period in days.
* **`INTERVALS_PER_DAY` (`24`) / `TIME_STEP_HOURS` (`1.0`):** Hourly simulation resolution (`2,160` total intervals).
* **`FORECAST_HORIZON` (`24`):** Rolling lookahead window (in hours) used by the ML forecaster and GA optimizer.

### Historical Dataset Splits
Total historical window of **90 days (`2,160` hourly samples)** partitioned chronologically for ML model development:
* **Training (`TRAIN_DAYS`):** 60 days (`1,440` samples)
* **Validation (`VALIDATION_DAYS`):** 15 days (`360` samples)
* **Testing (`TEST_DAYS`):** 15 days (`360` samples)

---

## 3. Microgrid Hardware Specifications

### Solar PV System

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `PV_CAPACITY_KWP` | `60.5 kWp` | Total installed DC peak capacity of the solar array. |
| `PV_INVERTER_CAPACITY_KW` | `60.0 kW` | Maximum AC active power output limit of the PV inverter. |
| `PV_SYSTEM_EFFICIENCY` | `0.95` | Overall system conversion efficiency (accounting for wiring/soiling losses). |

### Stationary Battery Energy Storage System (BESS)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `BATTERY_CAPACITY_KWH` | `200.0 kWh` | Total nameplate energy capacity. |
| `BATTERY_MIN_ENERGY_KWH` | `40.0 kWh` | Minimum allowable State of Charge (20% DoD protection limit). |
| `BATTERY_MAX_ENERGY_KWH` | `200.0 kWh` | Maximum allowable State of Charge (100%). |
| `BATTERY_INITIAL_ENERGY_KWH` | `120.0 kWh` | Starting energy level at $t = 0$ (60% SoC). |
| `BATTERY_MAX_CHARGE_POWER_KW` | `100.0 kW` | Maximum charging power rate. |
| `BATTERY_MAX_DISCHARGE_POWER_KW` | `100.0 kW` | Maximum discharging power rate. |
| `BATTERY_CHARGE_EFFICIENCY` | `0.95` | Charging conversion efficiency ($\eta_{\text{ch}}$). |
| `BATTERY_DISCHARGE_EFFICIENCY` | `0.95` | Discharging conversion efficiency ($\eta_{\text{dis}}$). |
| `BATTERY_DEGRADATION_COST_PER_KWH` | `15.0 LKR/kWh` | Linear wear-and-tear cost per kWh cycled through the battery. |

### Utility Grid Connection (CEB / LECO Bulk Supply)
Modeled on an **11 kV / 400 V** three-phase bulk supply transformer:
* **`GRID_TRANSFORMER_CAPACITY_KVA` (`100.0 kVA`):** Transformer apparent power rating.
* **`GRID_POWER_FACTOR` (`0.85`):** Assumed operating power factor.
* **`GRID_MAX_IMPORT_POWER_KW` (`85.0 kW`):** Maximum active power import ceiling ($100\text{ kVA} \times 0.85$).
* **`GRID_EXPORT_ALLOWED` (`False`):** Net-metering/export to the utility grid is disabled (zero-export constraint).

### Backup Diesel Generator
* **`GENERATOR_STANDBY_CAPACITY_KVA` (`150.0 kVA`):** Standby apparent power rating.
* **`GENERATOR_POWER_FACTOR` (`0.80`):** Generator power factor.
* **`GENERATOR_PRIME_POWER_KW` (`120.0 kW`):** Maximum continuous active power cap ($150\text{ kVA} \times 0.80$).
* **`GENERATOR_MINIMUM_OUTPUT_KW` (`24.0 kW`):** Minimum stable loading threshold (`20%` of prime power) to prevent wet stacking.
* **`GENERATOR_FUEL_PRICE_PER_LITRE` (`350.0 LKR/L`):** Baseline diesel fuel cost as of `2026-01-01`.
* **`GENERATOR_FUEL_CONSUMPTION_LITRES_PER_KWH` (`0.30 L/kWh`):** Specific fuel consumption rate (yielding an effective marginal generation cost of `105.0 LKR/kWh`).

### EV Charging Infrastructure (6-Bay Hybrid Station)

| Charger Type | Units | Output per Unit | Total Output | Efficiency |
| :--- | :--- | :--- | :--- | :--- |
| **DC Fast Charger** (Dual-port) | `1` (serves 2 bays) | `120.0 kW` | `120.0 kW` | `0.94` |
| **AC Level 2 Charger** | `4` (serves 4 bays) | `11.0 kW` | `44.0 kW` | `0.92` |
| **Total Station Capacity** | **6 Bays** | — | **`164.0 kW`** | — |

---

## 4. Electricity Tariff Structure (PUCSL EVC-2)
Models the Sri Lankan **PUCSL EVC-2** commercial EV charging tariff (> 42 kVA bulk supply, effective `2026-01-01`), adapted to discrete 1-hour intervals:

| Tariff Period | Active Hours | Energy Rate (`LKR/kWh`) |
| :--- | :--- | :--- |
| **Peak** | `18:00 – 22:00` (4 hrs) | `70.0` |
| **Day** | `06:00 – 18:00` (12 hrs) | `15.0` |
| **Off-Peak** | `22:00 – 06:00` (8 hrs) | `15.0` |

**Supplementary Monthly Billing Parameters:**
* **`GRID_MAX_DEMAND_CHARGE_PER_KVA`:** `1,500.0 LKR/kVA`
* **`GRID_FIXED_CHARGE_PER_MONTH`:** `5,000.0 LKR`
* **`GRID_SSCL_TAX_RATE`:** `0.025` (2.5% Social Security Contribution Levy)

---

## 5. Genetic Algorithm & Stochastic Optimization

### GA Hyperparameters
* **`GA_POPULATION_SIZE` (`30`):** Number of candidate schedules per generation.
* **`GA_MAX_GENERATIONS` (`20`):** Maximum evolutionary iterations per hourly rolling-horizon run.
* **`GA_STAGNATION_LIMIT` (`10`):** Early-stopping threshold if best fitness does not improve.
* **`GA_TOURNAMENT_SIZE` (`3`):** Selection pressure for tournament parent selection.
* **`GA_CROSSOVER_PROBABILITY` (`0.8`):** Probability of combining two parent chromosomes.
* **`GA_MUTATION_PROBABILITY` (`0.1`):** Per-gene mutation rate.
* **`GA_ELITISM_COUNT` (`2`):** Top chromosomes preserved unchanged into the next generation.
* **Chromosome Encoding:** `24 hours × 6 decision genes/hour = 144 genes` (`GA_CHROMOSOME_LENGTH`).

### Scenario-Based Uncertainty Modeling
* **`SCENARIO_COUNT` (`5`):** Number of stochastic forecast trajectories evaluated per candidate schedule.
* **`SCENARIO_PROBABILITY_WEIGHTS`:** Equal probability weighting `(0.20, 0.20, 0.20, 0.20, 0.20)`.

### Fitness Function Penalties (Currency: LKR)

| Penalty Constant | Value | Purpose |
| :--- | :--- | :--- |
| `UNSERVED_EV_ENERGY_PENALTY_PER_KWH` | `500.0 LKR/kWh` | Soft penalty (~7× peak grid tariff) discouraging EV demand curtailment. |
| `CONSTRAINT_VIOLATION_PENALTY` | `1,000,000.0 LKR` | Hard penalty applied when physical limits (SoC, transformer, generator min/max) are breached. |
| `TERMINAL_BATTERY_PENALTY_PER_KWH` | `75.0 LKR/kWh` | End-of-horizon SoC deficit penalty (priced above Peak grid `70 LKR` and below Diesel `105 LKR` to prevent myopic battery depletion). |

---

## 6. Validation Function

### `validate_configuration()`
Performs sanity assertions on system constants before running simulations:
* Verifies dataset sample counts (`2,160`), battery SoC bounds, transformer/generator active power derating limits, scenario probability summation (`1.0`), GA chromosome length (`144`), and positive tariff rates.
* *Note:* Currently commented out at the bottom of the file (`# validate_configuration()`). Contains a legacy check `assert SIMULATION_INTERVALS == 168` (7 days) which conflicts with `SIMULATION_DAYS = 90` (`2,160` intervals) if uncommented without updating.
