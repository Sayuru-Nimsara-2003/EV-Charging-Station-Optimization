

# Repository Structure & Architecture Map (`EV-Charging-Station-Optimization`)

## Overview

This repository implements a hybrid **Machine Learning and Genetic Algorithm (ML-GA) Energy Management System (EMS)** for a solar-battery-diesel-grid Electric Vehicle (EV) charging station operating under Sri Lankan PUCSL EVC-2 Time-of-Use (ToU) tariffs.

The system integrates six major subsystems:

1. **Synthetic Data & Fault Generation** (`data/`)
2. **Recursive Random Forest Solar & EV Demand Forecasting** (`ml/`)
3. **Supervisory Fault Monitoring & Adaptive Control** (`control/`)
4. **Multi-Scenario Evolutionary Dispatch Optimization** (`ga/`)
5. **Discrete-Time Physical Microgrid Simulation** (`simulation/`)
6. **Closed-Loop Orchestration & Dual-Mode Evaluation** (`main.py`, `EMS_Evaluation.ipynb`)

---

## 1. Clean Directory Tree

*Excludes `__pycache__` bytecode directories and legacy loose files in `results/`.*

```text
EV-Charging-Station-Optimization/
├── .gitignore
├── EMS_Evaluation.ipynb                 # Dual-mode evaluation notebook (continuous multi-seed + stress tests)
├── main.py                              # Primary closed-loop rolling-horizon ML-GA-control orchestrator
├── README.md                            # Top-level project overview and setup guide
├── requirements.txt                     # Python package dependencies
│
├── config/
│   └── system_config.py                 # Single source of truth for hardware ratings, PUCSL tariffs, GA hyperparameters & paths
│
├── control/
│   ├── __init__.py
│   ├── adaptive_controller.py           # Supervisory mode switching (normal vs. failure_aware) and re-optimization triggers
│   ├── event_manager.py                 # Tracks scheduled/unscheduled outage timelines and advance disconnection announcements
│   └── failure_monitor.py               # Filters transient fault signals and enforces multi-hour recovery confirmation
│
├── data/
│   ├── generate_dataset.py              # Generates 90-day historical and 90-day simulation datasets with outages & EV sessions
│   └── datasets/
│       ├── historical_hourly.csv        # 90-day (2,160 h) historical weather, solar, and EV demand data for ML training
│       ├── simulation_hourly.csv         # 90-day (2,160 h) primary simulation time series with binary component availability
│       ├── simulation_announcements.csv # Advance notices for planned outages (announced == 1)
│       ├── simulation_events.csv        # Master table of injected failure and maintenance intervals
│       ├── simulation_event_log.csv     # Chronological stream of discrete failure and recovery timestamps
│       ├── simulation_ev_sessions.csv  # Individual EV arrival, dwell duration, bay assignment, and requested kWh records
│       ├── simulation_outages.csv       # Grid and equipment outage schedule records
│       ├── test_prolonged_sim.csv       # Extended multi-day blackout test dataset
│       └── stress_test/                 # 14-day (336 h) extreme stress-test dataset (+35% EV surge, monsoon clouds, compound faults)
│           ├── simulation_announcements.csv
│           ├── simulation_events.csv
│           ├── simulation_event_log.csv
│           ├── simulation_ev_sessions.csv
│           └── simulation_hourly.csv
│
├── documentation/
│   └── implementation_documentation/    # Technical Markdown specifications for every core module
│       ├── chromosome.md
│       ├── config.md
│       ├── control_directory.md
│       ├── energy_simulator.md
│       ├── fitness.md
│       ├── forecasting.md
│       ├── forecasting_utils.md
│       ├── ga_tunning.md
│       ├── generate_dataset.md
│       ├── generate_stress_dataset.md
│       ├── main.md
│       ├── operators.md
│       ├── optimizer.md
│       └── stress_test_optimizer.md     # Note: currently saved without .md extension as stress_test_optimizer
│
├── ga/
│   ├── charger_usage_monitor.py         # Tracks bay-level EV charger utilization and availability bottlenecks
│   ├── chromosome.py                    # 6-gene/hour chromosome encoding, deterministic constraint repair & 40/60 hybrid seeding
│   ├── fitness.py                       # 5-scenario stochastic forecast generator & weighted fitness/penalty evaluator
│   ├── generate_stress_dataset.py       # Generates the 14-day synthetic compound-crisis dataset in data/datasets/stress_test/
│   ├── operators.py                     # Tournament selection, hour-aligned crossover, range-scaled mutation & elitism
│   ├── optimizer.py                     # Single-horizon GA loop (GAConfig) & receding-horizon multi-day controller
│   ├── stress_test_optimizer.py         # Parallelized 24-hour crisis-window stress-test benchmark harness
│   ├── tune_optimizer.py                # Hyperparameter grid/random tuning script for GA population, mutation & crossover rates
│   ├── test_emergency_optimizer.py      # Unit/integration tests for emergency islanded dispatch behavior
│   ├── test_fitness.py                  # Unit tests for multi-scenario fitness calculations and penalty terms
│   ├── test_operators.py                # Unit tests for selection, crossover, mutation, and repair operators
│   └── test_prolonged_outage.py         # Verification tests for multi-hour blackout survival and pre-charging
│
├── ml/
│   ├── forecasting.ipynb                # Exploratory model training, TimeSeriesSplit tuning & feature selection notebook
│   ├── forecasting_utils.py             # Leak-free lag/rolling feature engineering & recursive 24-hour forecasting engine
│   └── models/
│       ├── ev_demand_forecasting_model.joblib
│       ├── ev_model.joblib              # Production Random Forest regressor for hourly EV charging demand
│       ├── forecast_features.json       # Feature column manifest (solar_features & ev_features)
│       ├── solar_forecasting_model.joblib
│       └── solar_model.joblib           # Production Random Forest regressor for hourly solar PV generation
│
├── results/                             # Structured experiment outputs (curated benchmark subdirectories)
│   ├── ga_tuning/                       # Hyperparameter tuning logs, best configuration JSON & summary reports
│   │   ├── best_configuration.json
│   │   ├── tuning_report.txt
│   │   ├── tuning_results.csv
│   │   ├── tuning_summary.csv
│   │   ├── tuning_summary.txt
│   │   └── tuning_window_summary.csv
│   ├── main_results/                    # Closed-loop 7-day (168 h) multi-seed simulation outputs from main.py
│   │   ├── 42/                          # Seed 42 telemetry (dispatch, simulation, forecasts, control events, convergence, JSON KPIs)
│   │   ├── 43/                          # Seed 43 telemetry (identical 8-file schema)
│   │   └── 100/                         # Seed 100 telemetry (identical 8-file schema)
│   ├── monthly_optimizer_tests/         # Extended monthly rolling-horizon optimizer benchmark artifacts
│   │   ├── monthly_charger_availability.csv
│   │   ├── monthly_convergence_history.csv
│   │   ├── monthly_optimisation_results.csv
│   │   ├── monthly_scenario_summary.csv
│   │   └── monthly_test_report.json
│   ├── optimizer_stress_tests/          # Earlier stress-test benchmark artifacts
│   │   ├── charger_availability.csv
│   │   ├── convergence_history.csv
│   │   ├── monthly_scenario_summary.csv
│   │   ├── monthly_test_report.json
│   │   └── optimisation_results.csv
│   └── optimizer_stress_tests_24h/      # Primary 17-window (408 h) 24h crisis stress-test artifacts evaluated in EMS_Evaluation.ipynb
│       ├── charger_availability.csv
│       ├── convergence_history.csv
│       ├── monthly_scenario_summary.csv
│       ├── monthly_test_report.json
│       └── optimisation_results.csv
│
└── simulation/
    └── energy_simulator.py              # Discrete-time physical digital twin (SoC dynamics, fuel curves, ToU costs & violation checks)
```

---

## 2. Subsystem Responsibilities & Data Flow

| Layer / Directory | Core Responsibility | Key Inputs | Primary Outputs |
|---|---|---|---|
| `config/` | Defines hardware ratings (`60.5 kWp` PV, `200 kWh` BESS, `120 kW` diesel, `85 kW` grid, `164 kW` EV bays), PUCSL tariffs (`15/70 LKR/kWh`), and GA hyperparameters (`30` pop, `40` gen). | Static system specifications | `cfg` constants imported across all modules |
| `data/` | Generates synthetic weather, PV generation, Poisson EV arrivals, and scheduled/unscheduled fault datasets. | `config/system_config.py` | CSV time series and event logs in `data/datasets/` |
| `ml/` | Engineers cyclical/lagged features and produces recursive 24-hour solar and EV demand forecasts. | Historical and rolling realized CSV observations | `solar_model.joblib`, `ev_model.joblib`, 24h forecast DataFrames |
| `control/` | Monitors asset health, filters transient faults (`2 h` confirmation), and switches between `normal` and `failure_aware` modes. | Real-time asset states and `simulation_announcements.csv` | `operating_mode`, active fault masks and re-optimization triggers |
| `ga/` | Expands forecasts into 5 weighted scenarios and evolves feasible 24-hour dispatch schedules via repair-backed GA search. | 24h ML forecast, asset availability and initial battery SoC | Optimal 24h dispatch schedule (`144` genes) and convergence logs |
| `simulation/` | Enforces physical power balance, SoC limits, diesel minimum loading, fuel burn curves, and ToU tariff cash flows. | Candidate or executed dispatch schedule and actual conditions | Realized energy flows, battery SoC trajectory, violation counts and KPIs |
| `main.py` & `EMS_Evaluation.ipynb` | Runs the closed-loop hourly rolling-horizon pipeline and evaluates multi-seed continuous and 24h crisis benchmarks. | All modules, models and datasets above | Seeded runs in `results/main_results/` and evaluation figures/tables |

---

## 3. Quick Note on File Naming

The documentation directory contains a file-naming inconsistency:

- The stress-test optimizer documentation is listed as `stress_test_optimizer.md` in the directory tree.
- The accompanying note states that the file is currently saved without the `.md` extension as `stress_test_optimizer`.

The intended Markdown filename is therefore `stress_test_optimizer.md`.

