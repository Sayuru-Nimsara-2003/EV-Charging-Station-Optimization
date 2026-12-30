# Hybrid Machine Learning & Genetic Algorithm Energy Management System (EMS)

## Commercial EV Charging Microgrid Optimization

A closed-loop **Model Predictive Control (MPC)** platform that optimizes power dispatch for a commercial Electric Vehicle (EV) charging microgrid under Sri Lankan PUCSL EVC-2 Time-of-Use (ToU) tariffs, fluctuating solar irradiance, stochastic vehicle arrivals, and unexpected hardware outages.

The system integrates Machine Learning (ML), Genetic Algorithm (GA)-based stochastic optimization, supervisory fault monitoring, and physical energy simulation to achieve economically efficient, reliable, and fault-tolerant microgrid operation.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Microgrid Specifications](#microgrid-specifications)
3. [Repository Structure](#repository-structure)
4. [Step-by-Step Execution Guide](#step-by-step-execution-guide)
   - [Step 1: Environment Setup and Virtual Environment](#step-1-environment-setup-and-virtual-environment)
   - [Step 2: Exploring Module Documentation](#step-2-exploring-module-documentation)
   - [Step 3: Configuring Global System Parameters](#step-3-configuring-global-system-parameters)
   - [Step 4: Synthetic Dataset and Outage Generation](#step-4-synthetic-dataset-and-outage-generation)
   - [Step 5: Training ML Forecasting Models](#step-5-training-ml-forecasting-models)
   - [Step 6: Running Normal-Operating Closed-Loop Simulation](#step-6-running-normal-operating-closed-loop-simulation)
   - [Step 7: Running Crisis-Window Stress Tests](#step-7-running-crisis-window-stress-tests)
   - [Step 8: System Evaluation and Benchmark Results](#step-8-system-evaluation-and-benchmark-results)
5. [Quick Summary of Workflow Commands](#quick-summary-of-workflow-commands)

---

## Project Overview

Commercial EV charging stations face several operational challenges, including peak electricity tariffs, uncertain customer arrival patterns, intermittent solar PV generation, and unexpected grid or equipment failures.

This repository implements a fault-tolerant **Hybrid Machine Learning and Genetic Algorithm Energy Management System (ML-GA EMS)** that integrates the following computational components:

- **Recursive Random Forest Machine Learning:** Generates 24-hour-ahead forecasts of solar PV generation and aggregate EV charging demand using cyclical temporal encodings, historical lag features, and multi-scale rolling statistics.

- **Stochastic Genetic Algorithm (GA) Optimizer:** Optimizes a 144-gene operational decision vector representing 24 hourly intervals and six control variables. Candidate solutions are evaluated across five probability-weighted forecast scenarios, incorporating deterministic physical feasibility repair and hybrid population seeding.

- **Supervisory Fault Monitor and Adaptive Controller:** Maintains operational awareness across nine system components. A two-hour recovery-debouncing mechanism filters transient availability changes and supports transitions between normal and `failure_aware` operating modes.

- **Physical Energy Simulator (Digital Twin):** Models the physical and operational behavior of the microgrid, enforcing battery State of Charge (SoC) dynamics, diesel generator operating constraints, grid import limits, and PUCSL EVC-2 tariff-based financial calculations.

### Core Operational Architecture

The system follows a closed-loop MPC architecture:

1. **Forecasting:** Random Forest models generate 24-hour-ahead predictions of solar generation and EV charging demand.
2. **Scenario Generation:** Forecast uncertainty and potential operational disruptions are represented through five probability-weighted scenarios.
3. **Optimization:** The GA searches for an economically efficient and physically feasible 24-hour energy dispatch schedule.
4. **Supervisory Control:** The adaptive controller monitors component availability and selects the appropriate operating mode.
5. **Execution:** The physical energy simulator applies the immediate dispatch decision and updates the microgrid operating state.
6. **Re-optimization:** The MPC controller advances the planning horizon and repeats the optimization process using updated operational information.

This architecture enables the EMS to respond dynamically to changing operating conditions rather than relying on a fixed energy dispatch schedule.

## Microgrid Specifications

The simulated commercial EV charging microgrid consists of solar PV generation, battery energy storage, a utility grid connection, a backup diesel generator, and six EV charging bays.

### Hardware and Operational Specifications

| Asset / Parameter | System Rating and Operating Specification |
|---|---|
| **Solar PV Array** | 60.5 kWp DC nameplate capacity; 60.0 kW AC inverter clipping limit; 18.5% panel efficiency; 95.0% inverter efficiency. |
| **Battery Energy Storage System (BESS)** | 200.0 kWh Lithium Iron Phosphate (LFP) capacity; 100.0 kW bidirectional inverter; 20%–100% operating SoC range (40–200 kWh); battery degradation cost of 15.0 LKR/kWh. |
| **Utility Grid Connection** | 85.0 kW active power import limit; 100.0 kVA transformer capacity at 0.85 power factor; zero-export operating policy. |
| **Backup Diesel Generator** | 120.0 kW active power rating; 150.0 kVA standby rating; 24.0 kW minimum stable operating load (20%); fuel consumption of approximately 0.30 L/kWh, equivalent to approximately 105.0 LKR/kWh. |
| **EV Charging Bays** | Six charging bays with 164.0 kW aggregate rated capacity: one dual-port 120 kW DC fast charger serving two bays and four 11 kW AC Level-2 chargers. |
| **PUCSL EVC-2 Tariffs** | Evening Peak (18:00–22:00): 70.0 LKR/kWh; Day (06:00–18:00): 15.0 LKR/kWh; Off-Peak (22:00–06:00): 15.0 LKR/kWh. |

### Charging Infrastructure Breakdown

| Charger Type | Quantity | Rated Capacity | Aggregate Capacity |
|---|---:|---:|---:|
| Dual-port DC Fast Charger | 1 unit (2 bays) | 120 kW total | 120 kW |
| AC Level-2 Charger | 4 units (4 bays) | 11 kW each | 44 kW |
| **Total** | **6 bays** | | **164 kW** |

### Electricity Tariff Schedule

| Tariff Period | Operating Hours | Import Tariff |
|---|---|---:|
| Evening Peak | 18:00–22:00 | 70.0 LKR/kWh |
| Day | 06:00–18:00 | 15.0 LKR/kWh |
| Off-Peak | 22:00–06:00 | 15.0 LKR/kWh |

**Grid Export Policy:** Zero-export operation. Surplus generation must be managed through available battery charging and other feasible internal energy-management decisions.

---

## Repository Structure

The repository follows a modular architecture that separates configuration, control logic, data generation, genetic optimization, machine learning, simulation, and evaluation.

```text
EV-Charging-Station-Optimization/
│
├── .gitignore
├── EMS_Evaluation.ipynb
├── main.py
├── README.md
├── requirements.txt
│
├── config/
│   └── system_config.py
│
├── control/
│   ├── __init__.py
│   ├── adaptive_controller.py
│   ├── event_manager.py
│   └── failure_monitor.py
│
├── data/
│   ├── generate_dataset.py
│   └── datasets/
│       └── stress_test/
│
├── documentation/
│   └── implementation_documentation/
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
│       └── stress_test_optimizer.md
│
├── ga/
│   ├── charger_usage_monitor.py
│   ├── chromosome.py
│   ├── fitness.py
│   ├── generate_stress_dataset.py
│   ├── operators.py
│   ├── optimizer.py
│   ├── stress_test_optimizer.py
│   ├── tune_optimizer.py
│   ├── test_emergency_optimizer.py
│   ├── test_fitness.py
│   ├── test_operators.py
│   └── test_prolonged_outage.py
│
├── ml/
│   ├── forecasting.ipynb
│   ├── forecasting_utils.py
│   └── models/
│       ├── ev_demand_forecasting_model.joblib
│       ├── ev_model.joblib
│       ├── forecast_features.json
│       ├── solar_forecasting_model.joblib
│       └── solar_model.joblib
│
├── results/
│   ├── ...
│   └── ...
│
└── simulation/
    └── energy_simulator.py
```

### Key Module Descriptions

| Directory / File | Responsibility |
|---|---|
| `config/` | Centralized hardware specifications, tariff configurations, operating constraints, and optimization parameters. |
| `control/` | Supervisory monitoring, outage-event management, and adaptive operating-mode control. |
| `data/` | Synthetic historical dataset generation and storage of simulation datasets. |
| `documentation/` | Detailed technical documentation covering mathematical formulations, module behavior, and implementation specifications. |
| `ga/` | Genetic algorithm implementation, chromosome encoding, fitness evaluation, evolutionary operators, optimization, and stress testing. |
| `ml/` | Random Forest forecasting, recursive feature engineering, model training, and serialized model storage. |
| `simulation/` | Physical microgrid simulation and energy dispatch execution. |
| `results/` | Generated optimization logs, simulation outputs, convergence diagnostics, and evaluation results. |
| `main.py` | Primary entry point for the closed-loop rolling-horizon MPC simulation. |
| `EMS_Evaluation.ipynb` | Main evaluation notebook for analyzing operational performance and benchmark results. |

---

## Step-by-Step Execution Guide

Follow the steps below in order to configure the environment, generate datasets, train the forecasting models, execute the optimization framework, and evaluate the system.

### Step 1: Environment Setup and Virtual Environment

Ensure that Python 3.10 or later is installed. Create an isolated virtual environment to manage project dependencies.

Create the virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Step 2: Exploring Module Documentation

Detailed mathematical formulations, state-machine logic, optimization procedures, and implementation specifications are available under:

```text
documentation/implementation_documentation/
```

The following documents are particularly useful for understanding the core optimization architecture:

| Documentation File | Description |
|---|---|
| `config.md` | Global system configuration, hardware constraints, tariffs, and optimization parameters. |
| `chromosome.md` | Decision-variable encoding, feasibility repair, and chromosome initialization. |
| `fitness.md` | Scenario generation, objective-function evaluation, and operational cost calculations. |
| `operators.md` | Genetic algorithm selection, crossover, mutation, and elitism mechanisms. |
| `optimizer.md` | Evolutionary optimization loop and rolling-horizon optimization logic. |
| `forecasting.md` | Machine learning forecasting architecture and model implementation. |
| `forecasting_utils.md` | Feature engineering and recursive forecasting utilities. |
| `control_directory.md` | Supervisory monitoring and adaptive control architecture. |
| `energy_simulator.md` | Physical energy simulation and microgrid operating constraints. |
| `generate_dataset.md` | Historical and simulation dataset generation procedures. |
| `generate_stress_dataset.md` | Contingency dataset generation and outage-event configuration. |
| `stress_test_optimizer.md` | Parallelized crisis-window optimization and evaluation. |
| `main.md` | Primary simulation orchestration and execution workflow. |

Reviewing these documents before running the system provides a better understanding of the interactions between the forecasting, optimization, control, and simulation modules.

### Step 3: Configuring Global System Parameters

All major hardware ratings, operating constraints, PUCSL EVC-2 tariffs, penalty weights, and GA hyperparameters are centralized in:

```text
config/system_config.py
```

The default GA configuration is:

```python
GA_POPULATION_SIZE = 30
GA_MAX_GENERATIONS = 40
GA_STAGNATION_LIMIT = 12
GA_TOURNAMENT_SIZE = 3
GA_CROSSOVER_PROBABILITY = 0.8
GA_MUTATION_PROBABILITY = 0.08
GA_ELITISM_COUNT = 2
GA_CHROMOSOME_HOURS = 24
GA_GENES_PER_HOUR = 6
```

These parameters define the evolutionary search configuration and the dimensionality of the optimization problem.

The chromosome represents 24 hourly intervals, with six decision variables allocated to each interval:

\[
N_{\text{genes}}=24\times6=144
\]

**Note:** Modify the global configuration only when intentionally investigating alternative hardware configurations, operating conditions, or optimization settings. Ensure that all dependent modules remain consistent with the updated parameters.

### Step 4: Synthetic Dataset and Outage Generation

Generate the synthetic historical and evaluation datasets, together with the contingency event records required for normal-operation and stress-test simulations.

**Generate the primary station dataset:**

```bash
python data/generate_dataset.py
```

**Generate the stress-test contingency dataset:**

```bash
python ga/generate_stress_dataset.py
```

The generated datasets support:

- Historical solar PV generation and environmental data.
- Synthetic EV arrival patterns and charging demand.
- Simulation input time series.
- Grid outage and component failure events.
- Extreme contingency windows for resilience evaluation.

Generated CSV datasets and event logs are stored under:

```text
data/datasets/
```

The stress-test datasets are organized within the corresponding stress-test output directory.

### Step 5: Training ML Forecasting Models

The EMS uses two Random Forest regression models to forecast solar PV generation and aggregate EV charging demand.

Open the forecasting notebook:

```bash
jupyter notebook ml/forecasting.ipynb
```

Execute all notebook cells to perform the following operations:

1. Load and preprocess the generated historical dataset.
2. Engineer cyclical temporal features.
3. Generate historical lag features and rolling statistical features.
4. Train the solar PV generation forecasting model.
5. Train the EV charging demand forecasting model.
6. Evaluate forecasting performance.
7. Export the trained models and forecasting feature configuration.

The resulting model artifacts are stored under:

```text
ml/models/
```

Key model artifacts include:

```text
ml/models/
├── ev_demand_forecasting_model.joblib
├── ev_model.joblib
├── forecast_features.json
├── solar_forecasting_model.joblib
└── solar_model.joblib
```

The forecasting utilities are implemented in:

```text
ml/forecasting_utils.py
```

This module handles feature preparation and recursive multi-step forecasting for the 24-hour prediction horizon.

### Step 6: Running Normal-Operating Closed-Loop Simulation

Execute the primary MPC simulation through the repository's main entry point:

```bash
python main.py
```

The simulation evaluates normal microgrid operation over a seven-day (168-hour) period using the evaluation random seeds:

```text
42, 43, 100
```

At each hourly iteration, the system:

1. Generates updated 24-hour solar and EV demand forecasts.
2. Evaluates candidate dispatch schedules across the stochastic operating scenarios.
3. Runs the GA optimization process.
4. Executes the immediate dispatch decision.
5. Updates battery SoC and other physical system states.
6. Monitors operational conditions and component availability.
7. Advances the MPC horizon and repeats the optimization process.

The simulation produces operational telemetry and economic performance records, including:

- Hourly energy dispatch schedules.
- Battery SoC trajectories.
- Grid import and export records.
- Solar PV generation and utilization.
- Diesel generator operating records.
- EV charging demand and energy delivery.
- Optimization convergence and runtime information.
- Operational cost and financial performance summaries.

Generated outputs are stored under:

```text
results/
```

### Step 7: Running Crisis-Window Stress Tests

Evaluate the resilience of the EMS under extreme operating conditions using the parallelized 24-hour crisis-window optimization framework.

Execute:

```bash
python ga/stress_test_optimizer.py
```

The stress-test framework evaluates 17 historical crisis windows covering severe operational disturbances, including:

- Planned and unplanned utility grid outages.
- Sudden reductions in solar PV generation caused by adverse weather conditions.
- Unexpected EV arrival surges and increased charging demand.
- Combined generation and grid-availability disturbances.

Each crisis window is evaluated over a 24-hour optimization horizon to investigate the system's ability to maintain feasible energy dispatch under abnormal operating conditions.

The stress-test optimizer uses the generated contingency datasets and evaluates the system's response under the specified crisis conditions.

Results are saved under the project results directory for subsequent analysis.

### Step 8: System Evaluation and Benchmark Results

The main evaluation procedures are implemented in:

```text
EMS_Evaluation.ipynb
```

Launch the notebook:

```bash
jupyter notebook EMS_Evaluation.ipynb
```

Execute the notebook cells to generate and inspect:

- Multi-seed operational and financial performance tables.
- Battery State of Charge (SoC) trajectories.
- Solar PV generation and utilization analysis.
- Grid import and energy dispatch profiles.
- Diesel generator operating and fuel-consumption records.
- EV charging demand satisfaction metrics.
- Forecasting accuracy and prediction error analysis.
- GA optimization performance and convergence diagnostics.
- Crisis-window stress-test summaries.
- Comparative system resilience and operational performance.

The evaluation notebook consolidates the normal-operation and contingency-test results into a unified assessment of the EMS.

---

## Quick Summary of Workflow Commands

The following commands provide a concise execution sequence for reproducing the main project workflow.

### 1. Environment Setup and Installation

```bash
python -m venv venv
```

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Generate Normal and Stress-Test Datasets

```bash
python data/generate_dataset.py
python ga/generate_stress_dataset.py
```

### 3. Train ML Forecasting Models

```bash
jupyter notebook ml/forecasting.ipynb
```

Execute all notebook cells to train and export the forecasting models.

### 4. Run Closed-Loop MPC Simulation

```bash
python main.py
```

### 5. Run 24-Hour Crisis-Window Stress Tests

```bash
python ga/stress_test_optimizer.py
```

### 6. Inspect Evaluation Results and Plots

```bash
jupyter notebook EMS_Evaluation.ipynb
```

---

## Project Summary

The Hybrid Machine Learning and Genetic Algorithm Energy Management System demonstrates an integrated approach to intelligent energy dispatch for a commercial EV charging microgrid.

By combining recursive Random Forest forecasting, stochastic evolutionary optimization, rolling-horizon MPC, supervisory fault monitoring, and physical energy simulation, the platform investigates how predictive and adaptive control strategies can improve the economic and operational performance of EV charging infrastructure under uncertain environmental, demand, and grid conditions.

The modular architecture also provides a foundation for further experimentation with forecasting accuracy, optimization strategies, fault-tolerant control, and microgrid resilience.