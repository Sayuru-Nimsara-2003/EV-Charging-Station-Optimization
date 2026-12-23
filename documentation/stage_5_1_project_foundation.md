# Stage 5.1 – Project Foundation and Configuration

## 1. Objective

The purpose of this stage was to establish the software foundation for the Hybrid ML-GA Energy Management System. This included creating the project structure, preparing the Python environment, installing the required dependencies and centralising the system configuration.

The objective was to ensure that subsequent implementation stages could be developed in a structured and reproducible manner.

## 2. Development Environment

| Component | Configuration |
|---|---|
| Programming language | Python |
| Python version | 3.11 |
| Development environment | Virtual environment (`.venv`) |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib |
| Model persistence | Joblib |
| Testing | Pytest |

Dependencies are maintained in `requirements.txt` to simplify environment setup and reproducibility.

## 3. Project Structure

The following modular project structure was established:

```text
ev_energy_management/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── config/
│   ├── __init__.py
│   └── system_config.py
├── data/
│   └── __init__.py
├── ml/
│   └── __init__.py
├── ga/
│   └── __init__.py
├── simulation/
│   └── __init__.py
├── evaluation/
│   └── __init__.py
├── results/
└── documentation/
```

### Module responsibilities

- `config/`: Centralised system parameters and configuration validation.
- `data/`: Synthetic dataset generation and data preparation.
- `ml/`: Machine learning models and forecasting functionality.
- `ga/`: Genetic Algorithm implementation and optimisation.
- `simulation/`: Physical energy system simulation.
- `evaluation/`: Performance evaluation and comparison.
- `results/`: Generated results, metrics and visualisations.
- `documentation/`: Implementation records and technical documentation.
- `main.py`: Main application entry point.

This modular structure separates the main system components and allows each component to be developed and tested independently.

## 4. Centralised System Configuration

The `config/system_config.py` module stores the parameters shared across the implementation.

### 4.1 Simulation configuration

| Parameter | Value |
|---|---:|
| Simulation duration | 7 days |
| Intervals per day | 24 |
| Total simulation intervals | 168 |
| Time step | 1 hour |
| Forecast horizon | 24 hours |

### 4.2 Historical dataset configuration

| Parameter | Value |
|---|---:|
| Historical period | 90 days |
| Training period | 60 days |
| Validation period | 15 days |
| Testing period | 15 days |
| Total historical observations | 2,160 |

The chronological split is intended to preserve temporal ordering and avoid random mixing of past and future observations.

### 4.3 Energy system configuration

| Component | Parameter | Value |
|---|---|---:|
| Solar PV | Installed capacity | 60.5 kWp |
| Solar PV | Inverter capacity | 60 kW |
| Solar PV | System efficiency assumption | 95% |
| Battery | Nominal capacity | 200 kWh |
| Battery | Minimum stored energy | 40 kWh |
| Battery | Maximum stored energy | 200 kWh |
| Battery | Initial stored energy | 120 kWh |
| Battery | Maximum charge power | 100 kW |
| Battery | Maximum discharge power | 100 kW |
| Battery | Charge efficiency | 95% |
| Battery | Discharge efficiency | 95% |
| Grid | Transformer capacity | 100 kVA |
| Grid | Power factor assumption | 0.85 |
| Grid | Maximum import power | 85 kW |
| Generator | Standby capacity | 150 kVA |
| Generator | Power factor assumption | 0.80 |
| Generator | Provisional prime output | 120 kW |
| Generator | Minimum output assumption | 24 kW |
| DC charger | Connector count | 1 |
| DC charger | Maximum output power | 120 kW |
| AC charger | Connector count | 4 |
| AC charger | Maximum output power per connector | 11 kW |

The generator's prime output and minimum stable output are provisional modelling assumptions, not verified manufacturer specifications.

### 4.4 Genetic Algorithm configuration

| Parameter | Value |
|---|---:|
| Population size | 100 |
| Maximum generations | 200 |
| Tournament selection size | 3 |
| Crossover probability | 0.8 |
| Mutation probability | 0.1 |
| Elitism count | 2 |
| Stagnation limit | 30 generations |
| Optimisation horizon | 24 hours |
| Genes per hour | 6 |
| Chromosome length | 144 |

The chromosome length is calculated as:

\[
L = 24 \times 6 = 144
\]

### 4.5 Scenario configuration

The initial configuration defines five operating scenarios with equal probability weights:

\[
w_s = 0.2
\]

The scenarios will be used in the later scenario-based optimisation implementation.

### 4.6 Cost and penalty configuration

The configuration includes parameters for:

- Battery degradation cost.
- Diesel generator fuel price.
- Diesel generator fuel consumption.
- Unserved EV energy penalty.
- Constraint violation penalty.
- Grid electricity tariff periods.

Grid tariff values are currently placeholders and must be replaced before final cost experiments. Fuel and degradation values should also be treated as modelling assumptions until supported by appropriate sources.

## 5. Configuration Validation

A `validate_configuration()` function was implemented to check important system settings before execution.

The validation checks include:

- Correct number of simulation intervals.
- Correct historical dataset size.
- Initial battery energy within the permitted range.
- Battery maximum energy matching nominal capacity.
- Grid import limit not exceeding the configured transformer active-power limit.
- Correct number and total probability of scenarios.
- Valid GA population and elitism configuration.
- Correct chromosome length.

This helps identify configuration errors before the simulation and optimisation components are executed.

## 6. Application Entry Point

The `main.py` file acts as the initial application entry point.

At this stage, it imports and executes the configuration validation function and displays the main system configuration summary.

The entry point is intentionally minimal. Subsequent implementation stages will extend it to execute the data generation, ML forecasting, GA optimisation, simulation and evaluation workflows.

## 7. Verification and Results

The application was executed successfully using:

```powershell
python main.py
```

The following output was obtained:

```text
============================================================
EV CHARGING STATION ENERGY MANAGEMENT SYSTEM
============================================================
Configuration validation: PASSED
Simulation duration: 7 days
Simulation intervals: 168
Historical dataset size: 2160
Forecast horizon: 24 hours
GA chromosome length: 144
============================================================
Project initialisation completed.
============================================================
```

The output confirms that the project structure and central configuration were successfully initialised and that the configuration validation checks passed.

## 8. Stage Completion

**Status: Completed and verified.**

The project foundation, dependency configuration, modular directory structure, centralised system parameters and application entry point have been established.

The resulting foundation provides the structure required for the subsequent data generation, physical simulation, machine learning and Genetic Algorithm implementation stages.