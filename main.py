
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from config import system_config as cfg
from ml.forecasting_utils import forecast_next_24_hours
from ga.fitness import create_forecast_scenarios
from ga.optimizer import optimize_dispatch
from simulation.energy_simulator import (
    simulate_schedule,
    calculate_simulation_metrics
)


# ============================================================
# Configuration
# ============================================================

FORECAST_HORIZON = 24

# Keep small for the first integration test.
TEST_POPULATION_SIZE = 10
TEST_GENERATIONS = 3

# Set to True after the integration test passes.
USE_FULL_GA_CONFIGURATION = False

MODEL_DIR = cfg.MODEL_DIR
DATA_DIR = cfg.DATA_DIR
RESULTS_DIR = cfg.RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HISTORICAL_FILE = DATA_DIR / "historical_hourly.csv"
SIMULATION_FILE = DATA_DIR / "simulation_hourly.csv"

SOLAR_MODEL_FILE = MODEL_DIR / "solar_model.joblib"
EV_MODEL_FILE = MODEL_DIR / "ev_model.joblib"
FEATURE_FILE = MODEL_DIR / "forecast_features.json"


# ============================================================
# Data loading and validation
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    if "timestamp" not in data.columns:
        raise ValueError(f"'timestamp' column missing from {path.name}")

    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").reset_index(drop=True)

    # Standardise the irradiance column name used by the ML pipeline.
    if (
        "irradiance_w_m2" not in data.columns
        and "solar_irradiance_wm2" in data.columns
    ):
        data = data.rename(
            columns={"solar_irradiance_wm2": "irradiance_w_m2"}
        )

    return data


def validate_columns(data, required_columns, dataset_name):
    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


# ============================================================
# Load trained models and feature definitions
# ============================================================

def load_forecasting_artifacts():
    required_files = [
        SOLAR_MODEL_FILE,
        EV_MODEL_FILE,
        FEATURE_FILE
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required forecasting artifact not found: {path}\n"
                "Run the artifact-saving cell at the end of "
                "forecasting.ipynb first."
            )

    solar_model = joblib.load(SOLAR_MODEL_FILE)
    ev_model = joblib.load(EV_MODEL_FILE)

    with open(FEATURE_FILE, "r", encoding="utf-8") as file:
        features = json.load(file)

    solar_features = features["solar_features"]
    ev_features = features["ev_features"]

    print("\nForecasting models loaded.")
    print("Solar features:", len(solar_features))
    print("EV features:", len(ev_features))

    return (
        solar_model,
        ev_model,
        solar_features,
        ev_features
    )


# ============================================================
# Generate 24-hour ML forecast
# ============================================================

def generate_forecast(
    historical_data,
    simulation_data,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    future_data = simulation_data.iloc[:FORECAST_HORIZON].copy()

    if len(future_data) != FORECAST_HORIZON:
        raise ValueError(
            f"Simulation dataset must contain at least "
            f"{FORECAST_HORIZON} rows."
        )

    future_timestamps = future_data["timestamp"].tolist()

    last_historical_timestamp = historical_data["timestamp"].max()

    if future_timestamps[0] <= last_historical_timestamp:
        raise ValueError(
            "The simulation timestamps do not occur after the historical "
            "dataset. The forecasting history and evaluation period must "
            "be chronologically separated."
        )

    forecast = forecast_next_24_hours(
        solar_model=solar_model,
        ev_model=ev_model,
        history=historical_data,
        future_timestamps=future_timestamps,
        solar_features=solar_features,
        ev_features=ev_features
    )

    print("\n24-hour ML forecast generated.")
    print(forecast.head())

    forecast.to_csv(
        RESULTS_DIR / "ml_forecast_24h.csv",
        index=False
    )

    return forecast, future_data


# ============================================================
# Generate forecast scenarios
# ============================================================

def generate_scenarios(forecast, future_data):
    tariff_periods = future_data["tariff_period"].tolist()

    # The day-ahead plan assumes the grid is available.
    # Unexpected outages are handled separately through re-optimisation.
    grid_availability = np.ones(FORECAST_HORIZON, dtype=bool)

    scenarios = create_forecast_scenarios(
        forecast=forecast,
        tariff_periods=tariff_periods,
        grid_availability=grid_availability
    )

    print("\nForecast scenarios generated.")
    print("Number of scenarios:", len(scenarios))

    return scenarios


# ============================================================
# Run genetic algorithm
# ============================================================

def run_optimisation(scenarios):
    if USE_FULL_GA_CONFIGURATION:
        population_size = cfg.GA_POPULATION_SIZE
        max_generations = cfg.GA_MAX_GENERATIONS
    else:
        population_size = TEST_POPULATION_SIZE
        max_generations = TEST_GENERATIONS

    print("\nStarting GA optimisation.")
    print("Population size:", population_size)
    print("Maximum generations:", max_generations)

    start_time = time.perf_counter()

    optimisation = optimize_dispatch(
        scenarios=scenarios,
        population_size=population_size,
        max_generations=max_generations,
        initial_battery_energy=cfg.BATTERY_INITIAL_ENERGY_KWH,
        random_seed=cfg.RANDOM_SEED,
        verbose=True
    )

    execution_time = time.perf_counter() - start_time

    print("\nGA optimisation completed.")
    print(f"Execution time: {execution_time:.2f} seconds")
    print(f"Best fitness: {optimisation['best_fitness']:,.2f}")
    print(
        "Generations completed:",
        optimisation["generations_completed"]
    )

    return optimisation, execution_time


# ============================================================
# Evaluate optimised dispatch against actual simulation data
# ============================================================

def evaluate_dispatch(optimisation, actual_data):
    best_dispatch = optimisation["best_dispatch"].copy()

    if len(best_dispatch) != len(actual_data):
        raise ValueError(
            "Optimised dispatch length does not match actual data length."
        )

    initial_battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    simulation_results = simulate_schedule(
        actual_data=actual_data,
        dispatch_schedule=best_dispatch,
        initial_battery_energy=initial_battery_energy
    )

    metrics = calculate_simulation_metrics(simulation_results)

    print("\nActual-data simulation metrics:")
    print(json.dumps(metrics, indent=4, default=float))

    return best_dispatch, simulation_results, metrics


# ============================================================
# Save results
# ============================================================

def save_results(
    forecast,
    best_dispatch,
    actual_data,
    simulation_results,
    metrics,
    optimisation,
    execution_time
):
    dispatch_output = best_dispatch.copy()
    dispatch_output.insert(
        0,
        "timestamp",
        actual_data["timestamp"].to_numpy()
    )

    dispatch_output.to_csv(
        RESULTS_DIR / "ga_optimised_dispatch.csv",
        index=False
    )

    simulation_results.to_csv(
        RESULTS_DIR / "ga_simulation_results.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "ga_simulation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4, default=float)

    history = optimisation["history"]

    if isinstance(history, pd.DataFrame):
        history.to_csv(
            RESULTS_DIR / "ga_convergence_history.csv",
            index=False
        )
    else:
        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "ga_convergence_history.csv",
            index=False
        )

    summary = {
        "best_fitness": float(optimisation["best_fitness"]),
        "generations_completed": int(
            optimisation["generations_completed"]
        ),
        "execution_time_seconds": float(execution_time),
        "population_size": (
            cfg.GA_POPULATION_SIZE
            if USE_FULL_GA_CONFIGURATION
            else TEST_POPULATION_SIZE
        ),
        "max_generations": (
            cfg.GA_MAX_GENERATIONS
            if USE_FULL_GA_CONFIGURATION
            else TEST_GENERATIONS
        )
    }

    with open(
        RESULTS_DIR / "ga_optimisation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nResults saved to:", RESULTS_DIR)


# ============================================================
# Main execution
# ============================================================

def main():
    print("=" * 65)
    print("ML-GA EV CHARGING STATION ENERGY MANAGEMENT")
    print("=" * 65)

    print("\nLoading datasets.")

    historical_data = load_dataset(HISTORICAL_FILE)
    simulation_data = load_dataset(SIMULATION_FILE)

    validate_columns(
        historical_data,
        [
            "timestamp",
            "solar_generation_kwh",
            "ev_demand_kwh",
            "irradiance_w_m2",
            "cloud_cover",
            "ambient_temperature_c"
        ],
        "Historical dataset"
    )

    validate_columns(
        simulation_data,
        [
            "timestamp",
            "solar_generation_kwh",
            "ev_demand_kwh",
            "grid_available",
            "tariff_period"
        ],
        "Simulation dataset"
    )

    print("Historical observations:", len(historical_data))
    print("Simulation observations:", len(simulation_data))

    print("\nLoading trained forecasting models.")

    (
        solar_model,
        ev_model,
        solar_features,
        ev_features
    ) = load_forecasting_artifacts()

    print("\nGenerating ML forecast.")

    forecast, future_data = generate_forecast(
        historical_data=historical_data,
        simulation_data=simulation_data,
        solar_model=solar_model,
        ev_model=ev_model,
        solar_features=solar_features,
        ev_features=ev_features
    )

    print("\nGenerating forecast scenarios.")

    scenarios = generate_scenarios(
        forecast=forecast,
        future_data=future_data
    )

    print("\nRunning GA optimisation.")

    optimisation, execution_time = run_optimisation(scenarios)

    print("\nEvaluating optimised dispatch against actual data.")

    actual_data = future_data[
        [
            "timestamp",
            "solar_generation_kwh",
            "ev_demand_kwh",
            "grid_available",
            "tariff_period"
        ]
    ].copy()

    best_dispatch, simulation_results, metrics = evaluate_dispatch(
        optimisation=optimisation,
        actual_data=actual_data
    )

    print("\nSaving experiment results.")

    save_results(
        forecast=forecast,
        best_dispatch=best_dispatch,
        actual_data=actual_data,
        simulation_results=simulation_results,
        metrics=metrics,
        optimisation=optimisation,
        execution_time=execution_time
    )

    print("\n" + "=" * 65)
    print("ML-GA INTEGRATION RUN COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
