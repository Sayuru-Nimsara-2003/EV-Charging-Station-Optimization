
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
    simulate_hour,
    calculate_simulation_metrics
)
from control.event_manager import EventManager
from control.failure_monitor import FailureMonitor
from control.adaptive_controller import AdaptiveController


# ============================================================
# Configuration
# ============================================================

FORECAST_HORIZON = 24

# Initial integration-test configuration.
TEST_POPULATION_SIZE = 10
TEST_GENERATIONS = 3

# Enable only after the complete rolling simulation has passed.
USE_FULL_GA_CONFIGURATION = False

RECOVERY_CONFIRMATION_HOURS = 2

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
# JSON serialization
# ============================================================

def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, (np.ndarray,)):
        return value.tolist()

    if pd.isna(value):
        return None

    return str(value)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=json_default
        )


# ============================================================
# Dataset loading and validation
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    data = pd.read_csv(path)

    if "timestamp" not in data.columns:
        raise ValueError(
            f"'timestamp' column missing from {path.name}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="raise"
    )

    data = (
        data.sort_values("timestamp")
        .reset_index(drop=True)
    )

    aliases = {
        "solar_irradiance_wm2": "irradiance_w_m2",
        "solar_irradiance_w_m2": "irradiance_w_m2"
    }

    for old_name, new_name in aliases.items():
        if (
            old_name in data.columns
            and new_name not in data.columns
        ):
            data = data.rename(
                columns={old_name: new_name}
            )

    if data["timestamp"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in {path.name}."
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


def validate_simulation_timeline(historical_data, simulation_data):
    expected_intervals = cfg.SIMULATION_INTERVALS

    if len(simulation_data) != expected_intervals:
        raise ValueError(
            f"Expected {expected_intervals} simulation observations, "
            f"but found {len(simulation_data)}."
        )

    if len(simulation_data) < FORECAST_HORIZON:
        raise ValueError(
            "Simulation dataset is shorter than the forecast horizon."
        )

    if (
        simulation_data["timestamp"].iloc[0]
        <= historical_data["timestamp"].max()
    ):
        raise ValueError(
            "Simulation timestamps must occur after historical data."
        )

    differences = (
        simulation_data["timestamp"]
        .diff()
        .dropna()
    )

    if not (
        differences == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Simulation timestamps must have consecutive hourly intervals."
        )

    if (
        historical_data["timestamp"].diff().dropna()
        != pd.Timedelta(hours=1)
    ).any():
        raise ValueError(
            "Historical observations must have consecutive hourly intervals."
        )


# ============================================================
# Forecasting artifact loading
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

    with open(
        FEATURE_FILE,
        "r",
        encoding="utf-8"
    ) as file:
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
# Tariff horizon generation
# ============================================================

def create_tariff_horizon(
    simulation_data,
    future_timestamps
):
    tariff_by_hour = {}

    for hour in range(24):
        matching = simulation_data.loc[
            simulation_data["timestamp"].dt.hour == hour,
            "tariff_period"
        ]

        if matching.empty:
            raise ValueError(
                f"No tariff information available for hour {hour}."
            )

        modes = matching.mode()

        if modes.empty:
            raise ValueError(
                f"Could not determine tariff period for hour {hour}."
            )

        tariff_by_hour[hour] = modes.iloc[0]

    return [
        tariff_by_hour[timestamp.hour]
        for timestamp in future_timestamps
    ]


# ============================================================
# Current and future component availability
# ============================================================

def create_component_availability(
    current_availability,
    active_failures,
    announcements,
    future_timestamps
):
    availability_rows = []

    # Keep a component unavailable until its recovery has
    # been confirmed by FailureMonitor.
    effective_current = dict(current_availability)

    for component in active_failures:
        effective_current[component] = 0

    for timestamp in future_timestamps:
        row = effective_current.copy()

        # Apply known announced disconnections.
        # No future recovery times are used.
        for _, announcement in announcements.iterrows():
            component = announcement["component"]

            disconnection_time = pd.Timestamp(
                announcement["disconnection_time"]
            )

            if timestamp >= disconnection_time:
                row[component] = 0

        availability_rows.append(row)

    availability = pd.DataFrame(availability_rows)

    if len(availability) != FORECAST_HORIZON:
        raise ValueError(
            "Component availability horizon has an incorrect length."
        )

    # Convert component names into the availability column
    # names expected by the fitness and simulation modules.
    availability = availability.rename(
        columns=EventManager.AVAILABILITY_COLUMNS
    )

    availability.insert(
        0,
        "timestamp",
        future_timestamps
    )

    return availability, effective_current


# ============================================================
# Generate rolling 24-hour forecast
# ============================================================

def generate_rolling_forecast(
    history,
    current_timestamp,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    future_timestamps = pd.date_range(
        start=current_timestamp,
        periods=FORECAST_HORIZON,
        freq="h"
    )

    forecast = forecast_next_24_hours(
        solar_model=solar_model,
        ev_model=ev_model,
        history=history,
        future_timestamps=future_timestamps,
        solar_features=solar_features,
        ev_features=ev_features
    )

    if len(forecast) != FORECAST_HORIZON:
        raise ValueError(
            "Forecast function returned an incorrect number of rows."
        )

    if forecast.isna().any().any():
        raise ValueError(
            "Forecast contains missing values."
        )

    return forecast, future_timestamps


# ============================================================
# Generate availability-aware forecast scenarios
# ============================================================

def generate_rolling_scenarios(
    forecast,
    simulation_data,
    future_timestamps,
    component_availability
):
    tariff_periods = create_tariff_horizon(
        simulation_data,
        future_timestamps
    )

    scenarios = create_forecast_scenarios(
        forecast=forecast,
        tariff_periods=tariff_periods,
        component_availability=component_availability
    )

    if len(scenarios) != cfg.SCENARIO_COUNT:
        raise ValueError(
            f"Expected {cfg.SCENARIO_COUNT} scenarios, "
            f"but generated {len(scenarios)}."
        )

    return scenarios


# ============================================================
# Run genetic algorithm
# ============================================================

def run_optimisation(
    scenarios,
    initial_battery_energy,
    random_seed
):
    if USE_FULL_GA_CONFIGURATION:
        population_size = cfg.GA_POPULATION_SIZE
        max_generations = cfg.GA_MAX_GENERATIONS
    else:
        population_size = TEST_POPULATION_SIZE
        max_generations = TEST_GENERATIONS

    start_time = time.perf_counter()

    optimisation = optimize_dispatch(
        scenarios=scenarios,
        population_size=population_size,
        max_generations=max_generations,
        initial_battery_energy=initial_battery_energy,
        random_seed=random_seed,
        verbose=False,
        horizon_hours=FORECAST_HORIZON
    )

    execution_time = time.perf_counter() - start_time

    return optimisation, execution_time


# ============================================================
# Prepare actual current-hour simulation input
# ============================================================

def prepare_actual_interval(
    simulation_row,
    effective_availability
):
    actual = {
        "timestamp": pd.Timestamp(
            simulation_row["timestamp"]
        ),
        "solar_generation_kwh": float(
            simulation_row["solar_generation_kwh"]
        ),
        "ev_demand_kwh": float(
            simulation_row["ev_demand_kwh"]
        ),
        "tariff_period": simulation_row["tariff_period"]
    }

    for component, column in (
        EventManager.AVAILABILITY_COLUMNS.items()
    ):
        actual[column] = int(
            effective_availability[component]
        )

    return actual


# ============================================================
# Append observed data to forecasting history
# ============================================================

def append_observation_to_history(history, simulation_row):
    observation = {
        "timestamp": pd.Timestamp(
            simulation_row["timestamp"]
        ),
        "solar_generation_kwh": float(
            simulation_row["solar_generation_kwh"]
        ),
        "ev_demand_kwh": float(
            simulation_row["ev_demand_kwh"]
        ),
        "irradiance_w_m2": float(
            simulation_row["irradiance_w_m2"]
        ),
        "cloud_cover": float(
            simulation_row["cloud_cover"]
        ),
        "ambient_temperature_c": float(
            simulation_row["ambient_temperature_c"]
        )
    }

    updated_history = pd.concat(
        [
            history,
            pd.DataFrame([observation])
        ],
        ignore_index=True
    )

    return updated_history


# ============================================================
# Main rolling simulation
# ============================================================

def run_rolling_simulation(
    historical_data,
    simulation_data,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    event_manager = EventManager(DATA_DIR)

    failure_monitor = FailureMonitor(
        recovery_confirmation_hours=RECOVERY_CONFIRMATION_HOURS
    )

    adaptive_controller = AdaptiveController(
        event_manager
    )

    # Only historical and already-observed simulation data
    # are available to the forecasting model.
    history = historical_data.copy()

    # Carry the actual battery state between simulation hours.
    battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    simulation_results = []
    dispatch_records = []
    forecast_records = []
    optimisation_records = []
    control_records = []
    convergence_records = []

    total_intervals = len(simulation_data)

    print("\nStarting rolling simulation.")
    print("Simulation intervals:", total_intervals)
    print("Forecast horizon:", FORECAST_HORIZON)
    print("Initial battery energy:", battery_energy, "kWh")

    if USE_FULL_GA_CONFIGURATION:
        population_size = cfg.GA_POPULATION_SIZE
        max_generations = cfg.GA_MAX_GENERATIONS
    else:
        population_size = TEST_POPULATION_SIZE
        max_generations = TEST_GENERATIONS

    print("GA population:", population_size)
    print("GA generations:", max_generations)

    for index, simulation_row in simulation_data.iterrows():

        timestamp = pd.Timestamp(
            simulation_row["timestamp"]
        )

        print("\n" + "-" * 65)
        print(
            f"Simulation interval {index + 1}/{total_intervals}: "
            f"{timestamp}"
        )

        # ----------------------------------------------------
        # 1. Read current component availability
        # ----------------------------------------------------

        current_state = event_manager.get_state(timestamp)

        monitor_state = failure_monitor.update(
            availability=current_state["availability"],
            timestamp=timestamp
        )

        # ----------------------------------------------------
        # 2. Evaluate failure and announcement events
        # ----------------------------------------------------

        decision = adaptive_controller.evaluate(
            monitor_state=monitor_state,
            timestamp=timestamp
        )

        print("Operating mode:", decision["mode"])
        print("Active failures:", decision["active_failures"])

        if decision["new_failures"]:
            print(
                "New failures:",
                decision["new_failures"]
            )

        if decision["recovered_components"]:
            print(
                "Confirmed recoveries:",
                decision["recovered_components"]
            )

        if decision["new_announcements"]:
            print(
                "New announcements:",
                len(decision["new_announcements"])
            )

        # ----------------------------------------------------
        # 3. Generate the next 24-hour forecast
        # ----------------------------------------------------

        forecast, future_timestamps = generate_rolling_forecast(
            history=history,
            current_timestamp=timestamp,
            solar_model=solar_model,
            ev_model=ev_model,
            solar_features=solar_features,
            ev_features=ev_features
        )

        forecast_output = forecast.copy()

        forecast_output.insert(
            0,
            "optimisation_timestamp",
            timestamp
        )

        forecast_records.append(forecast_output)

        # ----------------------------------------------------
        # 4. Prepare availability-aware scenarios
        # ----------------------------------------------------

        announcements = (
            event_manager.get_announced_disconnections(
                start_time=timestamp,
                horizon_hours=FORECAST_HORIZON
            )
        )

        component_availability, effective_current = (
            create_component_availability(
                current_availability=current_state["availability"],
                active_failures=monitor_state["active_failures"],
                announcements=announcements,
                future_timestamps=future_timestamps
            )
        )

        scenarios = generate_rolling_scenarios(
            forecast=forecast,
            simulation_data=simulation_data,
            future_timestamps=future_timestamps,
            component_availability=component_availability
        )

        # ----------------------------------------------------
        # 5. Run the GA for the next 24 hours
        # ----------------------------------------------------

        # One optimisation per hour.
        # Event-triggered and scheduled rolling optimisation
        # are combined into this single GA execution.
        print("\nRunning 24-hour GA optimisation.")

        optimisation, execution_time = run_optimisation(
            scenarios=scenarios,
            initial_battery_energy=battery_energy,
            random_seed=cfg.RANDOM_SEED + index
        )

        best_dispatch = optimisation["best_dispatch"]

        if len(best_dispatch) != FORECAST_HORIZON:
            raise ValueError(
                "GA returned a dispatch with an incorrect horizon."
            )

        print(
            f"GA completed in {execution_time:.2f} seconds."
        )
        print(
            f"Best fitness: {optimisation['best_fitness']:,.2f}"
        )

        # ----------------------------------------------------
        # 6. Extract and execute only the first hour
        # ----------------------------------------------------

        current_dispatch = best_dispatch.iloc[0].to_dict()

        actual_interval = prepare_actual_interval(
            simulation_row=simulation_row,
            effective_availability=effective_current
        )

        battery_energy_before = battery_energy

        interval_result = simulate_hour(
            actual=actual_interval,
            dispatch=current_dispatch,
            battery_energy_kwh=battery_energy
        )

        interval_result["timestamp"] = timestamp

        battery_energy = float(
            interval_result["battery_energy_end_kwh"]
        )

        if not np.isfinite(battery_energy):
            raise ValueError(
                f"Invalid battery state after simulation at {timestamp}."
            )

        simulation_results.append(interval_result)

        # ----------------------------------------------------
        # 7. Record executed dispatch
        # ----------------------------------------------------

        dispatch_record = {
            "timestamp": timestamp,
            **current_dispatch
        }

        dispatch_records.append(dispatch_record)

        # ----------------------------------------------------
        # 8. Record optimisation details
        # ----------------------------------------------------

        optimisation_records.append({
            "timestamp": timestamp,
            "mode": decision["mode"],
            "event_triggered": decision[
                "reoptimization_required"
            ],
            "reoptimization_reason": decision["reason"],
            "active_failures": json.dumps(
                decision["active_failures"]
            ),
            "new_failures": json.dumps(
                decision["new_failures"]
            ),
            "recovered_components": json.dumps(
                decision["recovered_components"]
            ),
            "new_announcements": json.dumps(
                decision["new_announcements"],
                default=json_default
            ),
            "initial_battery_energy_kwh": battery_energy_before,
            "final_battery_energy_kwh": battery_energy,
            "best_fitness": float(
                optimisation["best_fitness"]
            ),
            "generations_completed": int(
                optimisation["generations_completed"]
            ),
            "execution_time_seconds": float(execution_time)
        })

        # ----------------------------------------------------
        # 9. Record control decisions
        # ----------------------------------------------------

        control_records.append({
            "timestamp": timestamp,
            "mode": decision["mode"],
            "reoptimization_required": decision[
                "reoptimization_required"
            ],
            "reason": decision["reason"],
            "active_failures": json.dumps(
                decision["active_failures"]
            ),
            "critical_failures": json.dumps(
                decision["critical_failures"]
            ),
            "charger_failures": json.dumps(
                decision["charger_failures"]
            ),
            "new_failures": json.dumps(
                decision["new_failures"]
            ),
            "recovered_components": json.dumps(
                decision["recovered_components"]
            ),
            "announced_grid_outage": current_state[
                "announced_grid_outage"
            ],
            "unannounced_grid_outage": current_state[
                "unannounced_grid_outage"
            ]
        })

        # ----------------------------------------------------
        # 10. Record GA convergence history
        # ----------------------------------------------------

        for generation_record in optimisation["history"]:
            convergence_records.append({
                "timestamp": timestamp,
                **generation_record
            })

        # ----------------------------------------------------
        # 11. Update forecasting history
        # ----------------------------------------------------

        # The actual observation is added only after the
        # current interval has been simulated.
        history = append_observation_to_history(
            history=history,
            simulation_row=simulation_row
        )

        print(
            f"Executed dispatch. Battery energy: "
            f"{battery_energy:.2f} kWh"
        )

    # ========================================================
    # Compile final outputs
    # ========================================================

    results_df = pd.DataFrame(simulation_results)
    dispatch_df = pd.DataFrame(dispatch_records)
    forecasts_df = pd.concat(
        forecast_records,
        ignore_index=True
    )
    optimisation_df = pd.DataFrame(optimisation_records)
    control_df = pd.DataFrame(control_records)
    convergence_df = pd.DataFrame(convergence_records)

    if len(results_df) != total_intervals:
        raise RuntimeError(
            "The rolling simulation did not complete all intervals."
        )

    metrics = calculate_simulation_metrics(
        results_df
    )

    return {
        "simulation_results": results_df,
        "dispatch": dispatch_df,
        "forecasts": forecasts_df,
        "optimisation_log": optimisation_df,
        "control_log": control_df,
        "convergence_history": convergence_df,
        "metrics": metrics
    }


# ============================================================
# Save experiment results
# ============================================================

def save_results(results):
    results["dispatch"].to_csv(
        RESULTS_DIR / "rolling_dispatch.csv",
        index=False
    )

    results["simulation_results"].to_csv(
        RESULTS_DIR / "rolling_simulation_results.csv",
        index=False
    )

    results["forecasts"].to_csv(
        RESULTS_DIR / "rolling_forecasts.csv",
        index=False
    )

    results["optimisation_log"].to_csv(
        RESULTS_DIR / "rolling_optimisation_log.csv",
        index=False
    )

    results["control_log"].to_csv(
        RESULTS_DIR / "rolling_control_events.csv",
        index=False
    )

    results["convergence_history"].to_csv(
        RESULTS_DIR / "rolling_convergence_history.csv",
        index=False
    )

    save_json(
        results["metrics"],
        RESULTS_DIR / "rolling_simulation_metrics.json"
    )

    summary = {
        "simulation_intervals": len(
            results["simulation_results"]
        ),
        "forecast_horizon_hours": FORECAST_HORIZON,
        "population_size": (
            cfg.GA_POPULATION_SIZE
            if USE_FULL_GA_CONFIGURATION
            else TEST_POPULATION_SIZE
        ),
        "maximum_generations": (
            cfg.GA_MAX_GENERATIONS
            if USE_FULL_GA_CONFIGURATION
            else TEST_GENERATIONS
        ),
        "full_ga_configuration": USE_FULL_GA_CONFIGURATION,
        "total_optimisations": len(
            results["optimisation_log"]
        ),
        "event_triggered_optimisations": int(
            results["optimisation_log"][
                "event_triggered"
            ].sum()
        ),
        "failure_aware_intervals": int(
            (
                results["control_log"]["mode"]
                == "failure_aware"
            ).sum()
        )
    }

    save_json(
        summary,
        RESULTS_DIR / "rolling_optimisation_summary.json"
    )

    print("\nAll experiment results saved to:")
    print(RESULTS_DIR)


# ============================================================
# Main execution
# ============================================================

def main():
    print("=" * 70)
    print("ML-GA EV CHARGING STATION ENERGY MANAGEMENT")
    print("Rolling-Horizon and Failure-Aware Simulation")
    print("=" * 70)

    print("\nLoading datasets.")

    historical_data = load_dataset(
        HISTORICAL_FILE
    )

    simulation_data = load_dataset(
        SIMULATION_FILE
    )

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
            "irradiance_w_m2",
            "cloud_cover",
            "ambient_temperature_c",
            "tariff_period",
            *EventManager.AVAILABILITY_COLUMNS.values()
        ],
        "Simulation dataset"
    )

    validate_simulation_timeline(
        historical_data,
        simulation_data
    )

    print(
        "Historical observations:",
        len(historical_data)
    )

    print(
        "Simulation observations:",
        len(simulation_data)
    )

    print("\nLoading forecasting models.")

    (
        solar_model,
        ev_model,
        solar_features,
        ev_features
    ) = load_forecasting_artifacts()

    print("\nRunning rolling simulation.")

    results = run_rolling_simulation(
        historical_data=historical_data,
        simulation_data=simulation_data,
        solar_model=solar_model,
        ev_model=ev_model,
        solar_features=solar_features,
        ev_features=ev_features
    )

    print("\nSaving results.")

    save_results(results)

    print("\n" + "=" * 70)
    print("ROLLING SIMULATION COMPLETED")
    print("=" * 70)

    print("\nFinal simulation metrics:")
    print(
        json.dumps(
            results["metrics"],
            indent=4,
            default=json_default
        )
    )

    print("\nOptimisation summary:")
    print(
        "Total optimisations:",
        len(results["optimisation_log"])
    )

    print(
        "Event-triggered optimisations:",
        int(
            results["optimisation_log"][
                "event_triggered"
            ].sum()
        )
    )

    print(
        "Failure-aware intervals:",
        int(
            (
                results["control_log"]["mode"]
                == "failure_aware"
            ).sum()
        )
    )

    print("\nResults directory:", RESULTS_DIR)


if __name__ == "__main__":
    main()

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
    simulate_hour,
    calculate_simulation_metrics
)
from control.event_manager import EventManager
from control.failure_monitor import FailureMonitor
from control.adaptive_controller import AdaptiveController


# ============================================================
# Configuration
# ============================================================

FORECAST_HORIZON = 24

# Initial integration-test configuration.
TEST_POPULATION_SIZE = 10
TEST_GENERATIONS = 3

# Enable only after the complete rolling simulation has passed.
USE_FULL_GA_CONFIGURATION = False

RECOVERY_CONFIRMATION_HOURS = 2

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
# JSON serialization
# ============================================================

def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, (np.ndarray,)):
        return value.tolist()

    if pd.isna(value):
        return None

    return str(value)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=json_default
        )


# ============================================================
# Dataset loading and validation
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    data = pd.read_csv(path)

    if "timestamp" not in data.columns:
        raise ValueError(
            f"'timestamp' column missing from {path.name}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="raise"
    )

    data = (
        data.sort_values("timestamp")
        .reset_index(drop=True)
    )

    aliases = {
        "solar_irradiance_wm2": "irradiance_w_m2",
        "solar_irradiance_w_m2": "irradiance_w_m2"
    }

    for old_name, new_name in aliases.items():
        if (
            old_name in data.columns
            and new_name not in data.columns
        ):
            data = data.rename(
                columns={old_name: new_name}
            )

    if data["timestamp"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in {path.name}."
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


def validate_simulation_timeline(historical_data, simulation_data):
    expected_intervals = cfg.SIMULATION_INTERVALS

    if len(simulation_data) != expected_intervals:
        raise ValueError(
            f"Expected {expected_intervals} simulation observations, "
            f"but found {len(simulation_data)}."
        )

    if len(simulation_data) < FORECAST_HORIZON:
        raise ValueError(
            "Simulation dataset is shorter than the forecast horizon."
        )

    if (
        simulation_data["timestamp"].iloc[0]
        <= historical_data["timestamp"].max()
    ):
        raise ValueError(
            "Simulation timestamps must occur after historical data."
        )

    differences = (
        simulation_data["timestamp"]
        .diff()
        .dropna()
    )

    if not (
        differences == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Simulation timestamps must have consecutive hourly intervals."
        )

    if (
        historical_data["timestamp"].diff().dropna()
        != pd.Timedelta(hours=1)
    ).any():
        raise ValueError(
            "Historical observations must have consecutive hourly intervals."
        )


# ============================================================
# Forecasting artifact loading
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

    with open(
        FEATURE_FILE,
        "r",
        encoding="utf-8"
    ) as file:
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
# Tariff horizon generation
# ============================================================

def create_tariff_horizon(
    simulation_data,
    future_timestamps
):
    tariff_by_hour = {}

    for hour in range(24):
        matching = simulation_data.loc[
            simulation_data["timestamp"].dt.hour == hour,
            "tariff_period"
        ]

        if matching.empty:
            raise ValueError(
                f"No tariff information available for hour {hour}."
            )

        modes = matching.mode()

        if modes.empty:
            raise ValueError(
                f"Could not determine tariff period for hour {hour}."
            )

        tariff_by_hour[hour] = modes.iloc[0]

    return [
        tariff_by_hour[timestamp.hour]
        for timestamp in future_timestamps
    ]


# ============================================================
# Current and future component availability
# ============================================================

def create_component_availability(
    current_availability,
    active_failures,
    announcements,
    future_timestamps
):
    availability_rows = []

    # Keep a component unavailable until its recovery has
    # been confirmed by FailureMonitor.
    effective_current = dict(current_availability)

    for component in active_failures:
        effective_current[component] = 0

    for timestamp in future_timestamps:
        row = effective_current.copy()

        # Apply known announced disconnections.
        # No future recovery times are used.
        for _, announcement in announcements.iterrows():
            component = announcement["component"]

            disconnection_time = pd.Timestamp(
                announcement["disconnection_time"]
            )

            if timestamp >= disconnection_time:
                row[component] = 0

        availability_rows.append(row)

    availability = pd.DataFrame(availability_rows)

    if len(availability) != FORECAST_HORIZON:
        raise ValueError(
            "Component availability horizon has an incorrect length."
        )

    # Convert component names into the availability column
    # names expected by the fitness and simulation modules.
    availability = availability.rename(
        columns=EventManager.AVAILABILITY_COLUMNS
    )

    availability.insert(
        0,
        "timestamp",
        future_timestamps
    )

    return availability, effective_current


# ============================================================
# Generate rolling 24-hour forecast
# ============================================================

def generate_rolling_forecast(
    history,
    current_timestamp,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    future_timestamps = pd.date_range(
        start=current_timestamp,
        periods=FORECAST_HORIZON,
        freq="h"
    )

    forecast = forecast_next_24_hours(
        solar_model=solar_model,
        ev_model=ev_model,
        history=history,
        future_timestamps=future_timestamps,
        solar_features=solar_features,
        ev_features=ev_features
    )

    if len(forecast) != FORECAST_HORIZON:
        raise ValueError(
            "Forecast function returned an incorrect number of rows."
        )

    if forecast.isna().any().any():
        raise ValueError(
            "Forecast contains missing values."
        )

    return forecast, future_timestamps


# ============================================================
# Generate availability-aware forecast scenarios
# ============================================================

def generate_rolling_scenarios(
    forecast,
    simulation_data,
    future_timestamps,
    component_availability
):
    tariff_periods = create_tariff_horizon(
        simulation_data,
        future_timestamps
    )

    scenarios = create_forecast_scenarios(
        forecast=forecast,
        tariff_periods=tariff_periods,
        component_availability=component_availability
    )

    if len(scenarios) != cfg.SCENARIO_COUNT:
        raise ValueError(
            f"Expected {cfg.SCENARIO_COUNT} scenarios, "
            f"but generated {len(scenarios)}."
        )

    return scenarios


# ============================================================
# Run genetic algorithm
# ============================================================

def run_optimisation(
    scenarios,
    initial_battery_energy,
    random_seed
):
    if USE_FULL_GA_CONFIGURATION:
        population_size = cfg.GA_POPULATION_SIZE
        max_generations = cfg.GA_MAX_GENERATIONS
    else:
        population_size = TEST_POPULATION_SIZE
        max_generations = TEST_GENERATIONS

    start_time = time.perf_counter()

    optimisation = optimize_dispatch(
        scenarios=scenarios,
        population_size=population_size,
        max_generations=max_generations,
        initial_battery_energy=initial_battery_energy,
        random_seed=random_seed,
        verbose=False,
        horizon_hours=FORECAST_HORIZON
    )

    execution_time = time.perf_counter() - start_time

    return optimisation, execution_time


# ============================================================
# Prepare actual current-hour simulation input
# ============================================================

def prepare_actual_interval(
    simulation_row,
    effective_availability
):
    actual = {
        "timestamp": pd.Timestamp(
            simulation_row["timestamp"]
        ),
        "solar_generation_kwh": float(
            simulation_row["solar_generation_kwh"]
        ),
        "ev_demand_kwh": float(
            simulation_row["ev_demand_kwh"]
        ),
        "tariff_period": simulation_row["tariff_period"]
    }

    for component, column in (
        EventManager.AVAILABILITY_COLUMNS.items()
    ):
        actual[column] = int(
            effective_availability[component]
        )

    return actual


# ============================================================
# Append observed data to forecasting history
# ============================================================

def append_observation_to_history(history, simulation_row):
    observation = {
        "timestamp": pd.Timestamp(
            simulation_row["timestamp"]
        ),
        "solar_generation_kwh": float(
            simulation_row["solar_generation_kwh"]
        ),
        "ev_demand_kwh": float(
            simulation_row["ev_demand_kwh"]
        ),
        "irradiance_w_m2": float(
            simulation_row["irradiance_w_m2"]
        ),
        "cloud_cover": float(
            simulation_row["cloud_cover"]
        ),
        "ambient_temperature_c": float(
            simulation_row["ambient_temperature_c"]
        )
    }

    updated_history = pd.concat(
        [
            history,
            pd.DataFrame([observation])
        ],
        ignore_index=True
    )

    return updated_history


# ============================================================
# Main rolling simulation
# ============================================================

def run_rolling_simulation(
    historical_data,
    simulation_data,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    event_manager = EventManager(DATA_DIR)

    failure_monitor = FailureMonitor(
        recovery_confirmation_hours=RECOVERY_CONFIRMATION_HOURS
    )

    adaptive_controller = AdaptiveController(
        event_manager
    )

    # Only historical and already-observed simulation data
    # are available to the forecasting model.
    history = historical_data.copy()

    # Carry the actual battery state between simulation hours.
    battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    simulation_results = []
    dispatch_records = []
    forecast_records = []
    optimisation_records = []
    control_records = []
    convergence_records = []

    total_intervals = len(simulation_data)

    print("\nStarting rolling simulation.")
    print("Simulation intervals:", total_intervals)
    print("Forecast horizon:", FORECAST_HORIZON)
    print("Initial battery energy:", battery_energy, "kWh")

    if USE_FULL_GA_CONFIGURATION:
        population_size = cfg.GA_POPULATION_SIZE
        max_generations = cfg.GA_MAX_GENERATIONS
    else:
        population_size = TEST_POPULATION_SIZE
        max_generations = TEST_GENERATIONS

    print("GA population:", population_size)
    print("GA generations:", max_generations)

    for index, simulation_row in simulation_data.iterrows():

        timestamp = pd.Timestamp(
            simulation_row["timestamp"]
        )

        print("\n" + "-" * 65)
        print(
            f"Simulation interval {index + 1}/{total_intervals}: "
            f"{timestamp}"
        )

        # ----------------------------------------------------
        # 1. Read current component availability
        # ----------------------------------------------------

        current_state = event_manager.get_state(timestamp)

        monitor_state = failure_monitor.update(
            availability=current_state["availability"],
            timestamp=timestamp
        )

        # ----------------------------------------------------
        # 2. Evaluate failure and announcement events
        # ----------------------------------------------------

        decision = adaptive_controller.evaluate(
            monitor_state=monitor_state,
            timestamp=timestamp
        )

        print("Operating mode:", decision["mode"])
        print("Active failures:", decision["active_failures"])

        if decision["new_failures"]:
            print(
                "New failures:",
                decision["new_failures"]
            )

        if decision["recovered_components"]:
            print(
                "Confirmed recoveries:",
                decision["recovered_components"]
            )

        if decision["new_announcements"]:
            print(
                "New announcements:",
                len(decision["new_announcements"])
            )

        # ----------------------------------------------------
        # 3. Generate the next 24-hour forecast
        # ----------------------------------------------------

        forecast, future_timestamps = generate_rolling_forecast(
            history=history,
            current_timestamp=timestamp,
            solar_model=solar_model,
            ev_model=ev_model,
            solar_features=solar_features,
            ev_features=ev_features
        )

        forecast_output = forecast.copy()

        forecast_output.insert(
            0,
            "optimisation_timestamp",
            timestamp
        )

        forecast_records.append(forecast_output)

        # ----------------------------------------------------
        # 4. Prepare availability-aware scenarios
        # ----------------------------------------------------

        announcements = (
            event_manager.get_announced_disconnections(
                start_time=timestamp,
                horizon_hours=FORECAST_HORIZON
            )
        )

        component_availability, effective_current = (
            create_component_availability(
                current_availability=current_state["availability"],
                active_failures=monitor_state["active_failures"],
                announcements=announcements,
                future_timestamps=future_timestamps
            )
        )

        scenarios = generate_rolling_scenarios(
            forecast=forecast,
            simulation_data=simulation_data,
            future_timestamps=future_timestamps,
            component_availability=component_availability
        )

        # ----------------------------------------------------
        # 5. Run the GA for the next 24 hours
        # ----------------------------------------------------

        # One optimisation per hour.
        # Event-triggered and scheduled rolling optimisation
        # are combined into this single GA execution.
        print("\nRunning 24-hour GA optimisation.")

        optimisation, execution_time = run_optimisation(
            scenarios=scenarios,
            initial_battery_energy=battery_energy,
            random_seed=cfg.RANDOM_SEED + index
        )

        best_dispatch = optimisation["best_dispatch"]

        if len(best_dispatch) != FORECAST_HORIZON:
            raise ValueError(
                "GA returned a dispatch with an incorrect horizon."
            )

        print(
            f"GA completed in {execution_time:.2f} seconds."
        )
        print(
            f"Best fitness: {optimisation['best_fitness']:,.2f}"
        )

        # ----------------------------------------------------
        # 6. Extract and execute only the first hour
        # ----------------------------------------------------

        current_dispatch = best_dispatch.iloc[0].to_dict()

        actual_interval = prepare_actual_interval(
            simulation_row=simulation_row,
            effective_availability=effective_current
        )

        battery_energy_before = battery_energy

        interval_result = simulate_hour(
            actual=actual_interval,
            dispatch=current_dispatch,
            battery_energy_kwh=battery_energy
        )

        interval_result["timestamp"] = timestamp

        battery_energy = float(
            interval_result["battery_energy_end_kwh"]
        )

        if not np.isfinite(battery_energy):
            raise ValueError(
                f"Invalid battery state after simulation at {timestamp}."
            )

        simulation_results.append(interval_result)

        # ----------------------------------------------------
        # 7. Record executed dispatch
        # ----------------------------------------------------

        dispatch_record = {
            "timestamp": timestamp,
            **current_dispatch
        }

        dispatch_records.append(dispatch_record)

        # ----------------------------------------------------
        # 8. Record optimisation details
        # ----------------------------------------------------

        optimisation_records.append({
            "timestamp": timestamp,
            "mode": decision["mode"],
            "event_triggered": decision[
                "reoptimization_required"
            ],
            "reoptimization_reason": decision["reason"],
            "active_failures": json.dumps(
                decision["active_failures"]
            ),
            "new_failures": json.dumps(
                decision["new_failures"]
            ),
            "recovered_components": json.dumps(
                decision["recovered_components"]
            ),
            "new_announcements": json.dumps(
                decision["new_announcements"],
                default=json_default
            ),
            "initial_battery_energy_kwh": battery_energy_before,
            "final_battery_energy_kwh": battery_energy,
            "best_fitness": float(
                optimisation["best_fitness"]
            ),
            "generations_completed": int(
                optimisation["generations_completed"]
            ),
            "execution_time_seconds": float(execution_time)
        })

        # ----------------------------------------------------
        # 9. Record control decisions
        # ----------------------------------------------------

        control_records.append({
            "timestamp": timestamp,
            "mode": decision["mode"],
            "reoptimization_required": decision[
                "reoptimization_required"
            ],
            "reason": decision["reason"],
            "active_failures": json.dumps(
                decision["active_failures"]
            ),
            "critical_failures": json.dumps(
                decision["critical_failures"]
            ),
            "charger_failures": json.dumps(
                decision["charger_failures"]
            ),
            "new_failures": json.dumps(
                decision["new_failures"]
            ),
            "recovered_components": json.dumps(
                decision["recovered_components"]
            ),
            "announced_grid_outage": current_state[
                "announced_grid_outage"
            ],
            "unannounced_grid_outage": current_state[
                "unannounced_grid_outage"
            ]
        })

        # ----------------------------------------------------
        # 10. Record GA convergence history
        # ----------------------------------------------------

        for generation_record in optimisation["history"]:
            convergence_records.append({
                "timestamp": timestamp,
                **generation_record
            })

        # ----------------------------------------------------
        # 11. Update forecasting history
        # ----------------------------------------------------

        # The actual observation is added only after the
        # current interval has been simulated.
        history = append_observation_to_history(
            history=history,
            simulation_row=simulation_row
        )

        print(
            f"Executed dispatch. Battery energy: "
            f"{battery_energy:.2f} kWh"
        )

    # ========================================================
    # Compile final outputs
    # ========================================================

    results_df = pd.DataFrame(simulation_results)
    dispatch_df = pd.DataFrame(dispatch_records)
    forecasts_df = pd.concat(
        forecast_records,
        ignore_index=True
    )
    optimisation_df = pd.DataFrame(optimisation_records)
    control_df = pd.DataFrame(control_records)
    convergence_df = pd.DataFrame(convergence_records)

    if len(results_df) != total_intervals:
        raise RuntimeError(
            "The rolling simulation did not complete all intervals."
        )

    metrics = calculate_simulation_metrics(
        results_df
    )

    return {
        "simulation_results": results_df,
        "dispatch": dispatch_df,
        "forecasts": forecasts_df,
        "optimisation_log": optimisation_df,
        "control_log": control_df,
        "convergence_history": convergence_df,
        "metrics": metrics
    }


# ============================================================
# Save experiment results
# ============================================================

def save_results(results):
    results["dispatch"].to_csv(
        RESULTS_DIR / "rolling_dispatch.csv",
        index=False
    )

    results["simulation_results"].to_csv(
        RESULTS_DIR / "rolling_simulation_results.csv",
        index=False
    )

    results["forecasts"].to_csv(
        RESULTS_DIR / "rolling_forecasts.csv",
        index=False
    )

    results["optimisation_log"].to_csv(
        RESULTS_DIR / "rolling_optimisation_log.csv",
        index=False
    )

    results["control_log"].to_csv(
        RESULTS_DIR / "rolling_control_events.csv",
        index=False
    )

    results["convergence_history"].to_csv(
        RESULTS_DIR / "rolling_convergence_history.csv",
        index=False
    )

    save_json(
        results["metrics"],
        RESULTS_DIR / "rolling_simulation_metrics.json"
    )

    summary = {
        "simulation_intervals": len(
            results["simulation_results"]
        ),
        "forecast_horizon_hours": FORECAST_HORIZON,
        "population_size": (
            cfg.GA_POPULATION_SIZE
            if USE_FULL_GA_CONFIGURATION
            else TEST_POPULATION_SIZE
        ),
        "maximum_generations": (
            cfg.GA_MAX_GENERATIONS
            if USE_FULL_GA_CONFIGURATION
            else TEST_GENERATIONS
        ),
        "full_ga_configuration": USE_FULL_GA_CONFIGURATION,
        "total_optimisations": len(
            results["optimisation_log"]
        ),
        "event_triggered_optimisations": int(
            results["optimisation_log"][
                "event_triggered"
            ].sum()
        ),
        "failure_aware_intervals": int(
            (
                results["control_log"]["mode"]
                == "failure_aware"
            ).sum()
        )
    }

    save_json(
        summary,
        RESULTS_DIR / "rolling_optimisation_summary.json"
    )

    print("\nAll experiment results saved to:")
    print(RESULTS_DIR)


# ============================================================
# Main execution
# ============================================================

def main():
    print("=" * 70)
    print("ML-GA EV CHARGING STATION ENERGY MANAGEMENT")
    print("Rolling-Horizon and Failure-Aware Simulation")
    print("=" * 70)

    print("\nLoading datasets.")

    historical_data = load_dataset(
        HISTORICAL_FILE
    )

    simulation_data = load_dataset(
        SIMULATION_FILE
    )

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
            "irradiance_w_m2",
            "cloud_cover",
            "ambient_temperature_c",
            "tariff_period",
            *EventManager.AVAILABILITY_COLUMNS.values()
        ],
        "Simulation dataset"
    )

    validate_simulation_timeline(
        historical_data,
        simulation_data
    )

    print(
        "Historical observations:",
        len(historical_data)
    )

    print(
        "Simulation observations:",
        len(simulation_data)
    )

    print("\nLoading forecasting models.")

    (
        solar_model,
        ev_model,
        solar_features,
        ev_features
    ) = load_forecasting_artifacts()

    print("\nRunning rolling simulation.")

    results = run_rolling_simulation(
        historical_data=historical_data,
        simulation_data=simulation_data,
        solar_model=solar_model,
        ev_model=ev_model,
        solar_features=solar_features,
        ev_features=ev_features
    )

    print("\nSaving results.")

    save_results(results)

    print("\n" + "=" * 70)
    print("ROLLING SIMULATION COMPLETED")
    print("=" * 70)

    print("\nFinal simulation metrics:")
    print(
        json.dumps(
            results["metrics"],
            indent=4,
            default=json_default
        )
    )

    print("\nOptimisation summary:")
    print(
        "Total optimisations:",
        len(results["optimisation_log"])
    )

    print(
        "Event-triggered optimisations:",
        int(
            results["optimisation_log"][
                "event_triggered"
            ].sum()
        )
    )

    print(
        "Failure-aware intervals:",
        int(
            (
                results["control_log"]["mode"]
                == "failure_aware"
            ).sum()
        )
    )

    print("\nResults directory:", RESULTS_DIR)


if __name__ == "__main__":
    main()
