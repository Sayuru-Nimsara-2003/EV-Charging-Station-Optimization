from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from config import system_config as cfg
from ga.optimizer import optimize_dispatch
import main as pipeline


# ============================================================
# Tuning configuration
# ============================================================

TIME_BUDGET_SECONDS = 300 * 60
STOP_RESERVE_SECONDS = 60

EVALUATION_WINDOW_HOURS = 6
TARGET_CANDIDATES = 20

RANDOM_SEARCH_SEED = 42
WINDOW_SELECTION_SEED = 42

POPULATION_OPTIONS = [8, 10, 12, 15, 18, 20, 24]
GENERATION_OPTIONS = [4, 5, 6, 8, 10, 12]
MUTATION_OPTIONS = [0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24]
STAGNATION_OPTIONS = [5, 8, 10]

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "ga_tuning"

RESULTS_FILE = OUTPUT_DIR / "tuning_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "tuning_summary.csv"
CONFIG_FILE = OUTPUT_DIR / "best_configuration.json"
REPORT_FILE = OUTPUT_DIR / "tuning_report.txt"


# ============================================================
# Load datasets and forecasting models
# ============================================================

def load_tuning_data():
    print("=" * 75)
    print("LOADING TUNING DATA")
    print("=" * 75)

    historical_data = pipeline.load_dataset(
        pipeline.HISTORICAL_FILE
    )

    simulation_data = pipeline.load_dataset(
        pipeline.SIMULATION_FILE
    )

    pipeline.validate_simulation_timeline(
        historical_data,
        simulation_data
    )

    (
        solar_model,
        ev_model,
        solar_features,
        ev_features
    ) = pipeline.load_forecasting_artifacts()

    print("Historical observations:", len(historical_data))
    print("Simulation observations:", len(simulation_data))
    print("Evaluation window:", EVALUATION_WINDOW_HOURS, "hours")

    return (
        historical_data,
        simulation_data,
        solar_model,
        ev_model,
        solar_features,
        ev_features
    )


# ============================================================
# Select two identical six-hour windows for every candidate
# ============================================================

def select_evaluation_windows(simulation_data):
    df = simulation_data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    window_size = EVALUATION_WINDOW_HOURS

    if len(df) < window_size:
        raise ValueError("Simulation dataset is shorter than six hours.")

    availability_columns = list(
        pipeline.EventManager.AVAILABILITY_COLUMNS.values()
    )

    valid_starts = range(len(df) - window_size + 1)

    windows = []

    # --------------------------------------------------------
    # Window 1: First grid outage
    # --------------------------------------------------------

    grid_column = pipeline.EventManager.AVAILABILITY_COLUMNS["grid"]

    grid_outages = df.index[
        df[grid_column] == 0
    ].tolist()

    if grid_outages:
        outage_index = grid_outages[0]
        target_index = max(0, outage_index - 2)

        target_index = min(
            target_index,
            len(df) - window_size
        )

        windows.append({
            "window_id": "W1_Grid_Outage",
            "start_index": target_index
        })

    # --------------------------------------------------------
    # Window 2: High net-demand operating period
    # --------------------------------------------------------

    candidates = []

    for start_index in valid_starts:
        window = df.iloc[
            start_index:start_index + window_size
        ]

        if len(window) != window_size:
            continue

        if (window[availability_columns] == 0).any().any():
            continue

        net_demand = (
            window["ev_demand_kwh"].sum()
            - window["solar_generation_kwh"].sum()
        )

        candidates.append({
            "start_index": start_index,
            "net_demand": float(net_demand)
        })

    if candidates:
        selected_indices = {
            item["start_index"]
            for item in windows
        }

        candidates = [
            item for item in candidates
            if all(
                abs(item["start_index"] - selected)
                >= window_size
                for selected in selected_indices
            )
        ]

        if candidates:
            highest_demand = max(
                candidates,
                key=lambda item: item["net_demand"]
            )

            windows.append({
                "window_id": "W2_High_Net_Demand",
                "start_index": highest_demand["start_index"]
            })

    # --------------------------------------------------------
    # Fallback if no outage window exists
    # --------------------------------------------------------

    if not windows:
        rng = np.random.default_rng(WINDOW_SELECTION_SEED)

        selected_index = int(
            rng.choice(list(valid_starts))
        )

        windows.append({
            "window_id": "W1_Random",
            "start_index": selected_index
        })

    # --------------------------------------------------------
    # Convert indices to timestamps
    # --------------------------------------------------------

    selected_windows = []

    for item in windows:
        timestamp = pd.Timestamp(
            df.iloc[item["start_index"]]["timestamp"]
        )

        selected_windows.append({
            "window_id": item["window_id"],
            "timestamp": timestamp,
            "start_index": item["start_index"]
        })

    print("\nSelected evaluation windows:")

    for window in selected_windows:
        print(
            window["window_id"],
            "|",
            window["timestamp"],
            "|",
            EVALUATION_WINDOW_HOURS,
            "hours"
        )

    return selected_windows


# ============================================================
# Prepare forecasting history and failure-monitor state
# ============================================================

def prepare_window_state(
    start_index,
    historical_data,
    simulation_data,
    event_manager
):
    history = pd.concat(
        [
            historical_data,
            simulation_data.iloc[:start_index]
        ],
        ignore_index=True
    )

    history = history.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    failure_monitor = pipeline.FailureMonitor(
        recovery_confirmation_hours=2
    )

    # Reconstruct the failure-monitor state using only
    # observations available before the selected window.

    for index in range(start_index):
        previous_timestamp = pd.Timestamp(
            simulation_data.iloc[index]["timestamp"]
        )

        previous_state = event_manager.get_state(
            previous_timestamp
        )

        failure_monitor.update(
            availability=previous_state["availability"],
            timestamp=previous_timestamp
        )

    return history, failure_monitor


# ============================================================
# Build GA scenarios for one simulation hour
# ============================================================

def prepare_hour_scenarios(
    timestamp,
    history,
    simulation_data,
    event_manager,
    failure_monitor,
    solar_model,
    ev_model,
    solar_features,
    ev_features
):
    current_state = event_manager.get_state(timestamp)

    monitor_state = failure_monitor.update(
        availability=current_state["availability"],
        timestamp=timestamp
    )

    forecast, future_timestamps = (
        pipeline.generate_rolling_forecast(
            history=history,
            current_timestamp=timestamp,
            solar_model=solar_model,
            ev_model=ev_model,
            solar_features=solar_features,
            ev_features=ev_features
        )
    )

    announcements = event_manager.get_announced_disconnections(
        start_time=timestamp,
        horizon_hours=cfg.FORECAST_HORIZON
    )

    component_availability, effective_current = (
        pipeline.create_component_availability(
            current_availability=current_state["availability"],
            active_failures=monitor_state["active_failures"],
            announcements=announcements,
            future_timestamps=future_timestamps
        )
    )

    scenarios = pipeline.generate_rolling_scenarios(
        forecast=forecast,
        simulation_data=simulation_data,
        future_timestamps=future_timestamps,
        component_availability=component_availability
    )

    return scenarios, effective_current


# ============================================================
# Apply candidate GA parameters
# ============================================================

def apply_configuration(configuration):
    cfg.GA_MUTATION_PROBABILITY = (
        configuration["mutation_probability"]
    )

    cfg.GA_STAGNATION_LIMIT = (
        configuration["stagnation_limit"]
    )


# ============================================================
# Evaluate one candidate on one six-hour physical window
# ============================================================

def evaluate_window(
    configuration,
    window,
    historical_data,
    simulation_data,
    solar_model,
    ev_model,
    solar_features,
    ev_features,
    event_manager,
    random_seed,
    deadline
):
    start_index = window["start_index"]

    history, failure_monitor = prepare_window_state(
        start_index=start_index,
        historical_data=historical_data,
        simulation_data=simulation_data,
        event_manager=event_manager
    )

    battery_energy = float(
        cfg.BATTERY_INITIAL_ENERGY_KWH
    )

    simulation_results = []
    dispatch_records = []
    optimisation_records = []

    window_data = simulation_data.iloc[
        start_index:start_index + EVALUATION_WINDOW_HOURS
    ]

    if len(window_data) != EVALUATION_WINDOW_HOURS:
        raise ValueError(
            "Selected evaluation window does not contain six hours."
        )

    print(
        "\nEvaluating",
        window["window_id"],
        "from",
        window["timestamp"]
    )

    for hour_index, (_, simulation_row) in enumerate(
        window_data.iterrows()
    ):
        if time.perf_counter() >= deadline:
            raise TimeoutError(
                "Time budget reached during candidate evaluation."
            )

        timestamp = pd.Timestamp(
            simulation_row["timestamp"]
        )

        print(
            f"\n  Hour {hour_index + 1}/"
            f"{EVALUATION_WINDOW_HOURS}: {timestamp}"
        )

        scenarios, effective_current = prepare_hour_scenarios(
            timestamp=timestamp,
            history=history,
            simulation_data=simulation_data,
            event_manager=event_manager,
            failure_monitor=failure_monitor,
            solar_model=solar_model,
            ev_model=ev_model,
            solar_features=solar_features,
            ev_features=ev_features
        )

        optimisation_start = time.perf_counter()

        optimisation = optimize_dispatch(
            scenarios=scenarios,
            population_size=configuration["population_size"],
            max_generations=configuration["max_generations"],
            initial_battery_energy=battery_energy,
            random_seed=random_seed + hour_index,
            verbose=False,
            horizon_hours=cfg.FORECAST_HORIZON
        )

        optimisation_time = (
            time.perf_counter() - optimisation_start
        )

        best_dispatch = optimisation["best_dispatch"]

        if len(best_dispatch) != cfg.FORECAST_HORIZON:
            raise ValueError(
                "GA returned an incorrect dispatch horizon."
            )

        current_dispatch = best_dispatch.iloc[0].to_dict()

        actual_interval = pipeline.prepare_actual_interval(
            simulation_row=simulation_row,
            effective_availability=effective_current
        )

        battery_before = battery_energy

        interval_result = pipeline.simulate_hour(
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
                "Invalid battery energy after simulation."
            )

        simulation_results.append(interval_result)

        dispatch_records.append({
            "timestamp": timestamp,
            **current_dispatch
        })

        optimisation_records.append({
            "timestamp": timestamp,
            "best_fitness": float(
                optimisation["best_fitness"]
            ),
            "generations_completed": int(
                optimisation["generations_completed"]
            ),
            "runtime_seconds": optimisation_time,
            "battery_before_kwh": battery_before,
            "battery_after_kwh": battery_energy
        })

        history = pipeline.append_observation_to_history(
            history=history,
            simulation_row=simulation_row
        )

        print(
            f"  Best fitness: "
            f"{optimisation['best_fitness']:,.2f}"
        )

        print(
            f"  GA runtime: {optimisation_time:.2f}s"
        )

        print(
            f"  Battery energy: {battery_energy:.2f} kWh"
        )

    results_df = pd.DataFrame(simulation_results)

    metrics = pipeline.calculate_simulation_metrics(
        results_df
    )

    return {
        "metrics": metrics,
        "dispatch": pd.DataFrame(dispatch_records),
        "optimisation": pd.DataFrame(optimisation_records),
        "simulation": results_df
    }


# ============================================================
# Random candidate generation
# ============================================================

def generate_candidates():
    rng = np.random.default_rng(RANDOM_SEARCH_SEED)

    candidates = []
    seen = set()

    while len(candidates) < TARGET_CANDIDATES:
        configuration = {
            "population_size": int(
                rng.choice(POPULATION_OPTIONS)
            ),
            "max_generations": int(
                rng.choice(GENERATION_OPTIONS)
            ),
            "mutation_probability": float(
                rng.choice(MUTATION_OPTIONS)
            ),
            "stagnation_limit": int(
                rng.choice(STAGNATION_OPTIONS)
            )
        }

        key = (
            configuration["population_size"],
            configuration["max_generations"],
            configuration["mutation_probability"],
            configuration["stagnation_limit"]
        )

        if key in seen:
            continue

        seen.add(key)
        configuration["candidate_id"] = (
            f"C{len(candidates) + 1:03d}"
        )

        candidates.append(configuration)

    return candidates


# ============================================================
# Evaluate one complete candidate across all windows
# ============================================================

def evaluate_candidate(
    configuration,
    windows,
    data,
    event_manager,
    deadline
):
    apply_configuration(configuration)

    window_records = []

    total_cost = 0.0
    total_unserved = 0.0
    total_demand = 0.0
    total_delivered = 0.0
    total_fuel = 0.0
    total_constraints = 0

    total_runtime = 0.0
    total_generations = 0

    print("\n" + "=" * 75)
    print("CANDIDATE:", configuration["candidate_id"])
    print("=" * 75)

    print(
        "Population:",
        configuration["population_size"]
    )

    print(
        "Generations:",
        configuration["max_generations"]
    )

    print(
        "Mutation:",
        configuration["mutation_probability"]
    )

    print(
        "Stagnation:",
        configuration["stagnation_limit"]
    )

    for window_index, window in enumerate(windows):
        result = evaluate_window(
            configuration=configuration,
            window=window,
            historical_data=data["historical_data"],
            simulation_data=data["simulation_data"],
            solar_model=data["solar_model"],
            ev_model=data["ev_model"],
            solar_features=data["solar_features"],
            ev_features=data["ev_features"],
            event_manager=event_manager,
            random_seed=cfg.RANDOM_SEED + window_index * 1000,
            deadline=deadline
        )

        metrics = result["metrics"]

        cost = float(
            metrics["total_operating_cost"]
        )

        unserved = float(
            metrics["total_ev_unserved_kwh"]
        )

        demand = float(
            metrics["total_ev_demand_kwh"]
        )

        delivered = float(
            metrics["total_ev_delivered_kwh"]
        )

        fuel = float(
            metrics["total_generator_fuel_litres"]
        )

        constraints = int(
            metrics["constraint_violations"]
        )

        total_cost += cost
        total_unserved += unserved
        total_demand += demand
        total_delivered += delivered
        total_fuel += fuel
        total_constraints += constraints

        total_runtime += float(
            result["optimisation"]["runtime_seconds"].sum()
        )

        total_generations += int(
            result["optimisation"]["generations_completed"].sum()
        )

        window_records.append({
            "window_id": window["window_id"],
            "operating_cost": cost,
            "ev_demand_kwh": demand,
            "ev_delivered_kwh": delivered,
            "ev_unserved_kwh": unserved,
            "generator_fuel_litres": fuel,
            "constraint_violations": constraints
        })

        print("\nWindow metrics:")
        print("Operating cost:", round(cost, 2))
        print("EV demand:", round(demand, 2))
        print("EV delivered:", round(delivered, 2))
        print("EV unserved:", round(unserved, 2))
        print("Generator fuel:", round(fuel, 2))
        print("Constraint violations:", constraints)

    fulfilment = (
        total_delivered / total_demand * 100
        if total_demand > 0
        else 100.0
    )

    record = {
        **configuration,
        "total_operating_cost": total_cost,
        "total_ev_demand_kwh": total_demand,
        "total_ev_delivered_kwh": total_delivered,
        "total_ev_unserved_kwh": total_unserved,
        "ev_fulfilment_percent": fulfilment,
        "generator_fuel_litres": total_fuel,
        "constraint_violations": total_constraints,
        "total_ga_runtime_seconds": total_runtime,
        "mean_ga_runtime_seconds": (
            total_runtime
            / (len(windows) * EVALUATION_WINDOW_HOURS)
        ),
        "mean_generations_completed": (
            total_generations
            / (len(windows) * EVALUATION_WINDOW_HOURS)
        ),
        "status": "success",
        "error": ""
    }

    record["window_results"] = json.dumps(
        window_records
    )

    print("\nCandidate summary:")
    print("Total operating cost:", round(total_cost, 2))
    print("EV fulfilment:", round(fulfilment, 2), "%")
    print("Unserved EV energy:", round(total_unserved, 2), "kWh")
    print("Generator fuel:", round(total_fuel, 2), "L")
    print("Constraint violations:", total_constraints)
    print("Total GA runtime:", round(total_runtime, 2), "s")

    return record


# ============================================================
# Save results after every completed candidate
# ============================================================

def save_checkpoint(records):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        RESULTS_FILE,
        index=False
    )

    print("\nCheckpoint saved:", RESULTS_FILE)


# ============================================================
# Run random search
# ============================================================

def run_tuning():
    start_time = time.perf_counter()

    deadline = (
        start_time
        + TIME_BUDGET_SECONDS
        - STOP_RESERVE_SECONDS
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_values = load_tuning_data()

    data = {
        "historical_data": data_values[0],
        "simulation_data": data_values[1],
        "solar_model": data_values[2],
        "ev_model": data_values[3],
        "solar_features": data_values[4],
        "ev_features": data_values[5]
    }

    windows = select_evaluation_windows(
        data["simulation_data"]
    )

    candidates = generate_candidates()

    event_manager = pipeline.EventManager(
        pipeline.DATA_DIR
    )

    original_mutation = cfg.GA_MUTATION_PROBABILITY

    original_stagnation = getattr(
        cfg,
        "GA_STAGNATION_LIMIT",
        10
    )

    records = []

    print("\n" + "=" * 75)
    print("RANDOMISED GA HYPERPARAMETER SEARCH")
    print("=" * 75)

    print("Candidate configurations:", len(candidates))
    print("Evaluation windows:", len(windows))
    print("Hours per window:", EVALUATION_WINDOW_HOURS)
    print("GA forecast horizon:", cfg.FORECAST_HORIZON)
    print("Time budget:", TIME_BUDGET_SECONDS / 60, "minutes")

    try:
        for candidate_index, configuration in enumerate(
            candidates,
            start=1
        ):
            elapsed = time.perf_counter() - start_time
            remaining = TIME_BUDGET_SECONDS - elapsed

            if remaining <= STOP_RESERVE_SECONDS:
                print("\nTime budget reached. Stopping search.")
                break

            print(
                f"\nCandidate {candidate_index}/"
                f"{len(candidates)}"
            )

            print(
                f"Remaining time: {remaining / 60:.2f} minutes"
            )

            try:
                record = evaluate_candidate(
                    configuration=configuration,
                    windows=windows,
                    data=data,
                    event_manager=event_manager,
                    deadline=deadline
                )

                records.append(record)
                save_checkpoint(records)

            except TimeoutError as exc:
                print("\nCandidate stopped:", exc)
                print("Incomplete candidate excluded from ranking.")
                break

            except Exception as exc:
                print("\nCandidate failed:", exc)

                failed_record = {
                    **configuration,
                    "status": "failed",
                    "error": str(exc)
                }

                records.append(failed_record)
                save_checkpoint(records)

        return records

    finally:
        cfg.GA_MUTATION_PROBABILITY = original_mutation
        cfg.GA_STAGNATION_LIMIT = original_stagnation


# ============================================================
# Analyse completed candidates
# ============================================================

def analyse_results(records):
    results = pd.DataFrame(records)

    if results.empty:
        print("No candidates completed.")
        return None

    successful = results[
        results["status"] == "success"
    ].copy()

    if successful.empty:
        print("No successful candidates.")
        return None

    successful["feasible"] = (
        successful["constraint_violations"] == 0
    )

    feasible = successful[
        successful["feasible"]
    ].copy()

    if feasible.empty:
        print("No candidate completed without constraint violations.")
        ranking = successful.sort_values(
            [
                "constraint_violations",
                "total_operating_cost"
            ]
        )
    else:
        ranking = feasible.sort_values(
            [
                "total_operating_cost",
                "total_ev_unserved_kwh",
                "mean_ga_runtime_seconds"
            ]
        )

    ranking = ranking.reset_index(drop=True)
    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1)
    )

    ranking.to_csv(
        SUMMARY_FILE,
        index=False
    )

    best = ranking.iloc[0]

    recommended = {
        "candidate_id": best["candidate_id"],
        "population_size": int(best["population_size"]),
        "max_generations": int(best["max_generations"]),
        "mutation_probability": float(
            best["mutation_probability"]
        ),
        "stagnation_limit": int(best["stagnation_limit"]),
        "total_operating_cost": float(
            best["total_operating_cost"]
        ),
        "ev_fulfilment_percent": float(
            best["ev_fulfilment_percent"]
        ),
        "total_ev_unserved_kwh": float(
            best["total_ev_unserved_kwh"]
        ),
        "mean_ga_runtime_seconds": float(
            best["mean_ga_runtime_seconds"]
        ),
        "constraint_violations": int(
            best["constraint_violations"]
        )
    }

    with open(
        CONFIG_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            recommended,
            file,
            indent=4
        )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        file.write("GA RANDOM SEARCH RESULTS\n")
        file.write("=" * 75 + "\n\n")
        file.write(ranking.to_string(index=False))
        file.write("\n\nRecommended configuration:\n")
        file.write(json.dumps(recommended, indent=4))

    return ranking, recommended


# ============================================================
# Main
# ============================================================

def main():
    records = run_tuning()

    if not records:
        print("No completed experiments.")
        return

    analysis = analyse_results(records)

    if analysis is None:
        return

    ranking, recommended = analysis

    print("\n" + "=" * 75)
    print("TOP GA CONFIGURATIONS")
    print("=" * 75)

    display_columns = [
        "rank",
        "candidate_id",
        "population_size",
        "max_generations",
        "mutation_probability",
        "stagnation_limit",
        "total_operating_cost",
        "ev_fulfilment_percent",
        "total_ev_unserved_kwh",
        "mean_ga_runtime_seconds",
        "constraint_violations"
    ]

    print(
        ranking[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nRecommended configuration:")

    print(
        json.dumps(
            recommended,
            indent=4
        )
    )

    print("\nResults directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()