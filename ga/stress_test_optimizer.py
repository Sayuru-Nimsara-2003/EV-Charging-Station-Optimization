import os
import atexit
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import main as pipeline
from ga import generate_stress_dataset as stress_gen

from config import system_config as cfg
from ga.chromosome import (
    create_initial_population,
    decode_chromosome,
)
from ga.fitness import evaluate_chromosome
from ga.operators import (
    tournament_selection,
    crossover,
    mutate,
)


# ============================================================
# Configuration aligned with system_config.py
# ============================================================

BEST_POPULATION_SIZE = cfg.GA_POPULATION_SIZE
BEST_MAX_GENERATIONS = cfg.GA_MAX_GENERATIONS
BEST_CROSSOVER_PROBABILITY = cfg.GA_CROSSOVER_PROBABILITY
BEST_MUTATION_PROBABILITY = cfg.GA_MUTATION_PROBABILITY
BEST_STAGNATION_LIMIT = cfg.GA_STAGNATION_LIMIT

# 24-hour window captures full off-peak pre-charging, long 6-12h outages, and evening peak TOU
TEST_WINDOW_HOURS = 24
PRE_EVENT_LEAD_HOURS = 8
MIN_WINDOW_GAP_HOURS = 12

PLANNING_HORIZON_HOURS = cfg.FORECAST_HORIZON
RANDOM_WINDOWS = 2
TEST_SEED = cfg.RANDOM_SEED

AVAILABILITY_COLUMNS = [
    "grid",
    "pv_system",
    "battery",
    "generator",
    "dc_charger_1",
    "ac_charger_1",
    "ac_charger_2",
    "ac_charger_3",
    "ac_charger_4",
]

AVAILABILITY_DATA_COLUMNS = {
    "grid": "grid_available",
    "pv_system": "pv_system_available",
    "battery": "battery_available",
    "generator": "generator_available",
    "dc_charger_1": "dc_charger_1_available",
    "ac_charger_1": "ac_charger_1_available",
    "ac_charger_2": "ac_charger_2_available",
    "ac_charger_3": "ac_charger_3_available",
    "ac_charger_4": "ac_charger_4_available",
}

CHARGER_DATA_COLUMNS = {
    "dc_charger_1": "dc_charger_1_available",
    "ac_charger_1": "ac_charger_1_available",
    "ac_charger_2": "ac_charger_2_available",
    "ac_charger_3": "ac_charger_3_available",
    "ac_charger_4": "ac_charger_4_available",
}


# ============================================================
# Parallel worker pool helpers
# ============================================================

_POOL = None
_POOL_WORKERS = None


def _eval_chromosome_worker(args):
    """Top-level picklable worker function for parallel fitness evaluation."""
    chromosome, scenarios, initial_battery_energy = args

    return evaluate_chromosome(
        chromosome=chromosome,
        scenarios=scenarios,
        initial_battery_energy=initial_battery_energy,
        return_details=False,
    )


def _get_executor(num_workers):
    """Returns a persistent ProcessPoolExecutor reused across test windows."""
    global _POOL, _POOL_WORKERS

    if _POOL is None or _POOL_WORKERS != num_workers:
        if _POOL is not None:
            _POOL.shutdown(wait=False)

        _POOL = ProcessPoolExecutor(max_workers=num_workers)
        _POOL_WORKERS = num_workers
        atexit.register(_POOL.shutdown, wait=False)

    return _POOL


# ============================================================
# Population evaluation
# ============================================================

def evaluate_population(
    population,
    scenarios,
    initial_battery_energy=None,
    executor=None,
):
    if len(population) == 0:
        return np.asarray([], dtype=float), []

    if executor is not None and len(population) > 1:
        tasks = [
            (chromosome, scenarios, initial_battery_energy)
            for chromosome in population
        ]

        evaluations = list(
            executor.map(_eval_chromosome_worker, tasks)
        )

    else:
        evaluations = [
            evaluate_chromosome(
                chromosome=chromosome,
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                return_details=False,
            )
            for chromosome in population
        ]

    fitness_values = np.asarray(
        [result["fitness"] for result in evaluations],
        dtype=float,
    )

    if not np.all(np.isfinite(fitness_values)):
        raise ValueError(
            "Population evaluation produced non-finite fitness values."
        )

    return fitness_values, evaluations


# ============================================================
# Main genetic algorithm
# ============================================================

def optimize_dispatch(
    scenarios,
    population_size=None,
    max_generations=None,
    initial_battery_energy=None,
    random_seed=None,
    verbose=True,
    horizon_hours=None,
):
    if scenarios is None or len(scenarios) == 0:
        raise ValueError("At least one scenario is required.")

    if population_size is None:
        population_size = BEST_POPULATION_SIZE

    if max_generations is None:
        max_generations = BEST_MAX_GENERATIONS

    if random_seed is None:
        random_seed = cfg.RANDOM_SEED

    if (
        not isinstance(population_size, (int, np.integer))
        or population_size < 2
    ):
        raise ValueError("Population size must be an integer of at least 2.")

    if (
        not isinstance(max_generations, (int, np.integer))
        or max_generations < 1
    ):
        raise ValueError("Maximum generations must be a positive integer.")

    if (
        not isinstance(random_seed, (int, np.integer))
        or random_seed < 0
    ):
        raise ValueError("Random seed must be a non-negative integer.")

    scenario_lengths = [
        len(scenario)
        for scenario in scenarios
    ]

    if (
        not scenario_lengths
        or any(length < 1 for length in scenario_lengths)
    ):
        raise ValueError("Scenarios must contain at least one interval.")

    if len(set(scenario_lengths)) != 1:
        raise ValueError(
            "All scenarios must have the same number of intervals."
        )

    scenario_horizon = scenario_lengths[0]

    if horizon_hours is None:
        horizon_hours = scenario_horizon

    if (
        not isinstance(horizon_hours, (int, np.integer))
        or horizon_hours < 1
    ):
        raise ValueError("Planning horizon must be a positive integer.")

    if horizon_hours != scenario_horizon:
        raise ValueError(
            f"Planning horizon ({horizon_hours}) does not match "
            f"scenario length ({scenario_horizon})."
        )

    elitism_count = cfg.GA_ELITISM_COUNT
    stagnation_limit = BEST_STAGNATION_LIMIT

    cfg.GA_CROSSOVER_PROBABILITY = BEST_CROSSOVER_PROBABILITY
    cfg.GA_MUTATION_PROBABILITY = BEST_MUTATION_PROBABILITY

    if not 1 <= elitism_count < population_size:
        raise ValueError(
            "Elitism count must be at least 1 and smaller "
            "than the population size."
        )

    rng = np.random.default_rng(random_seed)

    if initial_battery_energy is None:
        initial_battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    if not np.isfinite(initial_battery_energy):
        raise ValueError("Initial battery energy must be finite.")

    if not (
        cfg.BATTERY_MIN_ENERGY_KWH
        <= initial_battery_energy
        <= cfg.BATTERY_MAX_ENERGY_KWH
    ):
        raise ValueError("Initial battery energy is outside battery limits.")

    nominal_scenario = scenarios[0]

    population = create_initial_population(
        population_size=population_size,
        forecast=nominal_scenario,
        initial_battery_energy_kwh=initial_battery_energy,
        availability=nominal_scenario,
        rng=rng,
        horizon_hours=horizon_hours,
    )

    expected_shape = (
        population_size,
        horizon_hours * cfg.GA_GENES_PER_HOUR,
    )

    if population.shape != expected_shape:
        raise ValueError(
            f"Initial population shape {population.shape} "
            f"does not match expected shape {expected_shape}."
        )

    num_workers = min(
        max(1, (os.cpu_count() or 4) - 1),
        population_size,
    )

    executor = _get_executor(num_workers) if num_workers > 1 else None

    best_chromosome = None
    best_fitness = float("inf")
    best_evaluation = None

    generations_without_improvement = 0
    history = []

    fitness_values = None
    evaluations = None

    for generation in range(max_generations):

        if generation == 0:
            fitness_values, evaluations = evaluate_population(
                population=population,
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                executor=executor,
            )

        else:
            child_fitness, child_evaluations = evaluate_population(
                population=population[elitism_count:],
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                executor=executor,
            )

            fitness_values = np.concatenate([
                fitness_values[:elitism_count],
                child_fitness,
            ])

            evaluations = (
                evaluations[:elitism_count] + child_evaluations
            )

        generation_best_index = int(np.argmin(fitness_values))

        generation_best_fitness = float(
            fitness_values[generation_best_index]
        )

        generation_mean_fitness = float(np.mean(fitness_values))

        generation_best_chromosome = (
            population[generation_best_index].copy()
        )

        generation_best_evaluation = evaluations[
            generation_best_index
        ]

        improved = generation_best_fitness < best_fitness

        if improved:
            best_fitness = generation_best_fitness
            best_chromosome = generation_best_chromosome.copy()
            best_evaluation = generation_best_evaluation
            generations_without_improvement = 0

        else:
            generations_without_improvement += 1

        history.append({"generation": generation + 1,
        "best_fitness": generation_best_fitness,
        "mean_fitness": generation_mean_fitness,
        "global_best_fitness": best_fitness,
        })



        if verbose and (
            generation == 0
            or (generation + 1) % 5 == 0
            or improved
        ):
            print(
                f"Generation {generation + 1:3d} | "
                f"Best: {generation_best_fitness:,.2f} | "
                f"Mean: {generation_mean_fitness:,.2f} | "
                f"Global best: {best_fitness:,.2f}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------
        if generations_without_improvement >= stagnation_limit:
            if verbose:
                print(
                    "\nEarly stopping: no improvement for "
                    f"{stagnation_limit} generations."
                )
            break

        if generation == max_generations - 1:
            break

        # ----------------------------------------------------
        # Elitism
        # ----------------------------------------------------
        elite_indices = np.argsort(fitness_values)[:elitism_count]

        new_population = [
            population[index].copy()
            for index in elite_indices
        ]

        elite_fitness = fitness_values[elite_indices]

        elite_evaluations = [
            evaluations[index]
            for index in elite_indices
        ]

        # ----------------------------------------------------
        # Generate offspring
        # ----------------------------------------------------
        while len(new_population) < population_size:
            parent1 = tournament_selection(
                population,
                fitness_values,
                rng,
            )

            parent2 = tournament_selection(
                population,
                fitness_values,
                rng,
            )

            child1, child2 = crossover(
                parent1,
                parent2,
                rng,
                availability=nominal_scenario,
            )

            child1 = mutate(
                child1,
                rng,
                availability=nominal_scenario,
            )

            new_population.append(child1)

            if len(new_population) < population_size:
                child2 = mutate(
                    child2,
                    rng,
                    availability=nominal_scenario,
                )

                new_population.append(child2)

        population = np.asarray(new_population, dtype=float)

        fitness_values = elite_fitness
        evaluations = elite_evaluations

    # ========================================================
    # Final result
    # ========================================================
    if best_chromosome is None or best_evaluation is None:
        raise RuntimeError("GA did not produce a valid solution.")

    best_dispatch = decode_chromosome(
        best_chromosome,
        availability=nominal_scenario,
    )

    if verbose:
        print("\n" + "=" * 70)
        print("GENETIC ALGORITHM COMPLETED")
        print("=" * 70)
        print("Configuration: system_config.py")
        print("Population size:", population_size)
        print("Maximum generations:", max_generations)
        print("Crossover probability:", BEST_CROSSOVER_PROBABILITY)
        print("Mutation probability:", BEST_MUTATION_PROBABILITY)
        print("Stagnation limit:", stagnation_limit)
        print("Planning horizon:", f"{horizon_hours} hour(s)")
        print("Best fitness:", f"{best_fitness:,.2f}")
        print("Generations completed:", len(history))

        print(
            "Weighted operating cost:",
            f"{best_evaluation['weighted_operating_cost']:,.2f}",
        )

        print(
            "Weighted unserved EV energy:",
            f"{best_evaluation['weighted_unserved_ev_kwh']:.2f} kWh",
        )

    return {
        "best_chromosome": best_chromosome,
        "best_dispatch": best_dispatch,
        "best_fitness": best_fitness,
        "best_evaluation": best_evaluation,
        "history": history,
        "generations_completed": len(history),
        "horizon_hours": horizon_hours,
        "configuration": {
            "candidate_id": "system_config",
            "population_size": population_size,
            "max_generations": max_generations,
            "crossover_probability": BEST_CROSSOVER_PROBABILITY,
            "mutation_probability": BEST_MUTATION_PROBABILITY,
            "stagnation_limit": stagnation_limit,
        },
    }


# ============================================================
# Event normalization helper
# ============================================================

def normalize_failure_events(events):
    """
    Ensure failure event records include start_time, end_time, and outage_class.
    Handles both interval-level event logs and summary event tables.
    """
    base_required = {
        "event_id",
        "component",
        "event_type",
        "start_time",
        "announced",
    }

    missing_base = base_required - set(events.columns)

    if missing_base:
        raise ValueError(
            f"Missing required event columns: {sorted(missing_base)}"
        )

    df = events[events["event_type"] == "failure"].copy()

    if df.empty:
        raise ValueError("Failure-event data is empty.")

    df["start_time"] = pd.to_datetime(df["start_time"], errors="raise")

    if "end_time" in df.columns:
        df["end_time"] = pd.to_datetime(df["end_time"], errors="raise")

    else:
        agg_dict = {
            "component": ("component", "first"),
            "event_type": ("event_type", "first"),
            "start_time": ("start_time", "min"),
            "end_time": (
                "start_time",
                lambda s: s.max() + pd.Timedelta(hours=1),
            ),
            "announced": ("announced", "max"),
        }

        if "outage_class" in df.columns:
            agg_dict["outage_class"] = ("outage_class", "first")

        df = df.groupby("event_id", as_index=False).agg(**agg_dict)

    if "outage_class" not in df.columns:
        df["outage_class"] = df["component"].apply(
            lambda c: "charger" if "charger" in str(c) else "critical"
        )

    return df


# ============================================================
# Scenario selection (24-hour full-day windows)
# ============================================================

def select_test_windows(simulation_data, events):
    data = simulation_data.reset_index(drop=True)
    timestamps = pd.to_datetime(data["timestamp"])

    max_start = len(data) - TEST_WINDOW_HOURS

    if max_start < 0:
        raise ValueError(
            f"Simulation dataset ({len(data)} hrs) is shorter than "
            f"{TEST_WINDOW_HOURS} hours."
        )

    windows = {}

    def add_window(start_index, label):
        start_index = int(np.clip(start_index, 0, max_start))

        # Merge into an existing 24-hour window if start indices are close
        # so compound events in the same day are evaluated together
        for existing_start in list(windows.keys()):
            if abs(existing_start - start_index) < MIN_WINDOW_GAP_HOURS:
                if label not in windows[existing_start]["labels"]:
                    windows[existing_start]["labels"].append(label)
                return

        start_time = timestamps.iloc[start_index]

        if start_index not in windows:
            windows[start_index] = {
                "start_index": start_index,
                "start_time": start_time,
                "labels": [],
            }

        if label not in windows[start_index]["labels"]:
            windows[start_index]["labels"].append(label)

    # Every recorded failure event, anchored 8 hours before onset
    # to capture pre-charging, long 6-12h outages, and recovery
    for _, event in events.iterrows():
        matching = np.flatnonzero(
            timestamps >= event["start_time"]
        )

        if len(matching) == 0:
            continue

        event_index = int(matching[0])
        announced = int(event["announced"]) == 1
        component = str(event["component"])

        label = (
            f"{'announced' if announced else 'unannounced'}_"
            f"{component}"
        )

        add_window(event_index - PRE_EVENT_LEAD_HOURS, label)

    # Highest EV demand over a full 24-hour period.
    ev_rolling = (
        data["ev_demand_kwh"]
        .rolling(TEST_WINDOW_HOURS)
        .sum()
    )

    high_demand_index = int(
        ev_rolling.idxmax() - TEST_WINDOW_HOURS + 1
    )

    add_window(high_demand_index, "high_ev_demand_24h")

    # Lowest solar generation over a full 24-hour period.
    solar_rolling = (
        data["solar_generation_kwh"]
        .rolling(TEST_WINDOW_HOURS)
        .sum()
    )

    low_solar_index = int(
        solar_rolling.idxmin() - TEST_WINDOW_HOURS + 1
    )

    add_window(low_solar_index, "low_solar_generation_24h")

    # Find normal operation periods without failures (if any exist).
    availability_columns = list(
        AVAILABILITY_DATA_COLUMNS.values()
    )

    normal_candidates = []

    for index in range(max_start + 1):
        window = data.iloc[
            index:index + TEST_WINDOW_HOURS
        ]

        no_component_failures = (
            window[availability_columns].to_numpy() == 1
        ).all()

        window_start = timestamps.iloc[index]
        window_end = window_start + pd.Timedelta(
            hours=TEST_WINDOW_HOURS
        )

        event_overlap = events[
            (events["start_time"] < window_end)
            & (events["end_time"] > window_start)
        ]

        if no_component_failures and event_overlap.empty:
            normal_candidates.append(index)

    if normal_candidates:
        normal_index = normal_candidates[
            len(normal_candidates) // 2
        ]

        add_window(normal_index, "normal_operation_24h")

    # Reproducible random 24-hour samples.
    rng = np.random.default_rng(TEST_SEED)

    available_indices = [
        index
        for index in range(max_start + 1)
        if all(
            abs(index - existing) >= MIN_WINDOW_GAP_HOURS
            for existing in windows
        )
    ]

    if available_indices:
        random_count = min(
            RANDOM_WINDOWS,
            len(available_indices),
        )

        selected = rng.choice(
            available_indices,
            size=random_count,
            replace=False,
        )

        for index in selected:
            add_window(index, "random_sample_24h")

    selected_windows = sorted(
        windows.values(),
        key=lambda item: item["start_index"],
    )

    print("\n" + "=" * 70)
    print(f"SCENARIO TEST WINDOWS ({TEST_WINDOW_HOURS}-HOUR FULL DAY)")
    print("=" * 70)

    for number, window in enumerate(selected_windows, start=1):
        end_time = window["start_time"] + pd.Timedelta(hours=TEST_WINDOW_HOURS)

        print(
            f"{number:02d}. {window['start_time']} -> {end_time} | "
            f"{', '.join(window['labels'])}"
        )

    print("\nTotal independent 24h windows:", len(selected_windows))

    return selected_windows

# ============================================================
# Charger availability metrics
# ============================================================

def calculate_charger_availability(window_data):
    metrics = {}

    for charger, column in CHARGER_DATA_COLUMNS.items():
        availability_values = window_data[column].astype(int)
        available_hours = int(availability_values.sum())
        unavailable_hours = len(window_data) - available_hours

        metrics[f"{charger}_available_hours"] = available_hours
        metrics[f"{charger}_unavailable_hours"] = unavailable_hours
        metrics[f"{charger}_availability_percent"] = (
            available_hours / len(window_data) * 100
        )

    availability_matrix = window_data[
        list(CHARGER_DATA_COLUMNS.values())
    ].to_numpy(dtype=int)

    metrics["total_available_charger_hours"] = int(
        availability_matrix.sum()
    )
    metrics["mean_available_chargers"] = float(
        availability_matrix.sum(axis=1).mean()
    )
    metrics["all_chargers_available_hours"] = int(
        (availability_matrix == 1).all(axis=1).sum()
    )
    metrics["no_chargers_available_hours"] = int(
        (availability_matrix == 0).all(axis=1).sum()
    )

    return metrics


# ============================================================
# Forecast component availability
# ============================================================

def create_test_availability(
    current_row,
    current_timestamp,
    future_timestamps,
    events,
):
    availability = pd.DataFrame(
        1,
        index=future_timestamps,
        columns=AVAILABILITY_COLUMNS,
        dtype=int,
    )

    for component, data_column in AVAILABILITY_DATA_COLUMNS.items():
        current_value = int(current_row[data_column])

        if current_value not in (0, 1):
            raise ValueError(
                f"Invalid availability value for {data_column}."
            )

        availability[component] = current_value

    horizon_end = (
        future_timestamps[-1] + pd.Timedelta(hours=1)
    )

    announced_events = events[
        (events["announced"] == 1)
        & (events["start_time"] < horizon_end)
        & (events["end_time"] > current_timestamp)
    ]

    for _, event in announced_events.iterrows():
        component = str(event["component"])

        if component not in availability.columns:
            raise ValueError(
                f"Unknown event component: {component}"
            )

        outage_start = max(
            event["start_time"],
            current_timestamp,
        )
        outage_end = event["end_time"]

        outage_mask = (
            (availability.index >= outage_start)
            & (availability.index < outage_end)
        )

        availability.loc[outage_mask, component] = 0

    return availability


# ============================================================
# Battery state update
# ============================================================

def update_estimated_battery_energy(
    battery_energy,
    dispatch_row,
):
    charge_efficiency = cfg.BATTERY_CHARGE_EFFICIENCY
    discharge_efficiency = cfg.BATTERY_DISCHARGE_EFFICIENCY
    time_step = cfg.TIME_STEP_HOURS

    charge = float(dispatch_row["battery_charge_kw"])
    discharge = float(dispatch_row["battery_discharge_kw"])

    battery_energy += (
        charge * charge_efficiency
        - discharge / discharge_efficiency
    ) * time_step

    return float(
        np.clip(
            battery_energy,
            cfg.BATTERY_MIN_ENERGY_KWH,
            cfg.BATTERY_MAX_ENERGY_KWH,
        )
    )


# ============================================================
# Scenario testing
# ============================================================

def run_monthly_scenario_tests():
    print("\n" + "=" * 70)
    print("STEP 1: GENERATING RIGOROUS STRESS-TEST DATASET")
    print("=" * 70)

    stress_gen.main()

    print("\n" + "=" * 70)
    print("STEP 2: GA FULL-DAY STRESS TESTING (system_config.py PARAMETERS)")
    print("=" * 70)

    # --------------------------------------------------------
    # Load historical data (for forecasting lookback) & stress data
    # --------------------------------------------------------
    historical_data = pipeline.load_dataset(
        pipeline.HISTORICAL_FILE
    )

    stress_dir = Path(stress_gen.OUTPUT_DIR)
    stress_sim_file = stress_dir / "simulation_hourly.csv"
    events_file = stress_dir / "simulation_events.csv"

    if not stress_sim_file.exists():
        raise FileNotFoundError(stress_sim_file)

    if not events_file.exists():
        raise FileNotFoundError(events_file)

    simulation_data = pipeline.load_dataset(stress_sim_file)
    raw_events = pd.read_csv(events_file)
    events = normalize_failure_events(raw_events)

    if simulation_data.empty or events.empty:
        raise ValueError(
            "Stress simulation data or failure-event data is empty."
        )

    for column in AVAILABILITY_DATA_COLUMNS.values():
        if column not in simulation_data.columns:
            raise ValueError(
                f"Missing simulation availability column: {column}"
            )

    # --------------------------------------------------------
    # Validate simulation timeline
    # --------------------------------------------------------
    simulation_data = simulation_data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    timestamps = pd.to_datetime(
        simulation_data["timestamp"]
    )

    if timestamps.duplicated().any():
        raise ValueError(
            "Simulation dataset contains duplicate timestamps."
        )

    if not timestamps.diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Simulation dataset must contain continuous hourly intervals."
        )

    events = events.sort_values(
        "start_time"
    ).reset_index(drop=True)

    invalid_events = events[
        events["end_time"] <= events["start_time"]
    ]

    if not invalid_events.empty:
        raise ValueError(
            "One or more failure events have invalid time intervals."
        )

    for column in CHARGER_DATA_COLUMNS.values():
        values = simulation_data[column].dropna().unique()

        if not set(values).issubset({0, 1}):
            raise ValueError(
                f"Invalid availability values in {column}: {values}"
            )

        if simulation_data[column].isna().any():
            raise ValueError(
                f"Missing availability values in {column}."
            )

    # --------------------------------------------------------
    # Load forecasting models
    # --------------------------------------------------------
    (
        solar_model,
        ev_model,
        solar_features,
        ev_features,
    ) = pipeline.load_forecasting_artifacts()

    print("\nForecasting models loaded.")
    print("Solar features:", len(solar_features))
    print("EV features:", len(ev_features))

    # --------------------------------------------------------
    # Select 24-hour test windows
    # --------------------------------------------------------
    windows = select_test_windows(
        simulation_data,
        events,
    )

    output_directory = (
        Path(cfg.RESULTS_DIR) / "optimizer_stress_tests_24h"
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    optimisation_records = []
    convergence_records = []
    window_charger_records = []

    total_ga_runs = len(windows) * TEST_WINDOW_HOURS
    completed_ga_runs = 0
    total_runtime = 0.0

    # --------------------------------------------------------
    # Independently test each 24-hour window
    # --------------------------------------------------------
    for window_number, window in enumerate(windows, start=1):
        start_index = window["start_index"]

        window_data = simulation_data.iloc[
            start_index:start_index + TEST_WINDOW_HOURS
        ].reset_index(drop=True)

        window_start = pd.Timestamp(
            window["start_time"]
        )
        window_end = window_start + pd.Timedelta(
            hours=TEST_WINDOW_HOURS
        )

        print("\n" + "=" * 70)
        print(
            f"WINDOW {window_number}/{len(windows)} (24-HOUR STRESS RUN)"
        )
        print("=" * 70)
        print("Start:", window_start)
        print("End:", window_end)
        print("Scenario:", ", ".join(window["labels"]))

        charger_window_metrics = calculate_charger_availability(
            window_data
        )

        window_charger_records.append({
            "window": window_number,
            "window_start": window_start,
            "window_end": window_end,
            "scenario": ", ".join(window["labels"]),
            **charger_window_metrics,
        })

        print("\nCharger availability:")

        for charger in CHARGER_DATA_COLUMNS:
            print(
                f"{charger}: "
                f"{charger_window_metrics[f'{charger}_available_hours']}/"
                f"{TEST_WINDOW_HOURS} hours available "
                f"("
                f"{charger_window_metrics[f'{charger}_availability_percent']:.1f}%"
                f")"
            )

        print(
            "Mean available chargers:",
            f"{charger_window_metrics['mean_available_chargers']:.2f}",
        )

        battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

        history = pd.concat(
            [
                historical_data,
                simulation_data.iloc[:start_index],
            ],
            ignore_index=True,
        )

        history = history.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if len(history) < 168:
            raise ValueError(
                f"Insufficient forecasting history before {window_start}."
            )

        for hour_index, current_row in window_data.iterrows():
            completed_ga_runs += 1

            current_timestamp = pd.Timestamp(
                current_row["timestamp"]
            )

            print("\n" + "-" * 60)
            print(
                f"Window {window_number} | "
                f"Hour {hour_index + 1}/{TEST_WINDOW_HOURS}"
            )
            print("Timestamp:", current_timestamp)
            print(
                "Battery energy:",
                f"{battery_energy:.2f} kWh",
            )
            print(
                "Overall progress:",
                f"{completed_ga_runs}/{total_ga_runs}",
            )

            # ------------------------------------------------
            # Generate rolling 24-hour ML forecast
            # ------------------------------------------------
            forecast, future_timestamps = (
                pipeline.generate_rolling_forecast(
                    history=history,
                    current_timestamp=current_timestamp,
                    solar_model=solar_model,
                    ev_model=ev_model,
                    solar_features=solar_features,
                    ev_features=ev_features,
                )
            )

            if not isinstance(forecast, pd.DataFrame):
                raise TypeError(
                    "Rolling forecast did not return a DataFrame."
                )

            if len(forecast) != PLANNING_HORIZON_HOURS:
                raise ValueError(
                    f"Expected {PLANNING_HORIZON_HOURS} forecast rows, "
                    f"received {len(forecast)}."
                )

            if len(future_timestamps) != PLANNING_HORIZON_HOURS:
                raise ValueError(
                    "Forecast timestamp horizon is incorrect."
                )

            if forecast.isna().any().any():
                raise ValueError(
                    "Forecast contains missing values."
                )

            # ------------------------------------------------
            # Build component availability horizon
            # ------------------------------------------------
            component_availability = create_test_availability(
                current_row=current_row,
                current_timestamp=current_timestamp,
                future_timestamps=future_timestamps,
                events=events,
            )

            # ------------------------------------------------
            # Generate optimisation scenarios
            # ------------------------------------------------
            scenarios = pipeline.generate_rolling_scenarios(
                forecast=forecast,
                simulation_data=simulation_data,
                future_timestamps=future_timestamps,
                component_availability=component_availability,
            )

            if not scenarios:
                raise ValueError(
                    "Forecast scenario generation returned no scenarios."
                )

            # ------------------------------------------------
            # Run GA optimiser
            # ------------------------------------------------
            ga_start = time.perf_counter()

            result = optimize_dispatch(
                scenarios=scenarios,
                population_size=BEST_POPULATION_SIZE,
                max_generations=BEST_MAX_GENERATIONS,
                initial_battery_energy=battery_energy,
                random_seed=TEST_SEED + completed_ga_runs,
                verbose=False,
                horizon_hours=PLANNING_HORIZON_HOURS,
            )

            ga_runtime = time.perf_counter() - ga_start
            total_runtime += ga_runtime

            dispatch = result["best_dispatch"]

            if len(dispatch) != PLANNING_HORIZON_HOURS:
                raise ValueError(
                    "Optimiser returned an unexpected dispatch horizon."
                )

            # ------------------------------------------------
            # Extract first-hour action
            # ------------------------------------------------
            first_dispatch = dispatch.iloc[0]

            next_battery_energy = update_estimated_battery_energy(
                battery_energy,
                first_dispatch,
            )

            evaluation = result["best_evaluation"]

            charger_hour_availability = {
                f"{charger}_available": int(current_row[column])
                for charger, column in CHARGER_DATA_COLUMNS.items()
            }

            available_charger_count = sum(
                charger_hour_availability[
                    f"{charger}_available"
                ]
                for charger in CHARGER_DATA_COLUMNS
            )

            record = {
                "window": window_number,
                "window_start": window_start,
                "timestamp": current_timestamp,
                "scenario": ", ".join(window["labels"]),
                "battery_energy_before_kwh": battery_energy,
                "battery_energy_after_estimated_dispatch_kwh": (
                    next_battery_energy
                ),
                "best_fitness": result["best_fitness"],
                "weighted_operating_cost": evaluation.get(
                    "weighted_operating_cost",
                    np.nan,
                ),
                "weighted_unserved_ev_kwh": evaluation.get(
                    "weighted_unserved_ev_kwh",
                    np.nan,
                ),
                "generations_completed": (
                    result["generations_completed"]
                ),
                "ga_runtime_seconds": ga_runtime,
                "grid_import_kw": first_dispatch["grid_import_kw"],
                "battery_charge_kw": first_dispatch["battery_charge_kw"],
                "battery_discharge_kw": first_dispatch["battery_discharge_kw"],
                "generator_output_kw": first_dispatch["generator_output_kw"],
                "generator_on": first_dispatch["generator_on"],
                "ev_charging_power_kw": first_dispatch["ev_charging_power_kw"],
                **charger_hour_availability,
                "available_charger_count": available_charger_count,
                **charger_window_metrics,
            }

            optimisation_records.append(record)

            # ------------------------------------------------
            # Record convergence
            # ------------------------------------------------
            for convergence in result["history"]:
                convergence_records.append({
                    "window": window_number,
                    "timestamp": current_timestamp,
                    "scenario": ", ".join(window["labels"]),
                    **convergence,
                })

            print(
                "Best fitness:",
                f"{result['best_fitness']:,.2f}",
            )
            print(
                "Weighted operating cost:",
                f"{record['weighted_operating_cost']:,.2f}",
            )
            print(
                "Weighted unserved EV:",
                f"{record['weighted_unserved_ev_kwh']:.2f} kWh",
            )
            print(
                "Available chargers:",
                f"{available_charger_count}/5",
            )
            print(
                "GA runtime:",
                f"{ga_runtime:.2f} seconds",
            )

            battery_energy = next_battery_energy

            updated_history = pipeline.append_observation_to_history(
                history,
                current_row,
            )

            if updated_history is not None:
                history = updated_history

    # ========================================================
    # Save optimisation results
    # ========================================================
    optimisation_df = pd.DataFrame(
        optimisation_records
    )
    convergence_df = pd.DataFrame(
        convergence_records
    )
    charger_window_df = pd.DataFrame(
        window_charger_records
    )

    optimisation_path = (
        output_directory / "optimisation_results.csv"
    )
    convergence_path = (
        output_directory / "convergence_history.csv"
    )
    charger_window_path = (
        output_directory / "charger_availability.csv"
    )

    optimisation_df.to_csv(
        optimisation_path,
        index=False,
    )
    convergence_df.to_csv(
        convergence_path,
        index=False,
    )
    charger_window_df.to_csv(
        charger_window_path,
        index=False,
    )

    # ========================================================
    # Scenario-level summary
    # ========================================================
    summary_df = (
        optimisation_df
        .groupby("scenario", as_index=False)
        .agg(
            optimisation_runs=("timestamp", "count"),
            mean_fitness=("best_fitness", "mean"),
            mean_operating_cost=("weighted_operating_cost", "mean"),
            mean_unserved_ev_kwh=("weighted_unserved_ev_kwh", "mean"),
            mean_ga_runtime_seconds=("ga_runtime_seconds", "mean"),
            total_ga_runtime_seconds=("ga_runtime_seconds", "sum"),
        )
    )

    charger_summary = (
        charger_window_df
        .groupby("scenario", as_index=False)
        .agg(
            **{
                f"mean_{charger}_availability_percent": (
                    f"{charger}_availability_percent",
                    "mean",
                )
                for charger in CHARGER_DATA_COLUMNS
            },
            mean_available_chargers=(
                "mean_available_chargers",
                "mean",
            ),
            mean_all_chargers_available_hours=(
                "all_chargers_available_hours",
                "mean",
            ),
            mean_no_chargers_available_hours=(
                "no_chargers_available_hours",
                "mean",
            ),
        )
    )

    summary_df = summary_df.merge(
        charger_summary,
        on="scenario",
        how="left",
    )

    summary_path = (
        output_directory / "monthly_scenario_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # ========================================================
    # Final report
    # ========================================================
    report = {
        "configuration": {
            "candidate_id": "system_config",
            "random_seed": TEST_SEED,
            "population_size": BEST_POPULATION_SIZE,
            "max_generations": BEST_MAX_GENERATIONS,
            "crossover_probability": BEST_CROSSOVER_PROBABILITY,
            "mutation_probability": BEST_MUTATION_PROBABILITY,
            "stagnation_limit": BEST_STAGNATION_LIMIT,
        },
        "test_settings": {
            "dataset_intervals": len(simulation_data),
            "independent_windows": len(windows),
            "hours_per_window": TEST_WINDOW_HOURS,
            "planning_horizon_hours": PLANNING_HORIZON_HOURS,
            "optimisations_per_window": TEST_WINDOW_HOURS,
            "total_optimisations": len(optimisation_df),
        },
        "performance": {
            "total_ga_runtime_seconds": total_runtime,
            "mean_ga_runtime_seconds": float(
                optimisation_df["ga_runtime_seconds"].mean()
            ),
            "sum_of_weighted_unserved_ev_kwh": float(
                optimisation_df["weighted_unserved_ev_kwh"].sum()
            ),
        },
        "charger_availability": {
            charger: {
                "total_available_hours": int(
                    simulation_data[column].sum()
                ),
                "total_unavailable_hours": int(
                    len(simulation_data)
                    - simulation_data[column].sum()
                ),
                "availability_percent": float(
                    simulation_data[column].mean() * 100
                ),
            }
            for charger, column in CHARGER_DATA_COLUMNS.items()
        },
        "output_directory": str(output_directory),
    }

    report_path = (
        output_directory / "monthly_test_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str,
        )

    # ========================================================
    # Final console summary
    # ========================================================
    print("\n" + "=" * 70)
    print("24-HOUR STRESS SCENARIO TESTING COMPLETED")
    print("=" * 70)
    print("Independent 24h windows:", len(windows))
    print("Optimisation runs:", len(optimisation_df))
    print("Total GA runtime:", f"{total_runtime:.2f} seconds")
    print(
        "Average GA runtime:",
        f"{optimisation_df['ga_runtime_seconds'].mean():.2f} seconds",
    )
    print("Results:", optimisation_path)
    print("Convergence:", convergence_path)
    print("Charger availability:", charger_window_path)
    print("Scenario summary:", summary_path)
    print("Report:", report_path)
    print("\nScenario summary:")
    print(summary_df.to_string(index=False))
    print("\nCharger availability across selected windows:")
    print(charger_window_df.to_string(index=False))

    return optimisation_df, summary_df


if __name__ == "__main__":
    run_monthly_scenario_tests()