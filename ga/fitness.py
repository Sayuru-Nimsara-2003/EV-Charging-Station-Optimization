
import numpy as np
import pandas as pd

from config import system_config as cfg
from ga.chromosome import decode_chromosome
from simulation.energy_simulator import (
    simulate_schedule,
    calculate_simulation_metrics
)


# ============================================================
# Scenario configuration
# ============================================================

SCENARIO_FACTORS = [
    (1.0, 1.0),   # Nominal forecast
    (0.8, 1.2),   # Low solar, high EV demand
    (1.2, 0.8),   # High solar, low EV demand
    (0.8, 1.0),   # Low solar, nominal EV demand
    (1.0, 1.2)    # Nominal solar, high EV demand
]

SCENARIO_WEIGHTS = np.full(
    len(SCENARIO_FACTORS),
    1.0 / len(SCENARIO_FACTORS)
)


# ============================================================
# Forecast scenario generation
# ============================================================

def create_forecast_scenarios(
    forecast,
    tariff_periods,
    grid_availability=None
):
    """
    Generate five operating scenarios from the ML forecast.

    Parameters
    ----------
    forecast : pd.DataFrame
        Output of forecast_next_24_hours().

    tariff_periods : list or array
        Tariff period for each forecast interval.

    grid_availability : list or array, optional
        Grid availability for each interval.
        Defaults to grid available for all intervals.

    Returns
    -------
    list
        Five scenario DataFrames compatible with the
        physical energy simulator.
    """

    required_columns = [
        "timestamp",
        "solar_generation_forecast_kwh",
        "ev_demand_forecast_kwh"
    ]

    missing = [
        col for col in required_columns
        if col not in forecast.columns
    ]

    if missing:
        raise ValueError(
            f"Forecast is missing required columns: {missing}"
        )

    forecast = forecast.reset_index(drop=True).copy()

    if len(forecast) != cfg.FORECAST_HORIZON:
        raise ValueError(
            f"Expected {cfg.FORECAST_HORIZON} forecast rows, "
            f"received {len(forecast)}."
        )

    tariff_periods = np.asarray(tariff_periods)

    if len(tariff_periods) != len(forecast):
        raise ValueError(
            "Tariff periods must match the forecast length."
        )

    if grid_availability is None:
        grid_availability = np.ones(len(forecast), dtype=int)
    else:
        grid_availability = np.asarray(grid_availability)

    if len(grid_availability) != len(forecast):
        raise ValueError(
            "Grid availability must match the forecast length."
        )

    if not np.isin(grid_availability, [0, 1]).all():
        raise ValueError(
            "Grid availability values must be 0 or 1."
        )

    solar_base = forecast[
        "solar_generation_forecast_kwh"
    ].to_numpy(dtype=float)

    ev_base = forecast[
        "ev_demand_forecast_kwh"
    ].to_numpy(dtype=float)

    if not np.isfinite(solar_base).all():
        raise ValueError("Solar forecast contains invalid values.")

    if not np.isfinite(ev_base).all():
        raise ValueError("EV forecast contains invalid values.")

    if (solar_base < 0).any() or (ev_base < 0).any():
        raise ValueError("Forecast energy values cannot be negative.")

    solar_capacity = (
        cfg.PV_INVERTER_CAPACITY_KW * cfg.TIME_STEP_HOURS
    )

    ev_capacity = (
        cfg.TOTAL_EV_CHARGING_OUTPUT_KW * cfg.TIME_STEP_HOURS
    )

    scenarios = []

    for index, (solar_factor, ev_factor) in enumerate(
        SCENARIO_FACTORS
    ):
        scenario = pd.DataFrame({
            "timestamp": forecast["timestamp"],
            "solar_generation_kwh": np.clip(
                solar_base * solar_factor,
                0.0,
                solar_capacity
            ),
            "ev_demand_kwh": np.clip(
                ev_base * ev_factor,
                0.0,
                ev_capacity
            ),
            "grid_available": grid_availability,
            "tariff_period": tariff_periods
        })

        scenarios.append(scenario)

    return scenarios


# ============================================================
# Individual scenario evaluation
# ============================================================

def evaluate_scenario(
    chromosome,
    scenario,
    initial_battery_energy=None,
    terminal_battery_penalty_per_kwh=15.0
):
    """
    Evaluate one chromosome against one operating scenario.

    Lower fitness values indicate better dispatch schedules.
    """

    dispatch = decode_chromosome(chromosome)

    results = simulate_schedule(
        actual_data=scenario,
        dispatch_schedule=dispatch,
        initial_battery_energy=initial_battery_energy
    )

    metrics = calculate_simulation_metrics(results)

    operating_cost = float(
        metrics["total_operating_cost"]
    )

    constraint_violations = int(
        metrics["constraint_violations"]
    )

    unserved_ev = float(
        metrics["total_ev_unserved_kwh"]
    )

    final_battery_energy = float(
        metrics["final_battery_energy_kwh"]
    )

    if initial_battery_energy is None:
        initial_battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    # Discourage the GA from emptying the battery to reduce
    # short-term operating cost.
    terminal_battery_shortfall = max(
        0.0,
        initial_battery_energy - final_battery_energy
    )

    terminal_penalty = (
        terminal_battery_shortfall
        * terminal_battery_penalty_per_kwh
    )

    constraint_penalty = (
        constraint_violations
        * cfg.CONSTRAINT_VIOLATION_PENALTY
    )

    fitness = (
        operating_cost
        + constraint_penalty
        + terminal_penalty
    )

    return {
        "fitness": float(fitness),
        "operating_cost": operating_cost,
        "constraint_violations": constraint_violations,
        "constraint_penalty": float(constraint_penalty),
        "unserved_ev_kwh": unserved_ev,
        "final_battery_energy_kwh": final_battery_energy,
        "terminal_battery_shortfall_kwh": terminal_battery_shortfall,
        "terminal_battery_penalty": float(terminal_penalty),
        "simulation_results": results,
        "simulation_metrics": metrics
    }


# ============================================================
# Multi-scenario fitness evaluation
# ============================================================

def evaluate_chromosome(
    chromosome,
    scenarios,
    initial_battery_energy=None,
    terminal_battery_penalty_per_kwh=15.0
):
    """
    Evaluate a chromosome across all forecast scenarios.

    Returns a weighted fitness score and scenario-level details.
    """

    if len(scenarios) != len(SCENARIO_WEIGHTS):
        raise ValueError(
            f"Expected {len(SCENARIO_WEIGHTS)} scenarios, "
            f"received {len(scenarios)}."
        )

    scenario_results = []

    for scenario in scenarios:
        result = evaluate_scenario(
            chromosome=chromosome,
            scenario=scenario,
            initial_battery_energy=initial_battery_energy,
            terminal_battery_penalty_per_kwh=(
                terminal_battery_penalty_per_kwh
            )
        )

        scenario_results.append(result)

    scenario_fitness = np.array([
        result["fitness"]
        for result in scenario_results
    ])

    weighted_fitness = float(
        np.sum(scenario_fitness * SCENARIO_WEIGHTS)
    )

    weighted_operating_cost = float(
        np.sum([
            result["operating_cost"] * weight
            for result, weight in zip(
                scenario_results,
                SCENARIO_WEIGHTS
            )
        ])
    )

    weighted_unserved_ev = float(
        np.sum([
            result["unserved_ev_kwh"] * weight
            for result, weight in zip(
                scenario_results,
                SCENARIO_WEIGHTS
            )
        ])
    )

    return {
        "fitness": weighted_fitness,
        "weighted_operating_cost": weighted_operating_cost,
        "weighted_unserved_ev_kwh": weighted_unserved_ev,
        "scenario_fitness": scenario_fitness.tolist(),
        "scenario_results": scenario_results
    }
