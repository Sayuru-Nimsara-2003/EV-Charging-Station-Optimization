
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
    (0.8, 1.0),   # Low solar, nominal EV demand (+1h outage buffer)
    (1.0, 1.2)    # Nominal solar, high EV demand (+2h outage buffer)
]

# Extra outage extension hours applied to conservative scenarios (indices 3 and 4)
# to account for restoration time uncertainty (Scenario A10).
SCENARIO_OUTAGE_EXTENSIONS = [0, 0, 0, 1, 2]

SCENARIO_WEIGHTS = np.asarray(
    cfg.SCENARIO_PROBABILITY_WEIGHTS,
    dtype=float
)

if len(SCENARIO_WEIGHTS) != len(SCENARIO_FACTORS):
    raise ValueError(
        "The number of scenario weights must match "
        "the number of scenario factors."
    )

if not np.isfinite(SCENARIO_WEIGHTS).all():
    raise ValueError("Scenario weights must be finite.")

if (SCENARIO_WEIGHTS < 0).any():
    raise ValueError("Scenario weights cannot be negative.")

if not np.isclose(SCENARIO_WEIGHTS.sum(), 1.0):
    raise ValueError("Scenario weights must sum to 1.")


# ============================================================
# Component availability configuration
# ============================================================

AVAILABILITY_COLUMNS = [
    "grid_available",
    "pv_system_available",
    "battery_available",
    "generator_available",
    "dc_charger_1_available"
]

AVAILABILITY_COLUMNS.extend(
    f"ac_charger_{index}_available"
    for index in range(1, cfg.AC_CHARGER_COUNT + 1)
)


def validate_availability(data):
    """
    Validate component availability flags.

    Availability must contain only binary values:
    1 = available
    0 = unavailable
    """

    for column in AVAILABILITY_COLUMNS:

        if column not in data.columns:
            continue

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Availability column '{column}' contains "
                "missing or invalid values."
            )

        if not np.isin(values, [0.0, 1.0]).all():
            raise ValueError(
                f"Availability column '{column}' must "
                "contain only 0 or 1."
            )


def _extend_grid_outages(grid_avail, extra_hours):
    """
    Extend the end of any grid outage window (0 -> 1 transition)
    by `extra_hours` intervals to hedge against restoration delays.
    """

    if extra_hours <= 0:
        return grid_avail.copy()

    extended = grid_avail.copy()
    horizon = len(extended)

    recovery_indices = [
        idx for idx in range(1, horizon)
        if grid_avail[idx - 1] == 0 and grid_avail[idx] == 1
    ]

    for rec_idx in recovery_indices:
        end_idx = min(horizon, rec_idx + extra_hours)
        extended[rec_idx:end_idx] = 0

    return extended


# ============================================================
# Forecast scenario generation
# ============================================================

def create_forecast_scenarios(
    forecast,
    tariff_periods,
    grid_availability=None,
    component_availability=None
):
    """
    Generate operating scenarios from an ML forecast.

    Every scenario includes the current and forecast component
    availability conditions, plus outage restoration buffers in
    conservative scenarios.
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

    if len(forecast) < 1:
        raise ValueError("Forecast must contain at least one row.")

    horizon = len(forecast)

    tariff_periods = np.asarray(tariff_periods)

    if len(tariff_periods) != horizon:
        raise ValueError(
            "Tariff periods must match the forecast length."
        )

    # --------------------------------------------------------
    # Component availability
    # --------------------------------------------------------

    if component_availability is None:

        availability = pd.DataFrame(
            1,
            index=range(horizon),
            columns=AVAILABILITY_COLUMNS,
            dtype=int
        )

    else:

        if not isinstance(
            component_availability,
            pd.DataFrame
        ):
            raise TypeError(
                "component_availability must be a DataFrame."
            )

        availability = (
            component_availability
            .reset_index(drop=True)
            .copy()
        )

        if len(availability) != horizon:
            raise ValueError(
                "Component availability must match "
                "the forecast length."
            )

        if "timestamp" in availability.columns:

            availability_timestamps = pd.to_datetime(
                availability["timestamp"]
            ).reset_index(drop=True)

            forecast_timestamps = pd.to_datetime(
                forecast["timestamp"]
            ).reset_index(drop=True)

            if not availability_timestamps.equals(
                forecast_timestamps
            ):
                raise ValueError(
                    "Component availability timestamps "
                    "do not match forecast timestamps."
                )

        for column in AVAILABILITY_COLUMNS:

            if column not in availability.columns:
                availability[column] = 1

        availability = availability[
            AVAILABILITY_COLUMNS
        ].copy()

    # Preserve compatibility with the previous grid-only argument.
    if grid_availability is not None:

        grid_availability = np.asarray(
            grid_availability
        )

        if len(grid_availability) != horizon:
            raise ValueError(
                "Grid availability must match the forecast length."
            )

        if not np.isfinite(
            grid_availability.astype(float)
        ).all() or not np.isin(
            grid_availability, [0, 1]
        ).all():
            raise ValueError(
                "Grid availability values must be 0 or 1."
            )

        availability["grid_available"] = (
            grid_availability.astype(int)
        )

    validate_availability(availability)

    # --------------------------------------------------------
    # Forecast validation
    # --------------------------------------------------------

    solar_base = forecast[
        "solar_generation_forecast_kwh"
    ].to_numpy(dtype=float)

    ev_base = forecast[
        "ev_demand_forecast_kwh"
    ].to_numpy(dtype=float)

    if not np.isfinite(solar_base).all():
        raise ValueError(
            "Solar forecast contains invalid values."
        )

    if not np.isfinite(ev_base).all():
        raise ValueError(
            "EV forecast contains invalid values."
        )

    if (solar_base < 0).any() or (ev_base < 0).any():
        raise ValueError(
            "Forecast energy values cannot be negative."
        )

    solar_capacity = (
        cfg.PV_INVERTER_CAPACITY_KW
        * cfg.TIME_STEP_HOURS
    )

    if cfg.TIME_STEP_HOURS <= 0:
        raise ValueError(
            "Simulation time step must be positive."
        )

    # --------------------------------------------------------
    # Generate scenarios
    # --------------------------------------------------------

    base_grid_avail = availability[
        "grid_available"
    ].to_numpy(dtype=int)

    scenarios = []

    for (solar_factor, ev_factor), extra_outage_hours in zip(
        SCENARIO_FACTORS,
        SCENARIO_OUTAGE_EXTENSIONS
    ):

        scenario = pd.DataFrame({
            "timestamp": forecast["timestamp"].to_numpy(),

            "solar_generation_kwh": np.clip(
                solar_base * solar_factor,
                0.0,
                solar_capacity
            ),

            "ev_demand_kwh": (
                ev_base * ev_factor
            ),

            "tariff_period": tariff_periods.copy()
        })

        for column in AVAILABILITY_COLUMNS:

            if column == "grid_available":
                scenario[column] = _extend_grid_outages(
                    base_grid_avail,
                    extra_outage_hours
                )
            else:
                scenario[column] = (
                    availability[column].to_numpy(copy=True)
                )

        scenarios.append(scenario)

    return scenarios


# ============================================================
# Individual scenario evaluation
# ============================================================

def evaluate_scenario(
    chromosome,
    scenario,
    initial_battery_energy=None,
    terminal_battery_penalty_per_kwh=None,
    dispatch=None,
    return_details=True
):
    """
    Evaluate one chromosome against one operating scenario.

    Component availability is enforced by the physical simulator.
    Lower fitness values indicate better dispatch schedules.
    """

    if dispatch is None:
        dispatch = decode_chromosome(chromosome)

    if len(dispatch) != len(scenario):
        raise ValueError(
            f"Chromosome horizon ({len(dispatch)}) does not "
            f"match scenario length ({len(scenario)})."
        )

    if initial_battery_energy is None:
        initial_battery_energy = (
            cfg.BATTERY_INITIAL_ENERGY_KWH
        )

    initial_battery_energy = float(
        initial_battery_energy
    )

    if not np.isfinite(initial_battery_energy):
        raise ValueError(
            "Initial battery energy must be finite."
        )

    if not (
        cfg.BATTERY_MIN_ENERGY_KWH
        <= initial_battery_energy
        <= cfg.BATTERY_MAX_ENERGY_KWH
    ):
        raise ValueError(
            "Initial battery energy is outside permitted limits."
        )

    if terminal_battery_penalty_per_kwh is None:
        terminal_battery_penalty_per_kwh = float(
            getattr(
                cfg,
                "TERMINAL_BATTERY_PENALTY_PER_KWH",
                75.0
            )
        )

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

    unused_non_pv_supply = float(
        metrics.get("total_unused_non_pv_supply_kwh", 0.0)
    )

    final_battery_energy = float(
        metrics["final_battery_energy_kwh"]
    )

    # --------------------------------------------------------
    # Terminal battery reserve penalty
    # --------------------------------------------------------

    terminal_battery_shortfall = max(
        0.0,
        initial_battery_energy - final_battery_energy
    )

    terminal_penalty = (
        terminal_battery_shortfall
        * terminal_battery_penalty_per_kwh
    )

    # --------------------------------------------------------
    # Constraint & wasted energy penalties
    # --------------------------------------------------------

    constraint_penalty = (
        constraint_violations
        * cfg.CONSTRAINT_VIOLATION_PENALTY
    )

    waste_penalty = (
        unused_non_pv_supply
        * 250.0
    )

    # --------------------------------------------------------
    # Total fitness
    # --------------------------------------------------------

    fitness = (
        operating_cost
        + constraint_penalty
        + terminal_penalty
        + waste_penalty
    )


    output = {
        "fitness": float(fitness),
        "operating_cost": operating_cost,
        "constraint_violations": constraint_violations,
        "constraint_penalty": float(constraint_penalty),
        "unserved_ev_kwh": unserved_ev,
        "final_battery_energy_kwh": final_battery_energy,
        "terminal_battery_shortfall_kwh": terminal_battery_shortfall,
        "terminal_battery_penalty": float(terminal_penalty)
    }

    if return_details:
        output["simulation_results"] = results
        output["simulation_metrics"] = metrics

    return output


# ============================================================
# Multi-scenario fitness evaluation
# ============================================================

def evaluate_chromosome(
    chromosome,
    scenarios,
    initial_battery_energy=None,
    terminal_battery_penalty_per_kwh=None,
    return_details=True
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

    scenario_lengths = [
        len(scenario)
        for scenario in scenarios
    ]

    if len(set(scenario_lengths)) != 1:
        raise ValueError(
            "All scenarios must have the same planning horizon."
        )

    dispatch = decode_chromosome(chromosome)

    if len(dispatch) != scenario_lengths[0]:
        raise ValueError(
            f"Chromosome horizon ({len(dispatch)}) does not "
            f"match scenario horizon ({scenario_lengths[0]})."
        )

    scenario_results = []

    for scenario in scenarios:

        result = evaluate_scenario(
            chromosome=chromosome,
            scenario=scenario,
            initial_battery_energy=initial_battery_energy,
            terminal_battery_penalty_per_kwh=(
                terminal_battery_penalty_per_kwh
            ),
            dispatch=dispatch,
            return_details=return_details
        )

        scenario_results.append(result)

    # --------------------------------------------------------
    # Weighted fitness
    # --------------------------------------------------------

    scenario_fitness = np.array([
        result["fitness"]
        for result in scenario_results
    ])

    weighted_fitness = float(
        np.sum(
            scenario_fitness * SCENARIO_WEIGHTS
        )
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

    weighted_constraint_violations = float(
        np.sum([
            result["constraint_violations"] * weight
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
        "weighted_constraint_violations": (
            weighted_constraint_violations
        ),
        "scenario_fitness": scenario_fitness.tolist(),
        "scenario_results": scenario_results
    }
