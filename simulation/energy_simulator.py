
import numpy as np
import pandas as pd

from config import system_config as cfg


# ============================================================
# Charger configuration
# ============================================================

CHARGERS = {
    "dc_charger_1": {
        "power_kw": cfg.DC_CHARGER_OUTPUT_POWER_KW,
        "efficiency": cfg.DC_CHARGER_EFFICIENCY,
        "availability_column": "dc_charger_1_available"
    }
}

for index in range(1, cfg.AC_CHARGER_COUNT + 1):
    CHARGERS[f"ac_charger_{index}"] = {
        "power_kw": cfg.AC_CHARGER_OUTPUT_POWER_KW,
        "efficiency": cfg.AC_CHARGER_EFFICIENCY,
        "availability_column": f"ac_charger_{index}_available"
    }


TOTAL_CONFIGURED_CHARGER_POWER_KW = sum(
    charger["power_kw"]
    for charger in CHARGERS.values()
)

TARIFF_RATES = {
    "peak": cfg.GRID_TARIFF_PEAK_PER_KWH,
    "day": cfg.GRID_TARIFF_DAY_PER_KWH,
    "off_peak": cfg.GRID_TARIFF_OFF_PEAK_PER_KWH
}


# ============================================================
# Availability helpers
# ============================================================


def get_availability(actual, column_name):
    """
    Read a component availability flag.
    Missing flags default to available for backward compatibility.
    """

    value = actual.get(column_name, 1)

    if pd.isna(value):
        raise ValueError(
            f"Availability flag '{column_name}' cannot be missing."
        )

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Availability flag '{column_name}' must be 0 or 1."
        )

    if not np.isfinite(numeric_value) or numeric_value not in (0.0, 1.0):
        raise ValueError(
            f"Availability flag '{column_name}' must be 0 or 1."
        )

    return int(numeric_value)



def get_available_chargers(actual):
    """
    Return the operational chargers, their total capacity
    and their weighted charging efficiency.
    """

    available_chargers = {}

    for name, charger in CHARGERS.items():
        available = get_availability(
            actual,
            charger["availability_column"]
        )

        if available:
            available_chargers[name] = charger

    available_capacity = sum(
        charger["power_kw"]
        for charger in available_chargers.values()
    )

    if available_capacity > 0:
        weighted_efficiency = sum(
            charger["power_kw"] * charger["efficiency"]
            for charger in available_chargers.values()
        ) / available_capacity
    else:
        weighted_efficiency = 1.0

    return (
        available_chargers,
        available_capacity,
        weighted_efficiency
    )

def validate_nonnegative_value(value, name):
    """
    Validate a scalar physical measurement or dispatch request.

    Values must be numeric, finite and non-negative.
    """

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a valid numeric value."
        )

    if not np.isfinite(numeric_value):
        raise ValueError(
            f"{name} must be finite."
        )

    if numeric_value < 0:
        raise ValueError(
            f"{name} cannot be negative."
        )

    return numeric_value


# ============================================================
# Single-hour physical simulation
# ============================================================

def simulate_hour(actual, dispatch, battery_energy_kwh):
    """
    Simulate one hourly operating interval.

    Component availability flags are read from actual data.
    Missing flags default to available.

    Invalid numerical inputs are rejected.
    Physically infeasible dispatch requests are recorded
    as constraint violations and clipped to feasible values.

    Returns a dictionary containing physical simulation results.
    """

    dt = float(cfg.TIME_STEP_HOURS)
    violations = []

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(
            "Simulation time step must be positive and finite."
        )

    tolerance = 1e-8

    # --------------------------------------------------------
    # Validate physical configuration
    # --------------------------------------------------------

    if (
        not np.isfinite(cfg.BATTERY_CHARGE_EFFICIENCY)
        or not 0 < cfg.BATTERY_CHARGE_EFFICIENCY <= 1
    ):
        raise ValueError(
            "Battery charging efficiency must be between 0 and 1."
        )

    if (
        not np.isfinite(cfg.BATTERY_DISCHARGE_EFFICIENCY)
        or not 0 < cfg.BATTERY_DISCHARGE_EFFICIENCY <= 1
    ):
        raise ValueError(
            "Battery discharging efficiency must be between 0 and 1."
        )

    if (
        not np.isfinite(cfg.PV_INVERTER_CAPACITY_KW)
        or cfg.PV_INVERTER_CAPACITY_KW <= 0
    ):
        raise ValueError(
            "PV inverter capacity must be positive and finite."
        )

    # --------------------------------------------------------
    # Actual operating conditions
    # --------------------------------------------------------

    grid_available = get_availability(
        actual,
        "grid_available"
    )

    pv_system_available = get_availability(
        actual,
        "pv_system_available"
    )

    battery_available = get_availability(
        actual,
        "battery_available"
    )

    generator_available = get_availability(
        actual,
        "generator_available"
    )

    raw_pv_generation = validate_nonnegative_value(
        actual["solar_generation_kwh"],
        "Solar generation"
    )

    ev_demand = validate_nonnegative_value(
        actual["ev_demand_kwh"],
        "EV demand"
    )

    tariff_period = str(actual["tariff_period"])

    if tariff_period not in TARIFF_RATES:
        raise ValueError(
            f"Unknown tariff period: {tariff_period}"
        )

    battery_start = float(battery_energy_kwh)

    if not np.isfinite(battery_start):
        raise ValueError(
            "Initial battery energy must be finite."
        )

    if not (
        cfg.BATTERY_MIN_ENERGY_KWH
        <= battery_start
        <= cfg.BATTERY_MAX_ENERGY_KWH
    ):
        raise ValueError(
            "Initial battery energy is outside permitted limits."
        )

    # --------------------------------------------------------
    # PV inverter capacity
    # --------------------------------------------------------

    pv_inverter_capacity = (
        cfg.PV_INVERTER_CAPACITY_KW * dt
    )

    pv_generation_excess = max(
        0.0,
        raw_pv_generation - pv_inverter_capacity
    )

    if pv_generation_excess > tolerance:
        violations.append(
            "Solar generation exceeds PV inverter capacity."
        )

    inverter_limited_pv = min(
        raw_pv_generation,
        pv_inverter_capacity
    )

    pv_available = (
        inverter_limited_pv
        if pv_system_available
        else 0.0
    )

    # --------------------------------------------------------
    # Individual charger availability
    # --------------------------------------------------------

    (
        available_chargers,
        available_charger_capacity,
        charger_efficiency
    ) = get_available_chargers(actual)

    # --------------------------------------------------------
    # Requested dispatch decisions
    # --------------------------------------------------------

    requested_grid = validate_nonnegative_value(
        dispatch["grid_import_kw"],
        "Grid import request"
    )

    requested_charge = validate_nonnegative_value(
        dispatch["battery_charge_kw"],
        "Battery charging request"
    )

    requested_discharge = validate_nonnegative_value(
        dispatch["battery_discharge_kw"],
        "Battery discharging request"
    )

    requested_generator = validate_nonnegative_value(
        dispatch["generator_output_kw"],
        "Generator output request"
    )

    requested_ev_power = validate_nonnegative_value(
        dispatch["ev_charging_power_kw"],
        "EV charging power request"
    )

    raw_generator_on = float(dispatch["generator_on"])

    if (
        not np.isfinite(raw_generator_on)
        or raw_generator_on not in (0.0, 1.0)
    ):
        raise ValueError(
            "Generator status must be either 0 or 1."
        )

    generator_on = int(raw_generator_on)

    # --------------------------------------------------------
    # Grid constraints
    # --------------------------------------------------------

    if grid_available == 0:

        if requested_grid > tolerance:
            violations.append(
                "Grid import requested during outage."
            )

        grid_import = 0.0

    else:

        if requested_grid > cfg.GRID_MAX_IMPORT_POWER_KW:
            violations.append(
                "Grid import exceeds maximum limit."
            )

        grid_import = min(
            requested_grid,
            cfg.GRID_MAX_IMPORT_POWER_KW
        )

    grid_energy = grid_import * dt

    # --------------------------------------------------------
    # Battery constraints
    # --------------------------------------------------------

    battery_charge = 0.0
    battery_discharge = 0.0

    if battery_available == 0:

        if (
            requested_charge > tolerance
            or requested_discharge > tolerance
        ):
            violations.append(
                "Battery operation requested while battery is unavailable."
            )

    else:

        if requested_charge > cfg.BATTERY_MAX_CHARGE_POWER_KW:
            violations.append(
                "Battery charging power exceeds limit."
            )

        if requested_discharge > cfg.BATTERY_MAX_DISCHARGE_POWER_KW:
            violations.append(
                "Battery discharging power exceeds limit."
            )

        if (
            requested_charge > tolerance
            and requested_discharge > tolerance
        ):
            violations.append(
                "Simultaneous battery charging and discharging."
            )

        else:

            battery_charge = min(
                requested_charge,
                cfg.BATTERY_MAX_CHARGE_POWER_KW
            )

            battery_discharge = min(
                requested_discharge,
                cfg.BATTERY_MAX_DISCHARGE_POWER_KW
            )

        # Limit discharge according to available stored energy.

        maximum_discharge_energy = (
            max(
                0.0,
                battery_start - cfg.BATTERY_MIN_ENERGY_KWH
            )
            * cfg.BATTERY_DISCHARGE_EFFICIENCY
        )

        maximum_discharge_power = (
            maximum_discharge_energy / dt
        )

        if battery_discharge > maximum_discharge_power + tolerance:
            violations.append(
                "Battery discharge exceeds available stored energy."
            )

        battery_discharge = min(
            battery_discharge,
            maximum_discharge_power
        )

        # Limit charging according to remaining battery capacity.

        remaining_capacity = max(
            0.0,
            cfg.BATTERY_MAX_ENERGY_KWH - battery_start
        )

        maximum_charge_input_energy = (
            remaining_capacity
            / cfg.BATTERY_CHARGE_EFFICIENCY
        )

        maximum_charge_power = (
            maximum_charge_input_energy / dt
        )

        if battery_charge > maximum_charge_power + tolerance:
            violations.append(
                "Battery charging exceeds remaining storage capacity."
            )

        battery_charge = min(
            battery_charge,
            maximum_charge_power
        )

    battery_charge_energy = battery_charge * dt
    battery_discharge_energy = battery_discharge * dt

    # --------------------------------------------------------
    # Diesel generator constraints
    # --------------------------------------------------------

    generator_output = 0.0

    if generator_available == 0:

        if (
            generator_on == 1
            or requested_generator > tolerance
        ):
            violations.append(
                "Generator operation requested while generator is unavailable."
            )

    elif generator_on == 0:

        if requested_generator > tolerance:
            violations.append(
                "Generator output requested while generator is off."
            )

    else:

        if requested_generator < cfg.GENERATOR_MINIMUM_OUTPUT_KW:

            violations.append(
                "Generator output is below minimum stable output."
            )

            generator_output = (
                cfg.GENERATOR_MINIMUM_OUTPUT_KW
            )

        elif requested_generator > cfg.GENERATOR_PRIME_POWER_KW:

            violations.append(
                "Generator output exceeds configured prime power."
            )

            generator_output = (
                cfg.GENERATOR_PRIME_POWER_KW
            )

        else:
            generator_output = requested_generator

    generator_energy = generator_output * dt

    # --------------------------------------------------------
    # EV charger capacity constraints
    # --------------------------------------------------------

    requested_ev_energy = min(
        requested_ev_power * dt,
        available_charger_capacity * dt,
        ev_demand
    )

    if requested_ev_energy > available_charger_capacity * dt + tolerance:
        violations.append(
            "EV charging request exceeds available charger capacity."
        )

    # --------------------------------------------------------
    # Available energy supply
    # --------------------------------------------------------

    non_pv_supply = (
        grid_energy
        + battery_discharge_energy
        + generator_energy
    )

    total_available_energy = (
        pv_available
        + non_pv_supply
    )

    # --------------------------------------------------------
    # EV charging
    # --------------------------------------------------------

    maximum_ev_side_energy = (
        total_available_energy * charger_efficiency
    )

    ev_energy_delivered = min(
        requested_ev_energy,
        maximum_ev_side_energy
    )

    ev_ac_energy = (
        ev_energy_delivered / charger_efficiency
        if charger_efficiency > 0
        else 0.0
    )

    unserved_ev_energy = max(
        0.0,
        ev_demand - ev_energy_delivered
    )

    # --------------------------------------------------------
    # Battery charging
    # --------------------------------------------------------

    # EV charging receives priority over battery charging.

    remaining_supply = max(
        0.0,
        total_available_energy - ev_ac_energy
    )

    battery_charge_energy = min(
        battery_charge_energy,
        remaining_supply
    )

    battery_charge = (
        battery_charge_energy / dt
    )

    # --------------------------------------------------------
    # Source allocation and energy accounting
    # --------------------------------------------------------

    total_energy_demand = (
        ev_ac_energy
        + battery_charge_energy
    )

    # PV is allocated to station demand first.

    pv_used = min(
        pv_available,
        total_energy_demand
    )

    pv_curtailed = max(
        0.0,
        pv_available - pv_used
    )

    remaining_energy_demand = max(
        0.0,
        total_energy_demand - pv_used
    )

    non_pv_used = min(
        non_pv_supply,
        remaining_energy_demand
    )

    unused_non_pv_supply = max(
        0.0,
        non_pv_supply - non_pv_used
    )

    total_supply = (
        pv_available
        + non_pv_supply
    )

    total_consumption = total_energy_demand

    surplus_energy = (
        pv_curtailed
        + unused_non_pv_supply
    )

    # --------------------------------------------------------
    # Independent energy-allocation checks
    # --------------------------------------------------------

    source_allocation_error = (
        total_supply
        - (
            pv_used
            + pv_curtailed
            + non_pv_used
            + unused_non_pv_supply
        )
    )

    consumption_allocation_error = (
        total_consumption
        - pv_used
        - non_pv_used
    )

    energy_balance_error = (
        total_supply
        - total_consumption
        - surplus_energy
    )

    energy_allocation_error = max(
        abs(source_allocation_error),
        abs(consumption_allocation_error),
        abs(energy_balance_error)
    )

    if energy_allocation_error > tolerance:
        violations.append(
            "Energy supply and consumption allocation mismatch."
        )

    # --------------------------------------------------------
    # Update battery state of charge
    # --------------------------------------------------------

    battery_energy_stored = (
        battery_charge_energy
        * cfg.BATTERY_CHARGE_EFFICIENCY
    )

    battery_energy_removed = (
        battery_discharge_energy
        / cfg.BATTERY_DISCHARGE_EFFICIENCY
    )

    battery_end = (
        battery_start
        + battery_energy_stored
        - battery_energy_removed
    )

    if not np.isfinite(battery_end):
        raise RuntimeError(
            "Calculated battery energy is not finite."
        )

    if (
        battery_end < cfg.BATTERY_MIN_ENERGY_KWH - tolerance
        or battery_end > cfg.BATTERY_MAX_ENERGY_KWH + tolerance
    ):
        raise RuntimeError(
            f"Battery energy outside permitted limits: {battery_end:.6f} kWh"
        )

    battery_end = float(np.clip(
        battery_end,
        cfg.BATTERY_MIN_ENERGY_KWH,
        cfg.BATTERY_MAX_ENERGY_KWH
    ))

    battery_soc_percent = (
        battery_end / cfg.BATTERY_CAPACITY_KWH
    ) * 100.0

    # --------------------------------------------------------
    # Operating costs
    # --------------------------------------------------------

    grid_cost = (
        grid_energy * TARIFF_RATES[tariff_period]
    )

    generator_fuel_litres = (
        generator_energy
        * cfg.GENERATOR_FUEL_CONSUMPTION_LITRES_PER_KWH
    )

    generator_fuel_cost = (
        generator_fuel_litres
        * cfg.GENERATOR_FUEL_PRICE_PER_LITRE
    )

    battery_throughput = (
        battery_charge_energy
        + battery_discharge_energy
    )

    battery_degradation_cost = (
        battery_throughput
        * cfg.BATTERY_DEGRADATION_COST_PER_KWH
    )

    unserved_energy_cost = (
        unserved_ev_energy
        * cfg.UNSERVED_EV_ENERGY_PENALTY_PER_KWH
    )

    total_operating_cost = (
        grid_cost
        + generator_fuel_cost
        + battery_degradation_cost
        + unserved_energy_cost
    )

    # --------------------------------------------------------
    # Return interval results
    # --------------------------------------------------------

    return {
        "pv_system_available": pv_system_available,
        "pv_raw_generation_kwh": raw_pv_generation,
        "pv_inverter_capacity_kwh": pv_inverter_capacity,
        "pv_generation_excess_kwh": pv_generation_excess,
        "pv_available_kwh": pv_available,
        "pv_used_kwh": pv_used,
        "pv_curtailed_kwh": pv_curtailed,

        "grid_available": grid_available,
        "grid_import_kw": grid_import,
        "grid_import_kwh": grid_energy,

        "battery_available": battery_available,
        "battery_energy_start_kwh": battery_start,
        "battery_charge_kw": battery_charge,
        "battery_charge_kwh": battery_charge_energy,
        "battery_discharge_kw": battery_discharge,
        "battery_discharge_kwh": battery_discharge_energy,
        "battery_energy_end_kwh": battery_end,
        "battery_soc_percent": battery_soc_percent,

        "generator_available": generator_available,
        "generator_on": int(generator_output > 0),
        "generator_output_kw": generator_output,
        "generator_energy_kwh": generator_energy,
        "generator_fuel_litres": generator_fuel_litres,

        "dc_charger_1_available": get_availability(
            actual,
            "dc_charger_1_available"
        ),
        **{
            f"ac_charger_{index}_available": get_availability(
                actual,
                f"ac_charger_{index}_available"
            )
            for index in range(1, cfg.AC_CHARGER_COUNT + 1)
        },
        "available_charger_count": len(available_chargers),
        "available_charger_capacity_kw": available_charger_capacity,

        "ev_demand_kwh": ev_demand,
        "ev_requested_kwh": requested_ev_energy,
        "ev_delivered_kwh": ev_energy_delivered,
        "ev_ac_consumption_kwh": ev_ac_energy,
        "ev_unserved_kwh": unserved_ev_energy,

        "non_pv_supply_kwh": non_pv_supply,
        "non_pv_used_kwh": non_pv_used,
        "unused_non_pv_supply_kwh": unused_non_pv_supply,

        "total_supply_kwh": total_supply,
        "total_consumption_kwh": total_consumption,
        "surplus_energy_kwh": surplus_energy,
        "energy_balance_error_kwh": energy_balance_error,
        "energy_allocation_error_kwh": energy_allocation_error,

        "grid_cost": grid_cost,
        "generator_fuel_cost": generator_fuel_cost,
        "battery_degradation_cost": battery_degradation_cost,
        "unserved_energy_cost": unserved_energy_cost,
        "total_operating_cost": total_operating_cost,

        "constraint_violation_count": len(violations),
        "constraint_violations": "; ".join(violations)
    }


# ============================================================
# Complete schedule simulation
# ============================================================

def simulate_schedule(
    actual_data,
    dispatch_schedule,
    initial_battery_energy=None
):
    """
    Simulate a complete schedule over the supplied operating data.

    Actual data and dispatch schedules must contain the same
    number of observations.
    """

    required_actual_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh",
        "grid_available",
        "tariff_period"
    ]

    required_dispatch_columns = [
        "grid_import_kw",
        "battery_charge_kw",
        "battery_discharge_kw",
        "generator_output_kw",
        "generator_on",
        "ev_charging_power_kw"
    ]

    for column in required_actual_columns:
        if column not in actual_data.columns:
            raise ValueError(
                f"Missing actual data column: {column}"
            )

    for column in required_dispatch_columns:
        if column not in dispatch_schedule.columns:
            raise ValueError(
                f"Missing dispatch column: {column}"
            )

    if len(actual_data) == 0:
        raise ValueError("Actual data cannot be empty.")

    if len(actual_data) != len(dispatch_schedule):
        raise ValueError(
            "Actual data and dispatch schedule lengths do not match."
        )

    battery_energy = (
        cfg.BATTERY_INITIAL_ENERGY_KWH
        if initial_battery_energy is None
        else float(initial_battery_energy)
    )

    results = []

    for index in range(len(actual_data)):

        actual = actual_data.iloc[index]
        dispatch = dispatch_schedule.iloc[index]

        interval_result = simulate_hour(
            actual,
            dispatch,
            battery_energy
        )

        interval_result["timestamp"] = (
            actual["timestamp"]
            if "timestamp" in actual.index
            else index
        )

        results.append(interval_result)

        # Carry the physical battery state into the next interval.

        battery_energy = (
            interval_result["battery_energy_end_kwh"]
        )

    return pd.DataFrame(results)


# ============================================================
# Aggregate simulation metrics
# ============================================================

def calculate_simulation_metrics(results):
    """
    Calculate aggregate performance metrics for a simulation.
    """

    if results.empty:
        raise ValueError("Simulation results cannot be empty.")

    total_ev_demand = results["ev_demand_kwh"].sum()
    total_ev_delivered = results["ev_delivered_kwh"].sum()
    total_ev_unserved = results["ev_unserved_kwh"].sum()

    total_pv = results["pv_available_kwh"].sum()
    total_pv_used = results["pv_used_kwh"].sum()

    total_grid = results["grid_import_kwh"].sum()
    total_generator = results["generator_energy_kwh"].sum()

    total_operating_cost = (
        results["total_operating_cost"].sum()
    )

    ev_fulfilment = (
        total_ev_delivered / total_ev_demand * 100.0
        if total_ev_demand > 0
        else 100.0
    )

    solar_utilisation = (
        total_pv_used / total_pv * 100.0
        if total_pv > 0
        else 0.0
    )

    return {
        "total_ev_demand_kwh": total_ev_demand,
        "total_ev_delivered_kwh": total_ev_delivered,
        "total_ev_unserved_kwh": total_ev_unserved,
        "ev_fulfilment_percent": ev_fulfilment,

        "total_pv_generation_kwh": total_pv,
        "total_pv_used_kwh": total_pv_used,
        "total_pv_curtailed_kwh": results["pv_curtailed_kwh"].sum(),
        "solar_utilisation_percent": solar_utilisation,

        "total_grid_import_kwh": total_grid,
        "total_generator_energy_kwh": total_generator,
        "total_generator_fuel_litres": results["generator_fuel_litres"].sum(),

        "total_battery_charge_kwh": results["battery_charge_kwh"].sum(),
        "total_battery_discharge_kwh": results["battery_discharge_kwh"].sum(),
        "final_battery_energy_kwh": results["battery_energy_end_kwh"].iloc[-1],

        "total_grid_cost": results["grid_cost"].sum(),
        "total_generator_fuel_cost": results["generator_fuel_cost"].sum(),
        "total_battery_degradation_cost": results["battery_degradation_cost"].sum(),
        "total_unserved_energy_cost": results["unserved_energy_cost"].sum(),
        "total_operating_cost": total_operating_cost,

        "constraint_violations": results["constraint_violation_count"].sum(),
        "total_surplus_energy_kwh": results["surplus_energy_kwh"].sum(),
        "total_unused_non_pv_supply_kwh": results["unused_non_pv_supply_kwh"].sum(),

        "maximum_energy_balance_error_kwh": (
            results["energy_balance_error_kwh"].abs().max()
        ),

        "grid_unavailable_intervals": (
            (results["grid_available"] == 0).sum()
        ),
        "pv_unavailable_intervals": (
            (results["pv_system_available"] == 0).sum()
        ),
        "battery_unavailable_intervals": (
            (results["battery_available"] == 0).sum()
        ),
        "generator_unavailable_intervals": (
            (results["generator_available"] == 0).sum()
        )
    }


# ============================================================
# Demonstration dispatch
# ============================================================

def create_demo_dispatch(actual_data):
    """
    Create a simple grid-and-PV-only dispatch schedule.

    This is a temporary test schedule, not the final
    rule-based baseline or GA optimiser.
    """

    rows = []

    for _, actual in actual_data.iterrows():

        ev_demand = max(
            0.0,
            float(actual["ev_demand_kwh"])
        )

        (
            _,
            available_capacity,
            charger_efficiency
        ) = get_available_chargers(actual)

        requested_ev_power = min(
            ev_demand / cfg.TIME_STEP_HOURS,
            available_capacity
        )

        ev_ac_demand = (
            requested_ev_power
            * cfg.TIME_STEP_HOURS
            / charger_efficiency
        )

        pv_available = max(
            0.0,
            float(actual["solar_generation_kwh"])
        )

        if not get_availability(actual, "pv_system_available"):
            pv_available = 0.0

        grid_import = 0.0

        if get_availability(actual, "grid_available"):
            grid_import = min(
                cfg.GRID_MAX_IMPORT_POWER_KW,
                max(
                    0.0,
                    (ev_ac_demand - pv_available)
                    / cfg.TIME_STEP_HOURS
                )
            )

        rows.append({
            "grid_import_kw": grid_import,
            "battery_charge_kw": 0.0,
            "battery_discharge_kw": 0.0,
            "generator_output_kw": 0.0,
            "generator_on": 0,
            "ev_charging_power_kw": requested_ev_power
        })

    return pd.DataFrame(rows)


# ============================================================
# Main execution
# ============================================================

def main():

    print("=" * 65)
    print("PHYSICAL ENERGY SIMULATION ENGINE")
    print("=" * 65)

    simulation_path = (
        cfg.DATA_DIR / "simulation_hourly.csv"
    )

    if not simulation_path.exists():
        raise FileNotFoundError(
            f"Simulation dataset not found: {simulation_path}. "
            "Run the Stage 5.2 data generator first."
        )

    actual_data = pd.read_csv(
        simulation_path,
        parse_dates=["timestamp"]
    )

    print(
        f"Simulation observations: {len(actual_data)}"
    )

    dispatch_schedule = create_demo_dispatch(actual_data)

    results = simulate_schedule(
        actual_data,
        dispatch_schedule
    )

    metrics = calculate_simulation_metrics(results)

    results_path = (
        cfg.RESULTS_DIR / "physical_simulation_results.csv"
    )

    metrics_path = (
        cfg.RESULTS_DIR / "physical_simulation_metrics.csv"
    )

    results.to_csv(results_path, index=False)

    pd.DataFrame(
        [metrics]
    ).to_csv(metrics_path, index=False)

    print("\nSimulation results:")
    print(
        f"EV demand: {metrics['total_ev_demand_kwh']:.2f} kWh"
    )
    print(
        f"EV delivered: {metrics['total_ev_delivered_kwh']:.2f} kWh"
    )
    print(
        f"EV unserved: {metrics['total_ev_unserved_kwh']:.2f} kWh"
    )
    print(
        f"EV fulfilment: {metrics['ev_fulfilment_percent']:.2f}%"
    )
    print(
        f"PV generation: {metrics['total_pv_generation_kwh']:.2f} kWh"
    )
    print(
        f"PV utilised: {metrics['total_pv_used_kwh']:.2f} kWh"
    )
    print(
        f"PV curtailed: {metrics['total_pv_curtailed_kwh']:.2f} kWh"
    )
    print(
        f"Grid import: {metrics['total_grid_import_kwh']:.2f} kWh"
    )
    print(
        f"Generator energy: {metrics['total_generator_energy_kwh']:.2f} kWh"
    )
    print(
        f"Final battery energy: {metrics['final_battery_energy_kwh']:.2f} kWh"
    )
    print(
        f"Total operating cost: {metrics['total_operating_cost']:.2f}"
    )
    print(
        f"Constraint violations: {metrics['constraint_violations']}"
    )
    print(
        "Total unused non-PV supply: "
        f"{metrics['total_unused_non_pv_supply_kwh']:.2f} kWh"
    )
    print(
        "Maximum energy balance error: "
        f"{metrics['maximum_energy_balance_error_kwh']:.10f} kWh"
    )

    print("\nSaved files:")
    print(results_path)
    print(metrics_path)

    print("\nPhysical simulation completed.")


if __name__ == "__main__":
    main()
