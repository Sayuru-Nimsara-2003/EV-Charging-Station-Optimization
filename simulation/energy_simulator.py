
import numpy as np
import pandas as pd

from config import system_config as cfg


EV_CHARGER_EFFICIENCY = (
    cfg.DC_CHARGER_COUNT
    * cfg.DC_CHARGER_OUTPUT_POWER_KW
    * cfg.DC_CHARGER_EFFICIENCY
    + cfg.AC_CHARGER_COUNT
    * cfg.AC_CHARGER_OUTPUT_POWER_KW
    * cfg.AC_CHARGER_EFFICIENCY
) / cfg.TOTAL_EV_CHARGING_OUTPUT_KW

TARIFF_RATES = {
    "peak": cfg.GRID_TARIFF_PEAK_PER_KWH,
    "day": cfg.GRID_TARIFF_DAY_PER_KWH,
    "off_peak": cfg.GRID_TARIFF_OFF_PEAK_PER_KWH
}


def simulate_hour(actual, dispatch, battery_energy_kwh):
    """
    Simulate one hourly operating interval.

    actual:
        Actual operating conditions for the interval.

    dispatch:
        Requested energy management decisions.

    battery_energy_kwh:
        Battery energy at the beginning of the interval.

    Returns:
        A dictionary containing the interval results.
    """

    dt = cfg.TIME_STEP_HOURS
    violations = []

    # --------------------------------------------------------
    # Actual operating conditions
    # --------------------------------------------------------

    pv_available = max(
        0.0,
        float(actual["solar_generation_kwh"])
    )

    ev_demand = max(
        0.0,
        float(actual["ev_demand_kwh"])
    )

    grid_available = int(actual["grid_available"])
    tariff_period = str(actual["tariff_period"])

    if grid_available not in (0, 1):
        raise ValueError("Grid availability must be either 0 or 1.")

    if tariff_period not in TARIFF_RATES:
        raise ValueError(f"Unknown tariff period: {tariff_period}")

    battery_start = float(battery_energy_kwh)

    if not (
        cfg.BATTERY_MIN_ENERGY_KWH
        <= battery_start
        <= cfg.BATTERY_MAX_ENERGY_KWH
    ):
        raise ValueError("Initial battery energy is outside permitted limits.")

    # --------------------------------------------------------
    # Requested dispatch decisions
    # --------------------------------------------------------

    requested_grid = max(
        0.0,
        float(dispatch["grid_import_kw"])
    )

    requested_charge = max(
        0.0,
        float(dispatch["battery_charge_kw"])
    )

    requested_discharge = max(
        0.0,
        float(dispatch["battery_discharge_kw"])
    )

    requested_generator = max(
        0.0,
        float(dispatch["generator_output_kw"])
    )

    generator_on = int(dispatch["generator_on"])

    requested_ev_power = max(
        0.0,
        float(dispatch["ev_charging_power_kw"])
    )

    if generator_on not in (0, 1):
        raise ValueError("Generator status must be either 0 or 1.")

    # --------------------------------------------------------
    # Grid constraints
    # --------------------------------------------------------

    if grid_available == 0:
        if requested_grid > 0:
            violations.append("Grid import requested during outage.")

        grid_import = 0.0

    else:
        if requested_grid > cfg.GRID_MAX_IMPORT_POWER_KW:
            violations.append("Grid import exceeds maximum limit.")

        grid_import = min(
            requested_grid,
            cfg.GRID_MAX_IMPORT_POWER_KW
        )

    grid_energy = grid_import * dt

    # --------------------------------------------------------
    # Battery operating constraints
    # --------------------------------------------------------

    if requested_charge > cfg.BATTERY_MAX_CHARGE_POWER_KW:
        violations.append("Battery charging power exceeds limit.")

    if requested_discharge > cfg.BATTERY_MAX_DISCHARGE_POWER_KW:
        violations.append("Battery discharging power exceeds limit.")

    if requested_charge > 0 and requested_discharge > 0:
        violations.append("Simultaneous battery charging and discharging.")

        battery_charge = 0.0
        battery_discharge = 0.0

    else:
        battery_charge = min(
            requested_charge,
            cfg.BATTERY_MAX_CHARGE_POWER_KW
        )

        battery_discharge = min(
            requested_discharge,
            cfg.BATTERY_MAX_DISCHARGE_POWER_KW
        )

    # Limit battery discharge according to available stored energy.
    maximum_discharge_energy = (
        (battery_start - cfg.BATTERY_MIN_ENERGY_KWH)
        * cfg.BATTERY_DISCHARGE_EFFICIENCY
    )

    maximum_discharge_power = (
        maximum_discharge_energy / dt
    )

    battery_discharge = min(
        battery_discharge,
        maximum_discharge_power
    )

    battery_discharge_energy = battery_discharge * dt

    # --------------------------------------------------------
    # Diesel generator constraints
    # --------------------------------------------------------

    if generator_on == 0:
        if requested_generator > 0:
            violations.append(
                "Generator output requested while generator is off."
            )

        generator_output = 0.0

    else:
        if requested_generator > 0:
            if requested_generator < cfg.GENERATOR_MINIMUM_OUTPUT_KW:
                violations.append(
                    "Generator output is below minimum stable output."
                )

                generator_output = cfg.GENERATOR_MINIMUM_OUTPUT_KW

            elif requested_generator > cfg.GENERATOR_PRIME_POWER_KW:
                violations.append(
                    "Generator output exceeds configured prime power."
                )

                generator_output = cfg.GENERATOR_PRIME_POWER_KW

            else:
                generator_output = requested_generator

        else:
            generator_output = 0.0

    generator_energy = generator_output * dt

    # --------------------------------------------------------
    # EV charging constraints
    # --------------------------------------------------------

    maximum_ev_energy = (
        cfg.TOTAL_EV_CHARGING_OUTPUT_KW * dt
    )

    requested_ev_energy = min(
        requested_ev_power * dt,
        maximum_ev_energy,
        ev_demand
    )

    # --------------------------------------------------------
    # Energy availability and EV charging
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

    # EV charging receives priority over battery charging.
    maximum_ev_side_energy = (
        total_available_energy * EV_CHARGER_EFFICIENCY
    )

    ev_energy_delivered = min(
        requested_ev_energy,
        maximum_ev_side_energy
    )

    ev_ac_energy = (
        ev_energy_delivered / EV_CHARGER_EFFICIENCY
    )

    unserved_ev_energy = max(
        0.0,
        ev_demand - ev_energy_delivered
    )

    # --------------------------------------------------------
    # Battery charging
    # --------------------------------------------------------

    maximum_charge_energy = (
        cfg.BATTERY_MAX_CHARGE_POWER_KW * dt
    )

    battery_charge = min(
        battery_charge,
        maximum_charge_energy / dt
    )

    remaining_capacity = (
        cfg.BATTERY_MAX_ENERGY_KWH - battery_start
    )

    maximum_charge_input_energy = (
        remaining_capacity / cfg.BATTERY_CHARGE_EFFICIENCY
    )

    battery_charge_energy = min(
        battery_charge * dt,
        maximum_charge_input_energy
    )

    # EV demand is prioritised over battery charging.
    remaining_supply = max(
        0.0,
        total_available_energy - ev_ac_energy
    )

    battery_charge_energy = min(
        battery_charge_energy,
        remaining_supply
    )

    battery_charge = battery_charge_energy / dt

    # --------------------------------------------------------
    # PV utilisation and energy balance
    # --------------------------------------------------------

    total_energy_demand = (
        ev_ac_energy + battery_charge_energy
    )

    pv_used = min(
        pv_available,
        max(0.0, total_energy_demand - non_pv_supply)
    )

    pv_curtailed = max(
        0.0,
        pv_available - pv_used
    )

    total_supply = (
        pv_available
        + non_pv_supply
    )

    total_consumption = (
        ev_ac_energy
        + battery_charge_energy
    )

    surplus_energy = max(
        0.0,
        total_supply - total_consumption - pv_curtailed
    )

    energy_balance_error = (
        total_supply
        - total_consumption
        - pv_curtailed
        - surplus_energy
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
        "pv_available_kwh": pv_available,
        "pv_used_kwh": pv_used,
        "pv_curtailed_kwh": pv_curtailed,

        "grid_available": grid_available,
        "grid_import_kw": grid_import,
        "grid_import_kwh": grid_energy,

        "battery_energy_start_kwh": battery_start,
        "battery_charge_kw": battery_charge,
        "battery_charge_kwh": battery_charge_energy,
        "battery_discharge_kw": battery_discharge,
        "battery_discharge_kwh": battery_discharge_energy,
        "battery_energy_end_kwh": battery_end,
        "battery_soc_percent": battery_soc_percent,

        "generator_on": generator_on,
        "generator_output_kw": generator_output,
        "generator_energy_kwh": generator_energy,
        "generator_fuel_litres": generator_fuel_litres,

        "ev_demand_kwh": ev_demand,
        "ev_requested_kwh": requested_ev_energy,
        "ev_delivered_kwh": ev_energy_delivered,
        "ev_ac_consumption_kwh": ev_ac_energy,
        "ev_unserved_kwh": unserved_ev_energy,

        "surplus_energy_kwh": surplus_energy,
        "energy_balance_error_kwh": energy_balance_error,

        "grid_cost": grid_cost,
        "generator_fuel_cost": generator_fuel_cost,
        "battery_degradation_cost": battery_degradation_cost,
        "unserved_energy_cost": unserved_energy_cost,
        "total_operating_cost": total_operating_cost,

        "constraint_violation_count": len(violations),
        "constraint_violations": "; ".join(violations)
    }


def simulate_schedule(actual_data, dispatch_schedule, initial_battery_energy=None):
    """
    Simulate a complete schedule over the supplied operating data.

    Both DataFrames must contain the same number of hourly observations.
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

        battery_energy = (
            interval_result["battery_energy_end_kwh"]
        )

    return pd.DataFrame(results)


def calculate_simulation_metrics(results):
    """
    Calculate aggregate performance metrics for a simulation.
    """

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
        "maximum_energy_balance_error_kwh": (
            results["energy_balance_error_kwh"].abs().max()
        )
    }


def create_demo_dispatch(actual_data):
    """
    Create a simple grid-and-PV-only dispatch schedule.

    This is a temporary test schedule, not the final rule-based
    baseline or GA optimiser.
    """

    rows = []

    for _, actual in actual_data.iterrows():
        ev_demand = max(
            0.0,
            float(actual["ev_demand_kwh"])
        )

        requested_ev_power = min(
            ev_demand / cfg.TIME_STEP_HOURS,
            cfg.TOTAL_EV_CHARGING_OUTPUT_KW
        )

        ev_ac_demand = (
            requested_ev_power
            * cfg.TIME_STEP_HOURS
            / EV_CHARGER_EFFICIENCY
        )

        pv_available = max(
            0.0,
            float(actual["solar_generation_kwh"])
        )

        grid_import = 0.0

        if int(actual["grid_available"]) == 1:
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

    print(f"Simulation observations: {len(actual_data)}")

    dispatch_schedule = create_demo_dispatch(actual_data)

    results = simulate_schedule(
        actual_data,
        dispatch_schedule
    )

    metrics = calculate_simulation_metrics(results)

    results_path = cfg.RESULTS_DIR / "physical_simulation_results.csv"
    metrics_path = cfg.RESULTS_DIR / "physical_simulation_metrics.csv"

    results.to_csv(results_path, index=False)

    pd.DataFrame(
        [metrics]
    ).to_csv(metrics_path, index=False)

    print("\nSimulation results:")
    print(f"EV demand: {metrics['total_ev_demand_kwh']:.2f} kWh")
    print(f"EV delivered: {metrics['total_ev_delivered_kwh']:.2f} kWh")
    print(f"EV unserved: {metrics['total_ev_unserved_kwh']:.2f} kWh")
    print(f"EV fulfilment: {metrics['ev_fulfilment_percent']:.2f}%")
    print(f"PV generation: {metrics['total_pv_generation_kwh']:.2f} kWh")
    print(f"PV utilised: {metrics['total_pv_used_kwh']:.2f} kWh")
    print(f"Grid import: {metrics['total_grid_import_kwh']:.2f} kWh")
    print(f"Generator energy: {metrics['total_generator_energy_kwh']:.2f} kWh")
    print(f"Final battery energy: {metrics['final_battery_energy_kwh']:.2f} kWh")
    print(f"Total operating cost: {metrics['total_operating_cost']:.2f}")
    print(f"Constraint violations: {metrics['constraint_violations']}")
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
