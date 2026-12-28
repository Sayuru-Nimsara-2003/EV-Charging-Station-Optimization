
import numpy as np
import pandas as pd

from config import system_config as cfg


# ============================================================
# Chromosome configuration
# ============================================================

GENES_PER_HOUR = cfg.GA_GENES_PER_HOUR

GENE_NAMES = [
    "grid_import_kw",
    "battery_charge_kw",
    "battery_discharge_kw",
    "generator_output_kw",
    "generator_on",
    "ev_charging_power_kw"
]

LOWER_BOUNDS = np.zeros(GENES_PER_HOUR, dtype=float)

UPPER_BOUNDS = np.array([
    cfg.GRID_MAX_IMPORT_POWER_KW,
    cfg.BATTERY_MAX_CHARGE_POWER_KW,
    cfg.BATTERY_MAX_DISCHARGE_POWER_KW,
    cfg.GENERATOR_PRIME_POWER_KW,
    1.0,
    cfg.TOTAL_EV_CHARGING_OUTPUT_KW
], dtype=float)

CHROMOSOME_LENGTH = (
    cfg.GA_CHROMOSOME_HOURS * GENES_PER_HOUR
)

AVAILABILITY_COLUMNS = [
    "grid_available",
    "pv_system_available",
    "battery_available",
    "generator_available"
]

CHARGER_AVAILABILITY_COLUMNS = [
    "dc_charger_1_available",
    "ac_charger_1_available",
    "ac_charger_2_available",
    "ac_charger_3_available",
    "ac_charger_4_available"
]


# ============================================================
# Configuration validation
# ============================================================

def validate_configuration():

    if GENES_PER_HOUR != len(GENE_NAMES):
        raise ValueError(
            "GA_GENES_PER_HOUR does not match the gene definition."
        )

    if not np.all(np.isfinite(UPPER_BOUNDS)):
        raise ValueError("Chromosome bounds must be finite.")

    if np.any(UPPER_BOUNDS <= LOWER_BOUNDS):
        raise ValueError(
            "All chromosome upper bounds must exceed lower bounds."
        )

    if cfg.GA_CHROMOSOME_HOURS < 1:
        raise ValueError("Chromosome horizon must be positive.")

    if (
        not np.isfinite(cfg.GENERATOR_MINIMUM_OUTPUT_KW)
        or cfg.GENERATOR_MINIMUM_OUTPUT_KW <= 0
        or cfg.GENERATOR_MINIMUM_OUTPUT_KW
        > cfg.GENERATOR_PRIME_POWER_KW
    ):
        raise ValueError(
            "Invalid generator minimum or prime power configuration."
        )

    if not 0 < cfg.BATTERY_CHARGE_EFFICIENCY <= 1:
        raise ValueError("Invalid battery charging efficiency.")

    if not 0 < cfg.BATTERY_DISCHARGE_EFFICIENCY <= 1:
        raise ValueError("Invalid battery discharging efficiency.")

    if (
        not np.isfinite(cfg.TIME_STEP_HOURS)
        or cfg.TIME_STEP_HOURS <= 0
    ):
        raise ValueError("TIME_STEP_HOURS must be positive and finite.")


validate_configuration()


# ============================================================
# Chromosome validation
# ============================================================

def validate_chromosome(chromosome, expected_horizon=None):

    try:
        chromosome = np.asarray(chromosome, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Chromosome must contain numeric values.")

    if chromosome.ndim != 1:
        raise ValueError(
            "Chromosome must be a one-dimensional array."
        )

    if (
        len(chromosome) == 0
        or len(chromosome) % GENES_PER_HOUR != 0
    ):
        raise ValueError(
            f"Chromosome length must be a positive multiple "
            f"of {GENES_PER_HOUR}."
        )

    if not np.all(np.isfinite(chromosome)):
        raise ValueError(
            "Chromosome contains non-finite values."
        )

    horizon_hours = len(chromosome) // GENES_PER_HOUR

    if expected_horizon is not None:

        if (
            not isinstance(expected_horizon, (int, np.integer))
            or expected_horizon < 1
        ):
            raise ValueError(
                "Expected horizon must be a positive integer."
            )

        if horizon_hours != expected_horizon:
            raise ValueError(
                f"Expected {expected_horizon} hours, "
                f"received {horizon_hours} hours."
            )

    return chromosome


# ============================================================
# Availability validation
# ============================================================

def prepare_availability(availability, horizon_hours):

    if availability is None:
        return pd.DataFrame(
            1.0,
            index=range(horizon_hours),
            columns=AVAILABILITY_COLUMNS + CHARGER_AVAILABILITY_COLUMNS
        )

    if not isinstance(availability, pd.DataFrame):
        raise TypeError(
            "Availability must be supplied as a pandas DataFrame."
        )

    if len(availability) != horizon_hours:
        raise ValueError(
            "Availability length must match optimisation horizon."
        )

    available = availability.reset_index(drop=True).copy()

    required_columns = (
        AVAILABILITY_COLUMNS + CHARGER_AVAILABILITY_COLUMNS
    )

    for column in required_columns:

        if column not in available.columns:
            available[column] = 1.0

    try:
        values = available[required_columns].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Availability values must be numeric.")

    if (
        not np.all(np.isfinite(values))
        or not np.all(np.isin(values, [0, 1]))
    ):
        raise ValueError(
            "Availability values must be binary and finite."
        )

    return available


# ============================================================
# Chromosome repair
# ============================================================

def repair_chromosome(chromosome, availability=None, forecast=None):

    chromosome = validate_chromosome(chromosome).copy()

    horizon_hours = len(chromosome) // GENES_PER_HOUR

    hourly_genes = chromosome.reshape(
        horizon_hours,
        GENES_PER_HOUR
    )

    hourly_genes = np.clip(
        hourly_genes,
        LOWER_BOUNDS,
        UPPER_BOUNDS
    )

    avail_df = None

    if availability is not None:
        avail_df = prepare_availability(
            availability,
            horizon_hours
        )

    forecast_df = None
    if forecast is not None:
        forecast_df = forecast.reset_index(drop=True)

    for hour in range(horizon_hours):

        if avail_df is not None:

            if avail_df.loc[hour, "grid_available"] == 0:
                hourly_genes[hour, 0] = 0.0

            if avail_df.loc[hour, "battery_available"] == 0:
                hourly_genes[hour, 1] = 0.0
                hourly_genes[hour, 2] = 0.0

            if avail_df.loc[hour, "generator_available"] == 0:
                hourly_genes[hour, 3] = 0.0
                hourly_genes[hour, 4] = 0.0

            if not any(
                avail_df.loc[hour, column] == 1
                for column in CHARGER_AVAILABILITY_COLUMNS
            ):
                hourly_genes[hour, 5] = 0.0

        # Generator consistency
        generator_output = hourly_genes[hour, 3]
        generator_on = hourly_genes[hour, 4] >= 0.5

        if not generator_on or generator_output <= 0:

            hourly_genes[hour, 3] = 0.0
            hourly_genes[hour, 4] = 0.0

        else:

            hourly_genes[hour, 3] = np.clip(
                generator_output,
                cfg.GENERATOR_MINIMUM_OUTPUT_KW,
                cfg.GENERATOR_PRIME_POWER_KW
            )

            hourly_genes[hour, 4] = 1.0

        # Battery operating mode
        charge = hourly_genes[hour, 1]
        discharge = hourly_genes[hour, 2]

        if charge > 0 and discharge > 0:

            if charge >= discharge:
                hourly_genes[hour, 2] = 0.0
            else:
                hourly_genes[hour, 1] = 0.0

        # Forecast-aware EV charging & power-balance clipping
        if forecast_df is not None and hour < len(forecast_df):

            pv_available = True
            if avail_df is not None and "pv_system_available" in avail_df.columns:
                pv_available = int(avail_df.loc[hour, "pv_system_available"]) == 1

            pv_power = (
                float(forecast_df.loc[hour, "solar_generation_forecast_kwh"]) / cfg.TIME_STEP_HOURS
                if pv_available
                else 0.0
            )

            ev_demand_power = float(forecast_df.loc[hour, "ev_demand_forecast_kwh"]) / cfg.TIME_STEP_HOURS

            if avail_df is not None:
                max_charger_cap = (
                    int(avail_df.loc[hour, "dc_charger_1_available"]) * cfg.DC_CHARGER_1_POWER_KW
                    + int(avail_df.loc[hour, "dc_charger_2_available"]) * cfg.DC_CHARGER_2_POWER_KW
                    + int(avail_df.loc[hour, "ac_charger_1_available"]) * cfg.AC_CHARGER_1_POWER_KW
                    + int(avail_df.loc[hour, "ac_charger_2_available"]) * cfg.AC_CHARGER_2_POWER_KW
                    + int(avail_df.loc[hour, "ac_charger_3_available"]) * cfg.AC_CHARGER_3_POWER_KW
                )
            else:
                max_charger_cap = cfg.TOTAL_EV_CHARGING_OUTPUT_KW

            # Match EV charging power to forecast demand up to available charger capacity
            hourly_genes[hour, 5] = min(ev_demand_power, max_charger_cap)

            # Cap generator & grid import so non-PV supply never exceeds (EV load + battery charge)
            max_non_pv_supply = hourly_genes[hour, 5] + hourly_genes[hour, 1]

            if hourly_genes[hour, 4] == 1.0:
                needed_gen = max(0.0, max_non_pv_supply - pv_power)
                if needed_gen < cfg.GENERATOR_MINIMUM_OUTPUT_KW:
                    hourly_genes[hour, 3] = 0.0
                    hourly_genes[hour, 4] = 0.0
                else:
                    hourly_genes[hour, 3] = min(hourly_genes[hour, 3], needed_gen)

            remaining_deficit = max(
                0.0,
                max_non_pv_supply - pv_power - hourly_genes[hour, 3] - hourly_genes[hour, 2]
            )
            hourly_genes[hour, 0] = min(hourly_genes[hour, 0], remaining_deficit)

    return hourly_genes.flatten()



# ============================================================
# Random chromosome generation
# ============================================================

def create_random_chromosome(
    rng=None,
    horizon_hours=None,
    availability=None,
    forecast=None
):

    if rng is None:
        rng = np.random.default_rng()

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator.")

    if horizon_hours is None:
        horizon_hours = cfg.GA_CHROMOSOME_HOURS

    if (
        not isinstance(horizon_hours, (int, np.integer))
        or horizon_hours < 1
    ):
        raise ValueError(
            "Optimisation horizon must be a positive integer."
        )

    chromosome = np.zeros(
        horizon_hours * GENES_PER_HOUR,
        dtype=float
    )

    hourly_genes = chromosome.reshape(
        horizon_hours,
        GENES_PER_HOUR
    )

    for hour in range(horizon_hours):

        hourly_genes[hour, 0] = rng.uniform(
            0.0,
            cfg.GRID_MAX_IMPORT_POWER_KW
        )

        if rng.random() < 0.5:

            hourly_genes[hour, 1] = rng.uniform(
                0.0,
                cfg.BATTERY_MAX_CHARGE_POWER_KW
            )

        else:

            hourly_genes[hour, 2] = rng.uniform(
                0.0,
                cfg.BATTERY_MAX_DISCHARGE_POWER_KW
            )

        if rng.random() < 0.25:

            hourly_genes[hour, 4] = 1.0

            hourly_genes[hour, 3] = rng.uniform(
                cfg.GENERATOR_MINIMUM_OUTPUT_KW,
                cfg.GENERATOR_PRIME_POWER_KW
            )

        hourly_genes[hour, 5] = rng.uniform(
            0.0,
            cfg.TOTAL_EV_CHARGING_OUTPUT_KW
        )

    return repair_chromosome(
        chromosome,
        availability=availability,
        forecast=forecast
    )


# ============================================================
# Heuristic candidate generation
# ============================================================

def create_heuristic_chromosome(
    strategy,
    solar,
    demand,
    availability,
    initial_battery_energy_kwh,
    rng
):

    horizon_hours = len(solar)
    dt = cfg.TIME_STEP_HOURS

    chromosome = np.zeros(
        (horizon_hours, GENES_PER_HOUR),
        dtype=float
    )

    battery_energy = initial_battery_energy_kwh

    grid_avail = availability["grid_available"].to_numpy(dtype=int)

    for hour in range(horizon_hours):

        pv_power = (
            solar[hour] / dt
            if availability.loc[hour, "pv_system_available"] == 1
            else 0.0
        )

        ev_power = min(
            cfg.TOTAL_EV_CHARGING_OUTPUT_KW,
            demand[hour] / dt
        )

        # Do not request EV charging when all chargers are unavailable.
        charger_columns = [
            column
            for column in CHARGER_AVAILABILITY_COLUMNS
            if column in availability.columns
        ]

        if charger_columns and not any(
            availability.loc[hour, column] == 1
            for column in charger_columns
        ):
            ev_power = 0.0

        if strategy == "grid":

            # Grid-dominant: PV is used, battery and generator remain idle.
            residual = max(0.0, ev_power - pv_power)

            if grid_avail[hour] == 1:
                chromosome[hour, 0] = min(
                    cfg.GRID_MAX_IMPORT_POWER_KW,
                    residual
                )

        elif strategy == "pv_battery":

            # PV/battery-aware: use PV, charge from surplus,
            # and discharge when PV is insufficient.
            residual = max(0.0, ev_power - pv_power)

            if availability.loc[hour, "battery_available"] == 1:

                if pv_power > ev_power:

                    charge_power = min(
                        cfg.BATTERY_MAX_CHARGE_POWER_KW,
                        (pv_power - ev_power),
                        max(
                            0.0,
                            (
                                cfg.BATTERY_CAPACITY_KWH
                                - battery_energy
                            ) / (
                                cfg.BATTERY_CHARGE_EFFICIENCY * dt
                            )
                        )
                    )

                    chromosome[hour, 1] = charge_power

                    battery_energy += (
                        charge_power
                        * cfg.BATTERY_CHARGE_EFFICIENCY
                        * dt
                    )

                elif residual > 0:

                    discharge_power = min(
                        cfg.BATTERY_MAX_DISCHARGE_POWER_KW,
                        residual,
                        max(
                            0.0,
                            (
                                battery_energy
                                - cfg.BATTERY_MIN_ENERGY_KWH
                            ) * cfg.BATTERY_DISCHARGE_EFFICIENCY / dt
                        )
                    )

                    chromosome[hour, 2] = discharge_power

                    battery_energy -= (
                        discharge_power
                        / cfg.BATTERY_DISCHARGE_EFFICIENCY
                        * dt
                    )

            residual = max(
                0.0,
                ev_power - pv_power - chromosome[hour, 2]
            )

            if grid_avail[hour] == 1:
                chromosome[hour, 0] = min(
                    cfg.GRID_MAX_IMPORT_POWER_KW,
                    residual
                )

        elif strategy == "generator":

            # Grid and PV are used first; generator supplies
            # the remaining demand when it can operate.
            residual = max(0.0, ev_power - pv_power)

            if grid_avail[hour] == 1:

                grid_power = min(
                    cfg.GRID_MAX_IMPORT_POWER_KW,
                    residual
                )

                chromosome[hour, 0] = grid_power

            else:
                grid_power = 0.0

            remaining = max(0.0, residual - grid_power)

            if (
                availability.loc[hour, "generator_available"] == 1
                and remaining >= cfg.GENERATOR_MINIMUM_OUTPUT_KW
            ):

                generator_power = min(
                    cfg.GENERATOR_PRIME_POWER_KW,
                    remaining
                )

                if generator_power >= cfg.GENERATOR_MINIMUM_OUTPUT_KW:
                    chromosome[hour, 3] = generator_power
                    chromosome[hour, 4] = 1.0

        elif strategy == "outage_prep":

            # Pre-charge battery aggressively from PV + grid ahead of any
            # upcoming grid outage, then discharge battery + generator
            # during outage.
            upcoming_outage = bool(
                hour + 1 < horizon_hours
                and np.any(grid_avail[hour + 1:] == 0)
            )

            batt_ok = (
                availability.loc[hour, "battery_available"] == 1
            )

            if grid_avail[hour] == 1:

                base_grid = min(
                    cfg.GRID_MAX_IMPORT_POWER_KW,
                    max(0.0, ev_power - pv_power)
                )

                extra_grid = max(
                    0.0,
                    cfg.GRID_MAX_IMPORT_POWER_KW - base_grid
                )

                surplus_pv = max(0.0, pv_power - ev_power)

                if upcoming_outage and batt_ok:

                    max_charge_cap = max(
                        0.0,
                        (
                            cfg.BATTERY_CAPACITY_KWH
                            - battery_energy
                        ) / (
                            cfg.BATTERY_CHARGE_EFFICIENCY * dt
                        )
                    )

                    charge_power = min(
                        cfg.BATTERY_MAX_CHARGE_POWER_KW,
                        surplus_pv + extra_grid,
                        max_charge_cap
                    )

                    grid_needed_for_charge = max(
                        0.0,
                        charge_power - surplus_pv
                    )

                    chromosome[hour, 0] = min(
                        cfg.GRID_MAX_IMPORT_POWER_KW,
                        base_grid + grid_needed_for_charge
                    )

                    chromosome[hour, 1] = charge_power

                    battery_energy += (
                        charge_power
                        * cfg.BATTERY_CHARGE_EFFICIENCY
                        * dt
                    )

                else:

                    chromosome[hour, 0] = base_grid

                    if batt_ok and surplus_pv > 0:

                        charge_power = min(
                            cfg.BATTERY_MAX_CHARGE_POWER_KW,
                            surplus_pv,
                            max(
                                0.0,
                                (
                                    cfg.BATTERY_CAPACITY_KWH
                                    - battery_energy
                                ) / (
                                    cfg.BATTERY_CHARGE_EFFICIENCY * dt
                                )
                            )
                        )

                        chromosome[hour, 1] = charge_power

                        battery_energy += (
                            charge_power
                            * cfg.BATTERY_CHARGE_EFFICIENCY
                            * dt
                        )

            else:

                # Grid outage: discharge battery first,
                # then use diesel generator.
                residual = max(0.0, ev_power - pv_power)

                discharge_power = 0.0

                if batt_ok and residual > 0:

                    discharge_power = min(
                        cfg.BATTERY_MAX_DISCHARGE_POWER_KW,
                        residual,
                        max(
                            0.0,
                            (
                                battery_energy
                                - cfg.BATTERY_MIN_ENERGY_KWH
                            ) * cfg.BATTERY_DISCHARGE_EFFICIENCY / dt
                        )
                    )

                    chromosome[hour, 2] = discharge_power

                    battery_energy -= (
                        discharge_power
                        / cfg.BATTERY_DISCHARGE_EFFICIENCY
                        * dt
                    )

                remaining = max(
                    0.0,
                    residual - discharge_power
                )

                if (
                    availability.loc[hour, "generator_available"] == 1
                    and remaining >= cfg.GENERATOR_MINIMUM_OUTPUT_KW
                ):

                    chromosome[hour, 3] = min(
                        cfg.GENERATOR_PRIME_POWER_KW,
                        remaining
                    )

                    chromosome[hour, 4] = 1.0

        chromosome[hour, 5] = ev_power

    # Add modest variation so candidates within each strategy
    # are not identical.
    perturbation = rng.normal(
        loc=0.0,
        scale=0.06,
        size=chromosome.shape
    )

    chromosome[:, [0, 1, 2, 3, 5]] *= (
        1.0 + perturbation[:, [0, 1, 2, 3, 5]]
    )

    chromosome[:, 4] = np.where(
        chromosome[:, 4] >= 0.5,
        1.0,
        0.0
    )

    return repair_chromosome(
        chromosome.flatten(),
        availability=availability
    )


# ============================================================
# Hybrid initial population
# ============================================================

def create_initial_population(
    population_size,
    forecast=None,
    initial_battery_energy_kwh=None,
    availability=None,
    rng=None,
    horizon_hours=None
):

    if (
        not isinstance(population_size, (int, np.integer))
        or population_size < 1
    ):
        raise ValueError("Population size must be a positive integer.")

    if rng is None:
        rng = np.random.default_rng()

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator.")

    if horizon_hours is None:
        horizon_hours = cfg.GA_CHROMOSOME_HOURS

    if (
        not isinstance(horizon_hours, (int, np.integer))
        or horizon_hours < 1
    ):
        raise ValueError("Horizon must be a positive integer.")

    if initial_battery_energy_kwh is None:
        initial_battery_energy_kwh = cfg.BATTERY_INITIAL_ENERGY_KWH

    try:
        initial_battery_energy_kwh = float(
            initial_battery_energy_kwh
        )
    except (TypeError, ValueError):
        raise ValueError("Initial battery energy must be numeric.")

    if (
        not np.isfinite(initial_battery_energy_kwh)
        or not cfg.BATTERY_MIN_ENERGY_KWH
        <= initial_battery_energy_kwh
        <= cfg.BATTERY_CAPACITY_KWH
    ):
        raise ValueError("Invalid initial battery energy.")

    # Without a forecast, retain random initialisation.
    if forecast is None:

        available = (
            prepare_availability(availability, horizon_hours)
            if availability is not None
            else None
        )

        return np.asarray([
            create_random_chromosome(
                rng=rng,
                horizon_hours=horizon_hours,
                availability=available
            )
            for _ in range(population_size)
        ])

    if not isinstance(forecast, pd.DataFrame):
        raise TypeError("Forecast must be a pandas DataFrame.")

    required_columns = [
        "solar_generation_kwh",
        "ev_demand_kwh"
    ]

    missing = [
        column
        for column in required_columns
        if column not in forecast.columns
    ]

    if missing:
        raise ValueError(f"Forecast missing columns: {missing}")

    if len(forecast) != horizon_hours:
        raise ValueError(
            "Forecast length must match optimisation horizon."
        )

    try:
        forecast_values = forecast[
            required_columns
        ].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Forecast values must be numeric.")

    if (
        not np.all(np.isfinite(forecast_values))
        or np.any(forecast_values < 0)
    ):
        raise ValueError(
            "Forecast values must be finite and non-negative."
        )

    solar = forecast["solar_generation_kwh"].to_numpy(dtype=float)
    demand = forecast["ev_demand_kwh"].to_numpy(dtype=float)

    if availability is None:
        availability = forecast

    available = prepare_availability(
        availability,
        horizon_hours
    )

    # 40% random, 15% grid, 15% PV/battery,
    # 15% generator, 15% outage_prep.
    random_count = int(population_size * 0.40)
    grid_count = int(population_size * 0.15)
    battery_count = int(population_size * 0.15)
    generator_count = int(population_size * 0.15)

    outage_prep_count = (
        population_size
        - random_count
        - grid_count
        - battery_count
        - generator_count
    )

    population = []

    for _ in range(random_count):

        population.append(
            create_random_chromosome(
                rng=rng,
                horizon_hours=horizon_hours,
                availability=available
            )
        )

    strategies = (
        ["grid"] * grid_count
        + ["pv_battery"] * battery_count
        + ["generator"] * generator_count
        + ["outage_prep"] * outage_prep_count
    )

    rng.shuffle(strategies)

    for strategy in strategies:

        population.append(
            create_heuristic_chromosome(
                strategy=strategy,
                solar=solar,
                demand=demand,
                availability=available,
                initial_battery_energy_kwh=initial_battery_energy_kwh,
                rng=rng
            )
        )

    return np.asarray(population[:population_size])


# ============================================================
# Chromosome decoding
# ============================================================

def decode_chromosome(chromosome, availability=None):

    chromosome = repair_chromosome(
        chromosome,
        availability=availability
    )

    horizon_hours = len(chromosome) // GENES_PER_HOUR

    hourly_genes = chromosome.reshape(
        horizon_hours,
        GENES_PER_HOUR
    )

    dispatch_schedule = pd.DataFrame(
        hourly_genes,
        columns=GENE_NAMES
    )

    dispatch_schedule["generator_on"] = (
        dispatch_schedule["generator_on"].astype(int)
    )

    return dispatch_schedule


# ============================================================
# Chromosome encoding
# ============================================================

def encode_dispatch(dispatch_schedule, availability=None):

    if not isinstance(dispatch_schedule, pd.DataFrame):
        raise TypeError("Dispatch schedule must be a pandas DataFrame.")

    if dispatch_schedule.empty:
        raise ValueError(
            "Dispatch schedule must contain at least one interval."
        )

    missing_columns = [
        column
        for column in GENE_NAMES
        if column not in dispatch_schedule.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dispatch columns: {missing_columns}"
        )

    try:
        chromosome = dispatch_schedule[
            GENE_NAMES
        ].to_numpy(dtype=float).flatten()
    except (TypeError, ValueError):
        raise ValueError(
            "Dispatch schedule must contain numeric gene values."
        )

    return repair_chromosome(
        chromosome,
        availability=availability
    )


# ============================================================
# Chromosome information
# ============================================================

def get_chromosome_summary(chromosome, availability=None):

    chromosome = validate_chromosome(chromosome)

    dispatch = decode_chromosome(
        chromosome,
        availability=availability
    )

    return {
        "chromosome_length": len(chromosome),
        "horizon_hours": len(dispatch),

        "grid_import_total_kwh": (
            dispatch["grid_import_kw"].sum()
            * cfg.TIME_STEP_HOURS
        ),

        "battery_charge_total_kwh": (
            dispatch["battery_charge_kw"].sum()
            * cfg.TIME_STEP_HOURS
        ),

        "battery_discharge_total_kwh": (
            dispatch["battery_discharge_kw"].sum()
            * cfg.TIME_STEP_HOURS
        ),

        "generator_energy_total_kwh": (
            dispatch["generator_output_kw"].sum()
            * cfg.TIME_STEP_HOURS
        ),

        "generator_operating_hours": (
            dispatch["generator_on"].sum()
        ),

        "ev_requested_total_kwh": (
            dispatch["ev_charging_power_kw"].sum()
            * cfg.TIME_STEP_HOURS
        )
    }
