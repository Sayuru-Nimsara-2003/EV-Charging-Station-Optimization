
import numpy as np
import pandas as pd

from config import system_config as cfg


# ============================================================
# Chromosome configuration
# ============================================================

GENES_PER_HOUR = cfg.GA_GENES_PER_HOUR
CHROMOSOME_LENGTH = cfg.GA_CHROMOSOME_LENGTH

GENE_NAMES = [
    "grid_import_kw",
    "battery_charge_kw",
    "battery_discharge_kw",
    "generator_output_kw",
    "generator_on",
    "ev_charging_power_kw"
]

LOWER_BOUNDS = np.array([
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
], dtype=float)

UPPER_BOUNDS = np.array([
    cfg.GRID_MAX_IMPORT_POWER_KW,
    cfg.BATTERY_MAX_CHARGE_POWER_KW,
    cfg.BATTERY_MAX_DISCHARGE_POWER_KW,
    cfg.GENERATOR_PRIME_POWER_KW,
    1.0,
    cfg.TOTAL_EV_CHARGING_OUTPUT_KW
], dtype=float)


# ============================================================
# Chromosome validation
# ============================================================

def validate_chromosome(chromosome):
    """
    Validate chromosome dimensions and numerical values.
    """

    chromosome = np.asarray(chromosome, dtype=float)

    if chromosome.ndim != 1:
        raise ValueError("Chromosome must be a one-dimensional array.")

    if len(chromosome) != CHROMOSOME_LENGTH:
        raise ValueError(
            f"Expected chromosome length {CHROMOSOME_LENGTH}, "
            f"received {len(chromosome)}."
        )

    if not np.all(np.isfinite(chromosome)):
        raise ValueError("Chromosome contains non-finite values.")

    return chromosome


# ============================================================
# Chromosome repair
# ============================================================

def repair_chromosome(chromosome):
    """
    Repair a chromosome by enforcing gene bounds and
    basic equipment operating restrictions.

    Dynamic battery energy constraints and scenario-specific
    restrictions are evaluated by the physical simulator.
    """

    chromosome = validate_chromosome(chromosome).copy()

    hourly_genes = chromosome.reshape(
        cfg.GA_CHROMOSOME_HOURS,
        GENES_PER_HOUR
    )

    # --------------------------------------------------------
    # Enforce gene bounds
    # --------------------------------------------------------

    hourly_genes = np.clip(
        hourly_genes,
        LOWER_BOUNDS,
        UPPER_BOUNDS
    )

    # --------------------------------------------------------
    # Generator operating restrictions
    # --------------------------------------------------------

    for hour in range(cfg.GA_CHROMOSOME_HOURS):

        generator_output = hourly_genes[hour, 3]
        generator_on = int(
            hourly_genes[hour, 4] >= 0.5
        )

        if generator_on == 0:
            hourly_genes[hour, 3] = 0.0

        elif generator_output > 0:
            hourly_genes[hour, 3] = max(
                generator_output,
                cfg.GENERATOR_MINIMUM_OUTPUT_KW
            )

            hourly_genes[hour, 3] = min(
                hourly_genes[hour, 3],
                cfg.GENERATOR_PRIME_POWER_KW
            )

        else:
            hourly_genes[hour, 4] = 0.0

        hourly_genes[hour, 4] = generator_on if (
            hourly_genes[hour, 3] > 0
        ) else 0.0

    # --------------------------------------------------------
    # Prevent simultaneous battery charging/discharging
    # --------------------------------------------------------

    for hour in range(cfg.GA_CHROMOSOME_HOURS):

        charge = hourly_genes[hour, 1]
        discharge = hourly_genes[hour, 2]

        if charge > 0 and discharge > 0:

            if charge >= discharge:
                hourly_genes[hour, 2] = 0.0
            else:
                hourly_genes[hour, 1] = 0.0

    return hourly_genes.flatten()


# ============================================================
# Random chromosome generation
# ============================================================

def create_random_chromosome(rng=None):
    """
    Generate a random feasible chromosome with respect to
    static gene bounds and basic equipment restrictions.
    """

    if rng is None:
        rng = np.random.default_rng()

    chromosome = np.zeros(
        CHROMOSOME_LENGTH,
        dtype=float
    )

    hourly_genes = chromosome.reshape(
        cfg.GA_CHROMOSOME_HOURS,
        GENES_PER_HOUR
    )

    for hour in range(cfg.GA_CHROMOSOME_HOURS):

        hourly_genes[hour, 0] = rng.uniform(
            0.0,
            cfg.GRID_MAX_IMPORT_POWER_KW
        )

        # Randomly choose battery charging or discharging.
        if rng.random() < 0.5:

            hourly_genes[hour, 1] = rng.uniform(
                0.0,
                cfg.BATTERY_MAX_CHARGE_POWER_KW
            )

            hourly_genes[hour, 2] = 0.0

        else:

            hourly_genes[hour, 1] = 0.0

            hourly_genes[hour, 2] = rng.uniform(
                0.0,
                cfg.BATTERY_MAX_DISCHARGE_POWER_KW
            )

        # Generator operating decision.
        if rng.random() < 0.25:

            hourly_genes[hour, 4] = 1.0

            hourly_genes[hour, 3] = rng.uniform(
                cfg.GENERATOR_MINIMUM_OUTPUT_KW,
                cfg.GENERATOR_PRIME_POWER_KW
            )

        else:

            hourly_genes[hour, 4] = 0.0
            hourly_genes[hour, 3] = 0.0

        hourly_genes[hour, 5] = rng.uniform(
            0.0,
            cfg.TOTAL_EV_CHARGING_OUTPUT_KW
        )

    return repair_chromosome(chromosome)


# ============================================================
# Chromosome decoding
# ============================================================

def decode_chromosome(chromosome):
    """
    Convert a 144-gene chromosome into the dispatch DataFrame
    required by simulation.simulate_schedule().
    """

    chromosome = repair_chromosome(chromosome)

    hourly_genes = chromosome.reshape(
        cfg.GA_CHROMOSOME_HOURS,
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

def encode_dispatch(dispatch_schedule):
    """
    Convert a dispatch DataFrame into a chromosome.
    """

    if len(dispatch_schedule) != cfg.GA_CHROMOSOME_HOURS:
        raise ValueError(
            f"Dispatch schedule must contain exactly "
            f"{cfg.GA_CHROMOSOME_HOURS} hourly observations."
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

    chromosome = dispatch_schedule[
        GENE_NAMES
    ].to_numpy(dtype=float).flatten()

    return repair_chromosome(chromosome)


# ============================================================
# Chromosome information
# ============================================================

def get_chromosome_summary(chromosome):
    """
    Return basic statistics for a chromosome.
    """

    dispatch = decode_chromosome(chromosome)

    return {
        "chromosome_length": len(chromosome),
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
