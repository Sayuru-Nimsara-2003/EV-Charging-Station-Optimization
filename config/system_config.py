from pathlib import Path

# ============================================================
# Project paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "datasets"
MODEL_DIR = BASE_DIR / "ml" / "models"
RESULTS_DIR = BASE_DIR / "results"

for directory in (DATA_DIR, MODEL_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# General simulation configuration
# ============================================================

RANDOM_SEED = 42

SIMULATION_START_DATE = "2026-01-01"

SIMULATION_DAYS = 7
INTERVALS_PER_DAY = 24
SIMULATION_INTERVALS = SIMULATION_DAYS * INTERVALS_PER_DAY

TIME_STEP_HOURS = 1.0

FORECAST_HORIZON = 24


# ============================================================
# Historical dataset configuration
# ============================================================

HISTORICAL_DAYS = 90

TRAIN_DAYS = 60
VALIDATION_DAYS = 15
TEST_DAYS = 15

TRAIN_SAMPLES = TRAIN_DAYS * INTERVALS_PER_DAY
VALIDATION_SAMPLES = VALIDATION_DAYS * INTERVALS_PER_DAY
TEST_SAMPLES = TEST_DAYS * INTERVALS_PER_DAY

TOTAL_HISTORICAL_SAMPLES = (
    TRAIN_SAMPLES
    + VALIDATION_SAMPLES
    + TEST_SAMPLES
)


# ============================================================
# Solar PV configuration
# ============================================================

PV_CAPACITY_KWP = 60.5
PV_INVERTER_CAPACITY_KW = 60.0

PV_SYSTEM_EFFICIENCY = 0.95


# ============================================================
# Battery configuration (Currency: LKR)
# ============================================================

BATTERY_CAPACITY_KWH = 200.0

BATTERY_MIN_ENERGY_KWH = 40.0          # 20% of the total capacity
BATTERY_MAX_ENERGY_KWH = 200.0

BATTERY_INITIAL_ENERGY_KWH = 120.0

BATTERY_MAX_CHARGE_POWER_KW = 100.0
BATTERY_MAX_DISCHARGE_POWER_KW = 100.0

BATTERY_CHARGE_EFFICIENCY = 0.95
BATTERY_DISCHARGE_EFFICIENCY = 0.95

BATTERY_DEGRADATION_COST_PER_KWH = 15.0


# ============================================================
# Grid configuration (CEB / LECO 11 kV / 400 V Bulk Supply)
# ============================================================

GRID_TRANSFORMER_CAPACITY_KVA = 100.0

GRID_POWER_FACTOR = 0.85

GRID_MAX_IMPORT_POWER_KW = 85.0

GRID_EXPORT_ALLOWED = False


# ============================================================
# Diesel generator configuration (Currency: LKR)
# ============================================================

GENERATOR_STANDBY_CAPACITY_KVA = 150.0

GENERATOR_POWER_FACTOR = 0.80

# Provisional simulation assumption, not a verified
# manufacturer prime-rated output.
GENERATOR_PRIME_POWER_KW = 120.0

GENERATOR_MINIMUM_OUTPUT_KW = 24.0

GENERATOR_MINIMUM_OUTPUT_RATIO = (
    GENERATOR_MINIMUM_OUTPUT_KW
    / GENERATOR_PRIME_POWER_KW
)

# Simulation baseline fuel price as of 2026-01-01 (LKR/litre)
GENERATOR_FUEL_PRICE_PER_LITRE = 350.0

GENERATOR_FUEL_CONSUMPTION_LITRES_PER_KWH = 0.30


# ============================================================
# EV charging infrastructure
# ============================================================

DC_CHARGER_COUNT = 1
DC_CHARGER_OUTPUT_POWER_KW = 120.0
DC_CHARGER_EFFICIENCY = 0.94

AC_CHARGER_COUNT = 4
AC_CHARGER_OUTPUT_POWER_KW = 11.0
AC_CHARGER_EFFICIENCY = 0.92

TOTAL_DC_CHARGING_OUTPUT_KW = (
    DC_CHARGER_COUNT * DC_CHARGER_OUTPUT_POWER_KW
)

TOTAL_AC_CHARGING_OUTPUT_KW = (
    AC_CHARGER_COUNT * AC_CHARGER_OUTPUT_POWER_KW
)

TOTAL_EV_CHARGING_OUTPUT_KW = (
    TOTAL_DC_CHARGING_OUTPUT_KW
    + TOTAL_AC_CHARGING_OUTPUT_KW
)

TOTAL_EV_BAYS = 6


# ============================================================
# Electricity tariff configuration (PUCSL EVC-2, Currency: LKR)
# ============================================================
# Applicable to commercial EV charging stations > 42 kVA
# (PUCSL Tariff Schedule effective on 2026-01-01, prior to May 2026 revision).
# Note: PUCSL defines half-hour boundaries (18:30, 22:30, 05:30).
# For hourly intervals (TIME_STEP_HOURS = 1.0), map hours as:
#   - Peak:     18:00 - 22:00 (4 hours)
#   - Day:      06:00 - 18:00 (12 hours)
#   - Off-Peak: 22:00 - 06:00 (8 hours)

GRID_TARIFF_PEAK_PER_KWH = 70.0
GRID_TARIFF_DAY_PER_KWH = 15.0
GRID_TARIFF_OFF_PEAK_PER_KWH = 15.0

# Optional demand & fixed charges (LKR) for full monthly billing evaluation
GRID_MAX_DEMAND_CHARGE_PER_KVA = 1500.0
GRID_FIXED_CHARGE_PER_MONTH = 5000.0
GRID_SSCL_TAX_RATE = 0.025


# ============================================================
# Genetic Algorithm configuration (Tuned C002 Parameters)
# ============================================================

GA_POPULATION_SIZE = 15
GA_MAX_GENERATIONS = 25
GA_STAGNATION_LIMIT = 7

GA_TOURNAMENT_SIZE = 3

GA_CROSSOVER_PROBABILITY = 0.8
GA_MUTATION_PROBABILITY = 0.04

GA_ELITISM_COUNT = 2

GA_CHROMOSOME_HOURS = 24
GA_GENES_PER_HOUR = 6

GA_CHROMOSOME_LENGTH = (
    GA_CHROMOSOME_HOURS * GA_GENES_PER_HOUR
)


# ============================================================
# Scenario-based optimisation configuration
# ============================================================

SCENARIO_COUNT = 5

SCENARIO_PROBABILITY_WEIGHTS = (
    0.20,
    0.20,
    0.20,
    0.20,
    0.20,
)


# ============================================================
# Fitness penalty configuration (Currency: LKR)
# ============================================================

# Soft penalty for unserved EV demand (~7x peak grid tariff in LKR)
UNSERVED_EV_ENERGY_PENALTY_PER_KWH = 500.0

# Hard penalty for violating physical/operational bounds
CONSTRAINT_VIOLATION_PENALTY = 1_000_000.0

# Penalty per kWh if battery ends below starting energy (above Peak 70, below Diesel 105)
TERMINAL_BATTERY_PENALTY_PER_KWH = 75.0


# ============================================================
# Configuration validation
# ============================================================

def validate_configuration():

    assert SIMULATION_INTERVALS == SIMULATION_DAYS * INTERVALS_PER_DAY

    assert TOTAL_HISTORICAL_SAMPLES == 2160

    assert (
        BATTERY_MIN_ENERGY_KWH
        <= BATTERY_INITIAL_ENERGY_KWH
        <= BATTERY_MAX_ENERGY_KWH
    )

    assert BATTERY_MAX_ENERGY_KWH == BATTERY_CAPACITY_KWH

    assert GRID_MAX_IMPORT_POWER_KW <= (
        GRID_TRANSFORMER_CAPACITY_KVA * GRID_POWER_FACTOR
    )

    assert (
        GENERATOR_PRIME_POWER_KW
        <= GENERATOR_STANDBY_CAPACITY_KVA * GENERATOR_POWER_FACTOR
    )

    assert len(SCENARIO_PROBABILITY_WEIGHTS) == SCENARIO_COUNT

    assert abs(sum(SCENARIO_PROBABILITY_WEIGHTS) - 1.0) < 1e-9

    assert GA_ELITISM_COUNT < GA_POPULATION_SIZE

    assert GA_CHROMOSOME_LENGTH == 144

    assert all(
        tariff > 0
        for tariff in (
            GRID_TARIFF_PEAK_PER_KWH,
            GRID_TARIFF_DAY_PER_KWH,
            GRID_TARIFF_OFF_PEAK_PER_KWH,
        )
    )


validate_configuration()
