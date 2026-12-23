
import numpy as np
import pandas as pd

from ga.chromosome import create_random_chromosome
from ga.fitness import (
    create_forecast_scenarios,
    evaluate_chromosome
)
from config import system_config as cfg


# ============================================================
# Load a forecast
# ============================================================

# Replace this section with your actual forecast generation
# if you already have a forecast DataFrame in your notebook.

forecast = pd.DataFrame({
    "timestamp": pd.date_range(
        start="2026-04-01 00:00:00",
        periods=24,
        freq="h"
    ),
    "solar_generation_forecast_kwh": [
        0, 0, 0, 0, 0, 2, 12, 30,
        45, 55, 58, 60, 58, 55, 45,
        30, 15, 5, 0, 0, 0, 0, 0, 0
    ],
    "ev_demand_forecast_kwh": [
        35, 30, 25, 20, 20, 25, 35, 50,
        65, 75, 80, 85, 90, 85, 80,
        90, 100, 110, 115, 105, 85, 65, 50, 40
    ]
})

# Tariff periods based on the configured schedule:
# Day: 06:00-18:00
# Peak: 18:00-22:00
# Off-peak: 22:00-06:00

tariff_periods = []

for timestamp in forecast["timestamp"]:
    hour = timestamp.hour

    if 18 <= hour < 22:
        tariff_periods.append("peak")
    elif 6 <= hour < 18:
        tariff_periods.append("day")
    else:
        tariff_periods.append("off_peak")


# Assume the grid is initially available throughout
# this planned scheduling horizon.
grid_availability = np.ones(24, dtype=int)


# ============================================================
# Generate scenarios
# ============================================================

scenarios = create_forecast_scenarios(
    forecast=forecast,
    tariff_periods=tariff_periods,
    grid_availability=grid_availability
)

print("Number of scenarios:", len(scenarios))

for i, scenario in enumerate(scenarios):
    print(
        f"Scenario {i + 1}: "
        f"Solar={scenario['solar_generation_kwh'].sum():.2f} kWh, "
        f"EV demand={scenario['ev_demand_kwh'].sum():.2f} kWh"
    )


# ============================================================
# Evaluate a random chromosome
# ============================================================

rng = np.random.default_rng(cfg.RANDOM_SEED)

chromosome = create_random_chromosome(rng)

evaluation = evaluate_chromosome(
    chromosome=chromosome,
    scenarios=scenarios,
    initial_battery_energy=cfg.BATTERY_INITIAL_ENERGY_KWH
)


# ============================================================
# Display results
# ============================================================

print("\n" + "=" * 60)
print("GA FITNESS EVALUATION")
print("=" * 60)

print("Fitness:", evaluation["fitness"])
print(
    "Weighted operating cost:",
    evaluation["weighted_operating_cost"]
)
print(
    "Weighted unserved EV energy:",
    evaluation["weighted_unserved_ev_kwh"]
)

print("\nScenario results:")

for i, result in enumerate(evaluation["scenario_results"]):
    print(f"\nScenario {i + 1}")
    print("Fitness:", result["fitness"])
    print("Operating cost:", result["operating_cost"])
    print(
        "Constraint violations:",
        result["constraint_violations"]
    )
    print("Unserved EV energy:", result["unserved_ev_kwh"])
    print(
        "Final battery energy:",
        result["final_battery_energy_kwh"]
    )

print("\nFitness evaluation completed.")
