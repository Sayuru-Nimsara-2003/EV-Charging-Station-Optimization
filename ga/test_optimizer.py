
import numpy as np
import pandas as pd

from config import system_config as cfg
from ga.fitness import create_forecast_scenarios
from ga.optimizer import optimize_dispatch


# ============================================================
# Example 24-hour forecast
# ============================================================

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


# ============================================================
# Tariff and grid availability
# ============================================================

tariff_periods = []

for timestamp in forecast["timestamp"]:
    hour = timestamp.hour

    if 18 <= hour < 22:
        tariff_periods.append("peak")
    elif 6 <= hour < 18:
        tariff_periods.append("day")
    else:
        tariff_periods.append("off_peak")

grid_availability = np.ones(24, dtype=int)


# ============================================================
# Create five scenarios
# ============================================================

scenarios = create_forecast_scenarios(
    forecast=forecast,
    tariff_periods=tariff_periods,
    grid_availability=grid_availability
)


# ============================================================
# Run a small optimisation test
# ============================================================

result = optimize_dispatch(
    scenarios=scenarios,
    population_size=10,
    max_generations=3,
    initial_battery_energy=cfg.BATTERY_INITIAL_ENERGY_KWH,
    random_seed=cfg.RANDOM_SEED,
    verbose=True
)


# ============================================================
# Display results
# ============================================================

print("\nOptimised dispatch preview:")
print(result["best_dispatch"].head())

print("\nOptimisation summary:")
print("Best fitness:", result["best_fitness"])
print("Generations:", result["generations_completed"])
print("Dispatch shape:", result["best_dispatch"].shape)

print("\nGA optimisation test completed.")
