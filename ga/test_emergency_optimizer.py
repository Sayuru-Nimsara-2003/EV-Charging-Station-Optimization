
import numpy as np
import pandas as pd

from config import system_config as cfg
from ga.chromosome import create_random_chromosome
from ga.fitness import create_forecast_scenarios
from ga.optimizer import optimize_dispatch


# ============================================================
# Create a one-hour emergency forecast
# ============================================================

forecast = pd.DataFrame({
    "timestamp": [pd.Timestamp("2026-01-01 12:00:00")],
    "solar_generation_forecast_kwh": [25.0],
    "ev_demand_forecast_kwh": [70.0]
})

tariff_periods = ["day"]

# Simulate a complete grid outage.
grid_availability = [0]

scenarios = create_forecast_scenarios(
    forecast=forecast,
    tariff_periods=tariff_periods,
    grid_availability=grid_availability
)


# ============================================================
# Run emergency optimisation
# ============================================================

result = optimize_dispatch(
    scenarios=scenarios,
    population_size=10,
    max_generations=3,
    initial_battery_energy=120.0,
    random_seed=42,
    verbose=True,
    horizon_hours=1
)


# ============================================================
# Validate results
# ============================================================

print("\nEmergency optimisation validation")
print("=" * 50)

print("Planning horizon:", result["horizon_hours"])
print("Chromosome length:", len(result["best_chromosome"]))
print("Dispatch shape:", result["best_dispatch"].shape)
print("Best fitness:", result["best_fitness"])

assert result["horizon_hours"] == 1
assert len(result["best_chromosome"]) == 6
assert result["best_dispatch"].shape == (1, 6)

print("\nEmergency optimisation test passed.")
