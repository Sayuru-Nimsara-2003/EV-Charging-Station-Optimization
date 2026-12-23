
import numpy as np
import pandas as pd

from pathlib import Path

from config import system_config as cfg


# ============================================================
# Configuration
# ============================================================

HISTORICAL_START = "2026-01-01"
SIMULATION_START = "2026-04-01"

OUTPUT_DIR = cfg.DATA_DIR


# ============================================================
# Weather generation
# ============================================================

def generate_weather(timestamps, rng):

    count = len(timestamps)

    hours = timestamps.hour.to_numpy()
    days = timestamps.dayofyear.to_numpy()

    daily_cloud = rng.uniform(0.1, 0.75, size=count // 24 + 1)

    cloud_cover = np.zeros(count)
    irradiance = np.zeros(count)
    temperature = np.zeros(count)

    for i in range(count):

        day_index = i // 24

        cloud = daily_cloud[day_index] + rng.normal(0, 0.12)
        cloud = np.clip(cloud, 0.0, 1.0)

        hour = hours[i]

        daylight_factor = np.sin(
            np.pi * (hour - 6) / 12
        )

        daylight_factor = max(0.0, daylight_factor)

        clear_sky_irradiance = 900.0 * daylight_factor

        actual_irradiance = (
            clear_sky_irradiance * (1.0 - 0.75 * cloud)
        )

        seasonal_temperature = (
            1.5 * np.sin(2 * np.pi * days[i] / 365)
        )

        daily_temperature = (
            3.0 * np.sin(2 * np.pi * (hour - 8) / 24)
        )

        ambient_temperature = (
            27.0
            + seasonal_temperature
            + daily_temperature
            + rng.normal(0, 1.0)
        )

        cloud_cover[i] = cloud
        irradiance[i] = actual_irradiance
        temperature[i] = ambient_temperature

    return pd.DataFrame({
        "solar_irradiance_wm2": irradiance,
        "cloud_cover": cloud_cover,
        "ambient_temperature_c": temperature
    })


# ============================================================
# Solar generation
# ============================================================

def generate_solar_generation(weather):

    irradiance = weather["solar_irradiance_wm2"].to_numpy()

    generation = (
        cfg.PV_CAPACITY_KWP
        * (irradiance / 1000.0)
        * cfg.PV_SYSTEM_EFFICIENCY
    )

    generation = np.clip(
        generation,
        0.0,
        cfg.PV_INVERTER_CAPACITY_KW
    )

    return generation * cfg.TIME_STEP_HOURS


# ============================================================
# EV session generation
# ============================================================

def generate_ev_sessions(timestamps, rng):

    sessions = []

    hourly_demand = np.zeros(len(timestamps))
    hourly_arrivals = np.zeros(len(timestamps))
    hourly_active_sessions = np.zeros(len(timestamps))

    # One DC connector and four AC connectors.
    connectors = {
        "DC_1": {
            "type": "DC",
            "power": cfg.DC_CHARGER_OUTPUT_POWER_KW,
            "efficiency": cfg.DC_CHARGER_EFFICIENCY,
            "departure": -1
        }
    }

    for i in range(cfg.AC_CHARGER_COUNT):

        connectors[f"AC_{i + 1}"] = {
            "type": "AC",
            "power": cfg.AC_CHARGER_OUTPUT_POWER_KW,
            "efficiency": cfg.AC_CHARGER_EFFICIENCY,
            "departure": -1
        }

    for t, timestamp in enumerate(timestamps):

        # Release connectors when previous vehicles depart.
        for connector in connectors.values():

            if connector["departure"] <= t:
                connector["departure"] = -1

        # More arrivals during daytime and evening.
        hour = timestamp.hour

        if 6 <= hour < 10:
            arrival_rate = 1.0
        elif 10 <= hour < 17:
            arrival_rate = 1.3
        elif 17 <= hour < 22:
            arrival_rate = 1.8
        else:
            arrival_rate = 0.35

        # Weekend demand adjustment.
        if timestamp.dayofweek >= 5:
            arrival_rate *= 1.15

        arrival_count = rng.poisson(arrival_rate)

        hourly_arrivals[t] = arrival_count

        for _ in range(arrival_count):

            available_connectors = [
                name
                for name, connector in connectors.items()
                if connector["departure"] == -1
            ]

            if not available_connectors:
                break

            connector_name = rng.choice(available_connectors)

            connector = connectors[connector_name]

            if connector["type"] == "DC":

                dwell_hours = int(rng.integers(1, 4))

                vehicle_power = rng.uniform(50.0, 120.0)

                max_power = min(
                    connector["power"],
                    vehicle_power
                )

                required_energy = rng.uniform(15.0, 85.0)

            else:

                dwell_hours = int(rng.integers(2, 7))

                vehicle_power = rng.uniform(3.7, 11.0)

                max_power = min(
                    connector["power"],
                    vehicle_power
                )

                required_energy = rng.uniform(5.0, 35.0)

            # Ensure the requested energy can be delivered
            # within the available parking duration.
            required_energy = min(
                required_energy,
                max_power * dwell_hours
            )

            departure_index = t + dwell_hours

            connector["departure"] = departure_index

            # Uniform reference demand across the parking window.
            hourly_energy = required_energy / dwell_hours

            for future_t in range(
                t,
                min(departure_index, len(timestamps))
            ):

                hourly_demand[future_t] += hourly_energy

            sessions.append({
                "session_id": f"EV_{len(sessions) + 1:05d}",
                "arrival_time": timestamp,
                "departure_time": timestamp + pd.Timedelta(
                    hours=dwell_hours
                ),
                "connector_id": connector_name,
                "charger_type": connector["type"],
                "required_energy_kwh": required_energy,
                "maximum_charging_power_kw": max_power,
                "charging_efficiency": connector["efficiency"],
                "parking_duration_hours": dwell_hours
            })

        hourly_active_sessions[t] = sum(
            connector["departure"] > t
            for connector in connectors.values()
        )

    sessions_df = pd.DataFrame(sessions)

    return (
        hourly_demand,
        hourly_arrivals,
        hourly_active_sessions,
        sessions_df
    )


# ============================================================
# Tariff period classification
# ============================================================

def generate_tariff_periods(timestamps):

    periods = []

    for hour in timestamps.hour:

        if 18 <= hour < 22:
            periods.append("peak")

        elif 6 <= hour < 18:
            periods.append("day")

        else:
            periods.append("off_peak")

    return periods


# ============================================================
# Grid availability and outage generation
# ============================================================

def generate_grid_availability(timestamps, rng):

    availability = np.ones(len(timestamps), dtype=int)

    outage_events = []

    # Simulate a low-frequency, random outage process.
    for day in range(len(timestamps) // 24):

        if rng.random() < 0.15:

            start_hour = int(rng.integers(0, 24))

            duration = int(rng.integers(1, 5))

            start_index = day * 24 + start_hour

            end_index = min(
                start_index + duration,
                len(timestamps)
            )

            availability[start_index:end_index] = 0

            outage_events.append({
                "outage_id": len(outage_events) + 1,
                "start_time": timestamps[start_index],
                "end_time": timestamps[end_index - 1]
                + pd.Timedelta(hours=1),
                "duration_hours": end_index - start_index
            })

    return availability, pd.DataFrame(outage_events)


# ============================================================
# Complete dataset generation
# ============================================================

def generate_dataset(
    start_date,
    number_of_days,
    random_seed,
    include_outages=False
):

    rng = np.random.default_rng(random_seed)

    timestamps = pd.date_range(
        start=start_date,
        periods=number_of_days * cfg.INTERVALS_PER_DAY,
        freq="h"
    )

    weather = generate_weather(timestamps, rng)

    solar_generation = generate_solar_generation(weather)

    (
        ev_demand,
        ev_arrivals,
        active_sessions,
        sessions
    ) = generate_ev_sessions(timestamps, rng)

    tariff_periods = generate_tariff_periods(timestamps)

    grid_available = np.ones(len(timestamps), dtype=int)

    outage_events = pd.DataFrame()

    if include_outages:

        grid_available, outage_events = (
            generate_grid_availability(timestamps, rng)
        )

    hourly_data = pd.DataFrame({
        "timestamp": timestamps,
        "hour": timestamps.hour,
        "day_of_week": timestamps.dayofweek,
        "day_of_year": timestamps.dayofyear,
        "is_weekend": (timestamps.dayofweek >= 5).astype(int),
        "tariff_period": tariff_periods,
        "solar_irradiance_wm2": weather["solar_irradiance_wm2"],
        "cloud_cover": weather["cloud_cover"],
        "ambient_temperature_c": weather["ambient_temperature_c"],
        "solar_generation_kwh": solar_generation,
        "ev_demand_kwh": ev_demand,
        "ev_arrivals": ev_arrivals,
        "active_ev_sessions": active_sessions,
        "grid_available": grid_available
    })

    return hourly_data, sessions, outage_events


# ============================================================
# Dataset saving
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating historical dataset...")

    historical_data, _, _ = generate_dataset(
        start_date=HISTORICAL_START,
        number_of_days=cfg.HISTORICAL_DAYS,
        random_seed=cfg.RANDOM_SEED,
        include_outages=False
    )

    historical_path = OUTPUT_DIR / "historical_hourly.csv"

    historical_data.to_csv(
        historical_path,
        index=False
    )

    print(f"Historical dataset saved: {historical_path}")
    print(f"Historical observations: {len(historical_data)}")

    print("\nGenerating independent simulation dataset...")

    simulation_data, simulation_sessions, outage_events = (
        generate_dataset(
            start_date=SIMULATION_START,
            number_of_days=cfg.SIMULATION_DAYS,
            random_seed=cfg.RANDOM_SEED + 1,
            include_outages=True
        )
    )

    simulation_path = OUTPUT_DIR / "simulation_hourly.csv"

    simulation_data.to_csv(
        simulation_path,
        index=False
    )

    sessions_path = OUTPUT_DIR / "simulation_ev_sessions.csv"

    simulation_sessions.to_csv(
        sessions_path,
        index=False
    )

    outage_path = OUTPUT_DIR / "simulation_outages.csv"

    outage_events.to_csv(
        outage_path,
        index=False
    )

    print(f"Simulation dataset saved: {simulation_path}")
    print(f"Simulation observations: {len(simulation_data)}")

    print(f"EV sessions saved: {sessions_path}")
    print(f"Total EV sessions: {len(simulation_sessions)}")

    print(f"Outage events saved: {outage_path}")
    print(f"Total outage events: {len(outage_events)}")

    print("\nDataset generation completed.")


if __name__ == "__main__":
    main()
