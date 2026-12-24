
import numpy as np
import pandas as pd

from config import system_config as cfg


# ============================================================
# Configuration
# ============================================================

HISTORICAL_START = "2026-01-01"
SIMULATION_START = "2026-04-01"

OUTPUT_DIR = cfg.DATA_DIR

COMPONENTS = [
    "grid",
    "pv_system",
    "battery",
    "generator",
    "dc_charger_1",
    "ac_charger_1",
    "ac_charger_2",
    "ac_charger_3",
    "ac_charger_4"
]

AVAILABILITY_COLUMNS = {
    component: f"{component}_available"
    for component in COMPONENTS
}


# ============================================================
# Weather generation
# ============================================================

def generate_weather(timestamps, rng):

    count = len(timestamps)

    hours = timestamps.hour.to_numpy()
    days = timestamps.day_of_year.to_numpy()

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

    time_step = cfg.TIME_STEP_HOURS

    # Model dual-port DC dispenser (2 bays sharing total dispenser rating)
    dc_port_count = getattr(cfg, "DC_CHARGER_COUNT", 2)
    dc_per_port_limit = cfg.DC_CHARGER_OUTPUT_POWER_KW / dc_port_count

    connectors = {}
    for i in range(dc_port_count):
        connectors[f"DC_{i + 1}"] = {
            "type": "DC",
            "power": dc_per_port_limit,
            "efficiency": cfg.DC_CHARGER_EFFICIENCY,
            "departure": -1
        }

    for i in range(cfg.AC_CHARGER_COUNT):
        connectors[f"AC_{i + 1}"] = {
            "type": "AC",
            "power": cfg.AC_CHARGER_OUTPUT_POWER_KW,
            "efficiency": cfg.AC_CHARGER_EFFICIENCY,
            "departure": -1
        }

    # Smooth 24-hour arrival profiles (strong diurnal signal for ML)
    weekday_rates = np.array([
        0.15, 0.10, 0.10, 0.10, 0.20, 0.45,  # 00:00 - 05:00 (overnight)
        0.95, 1.55, 1.95, 1.50, 1.15, 1.10,  # 06:00 - 11:00 (morning commute)
        1.25, 1.20, 1.10, 1.25, 1.65, 2.25,  # 12:00 - 17:00 (afternoon -> peak)
        2.40, 1.95, 1.35, 0.85, 0.50, 0.25   # 18:00 - 23:00 (evening peak -> taper)
    ])

    weekend_rates = np.array([
        0.20, 0.15, 0.10, 0.10, 0.15, 0.25,  # 00:00 - 05:00
        0.45, 0.75, 1.15, 1.55, 1.85, 2.05,  # 06:00 - 11:00 (midday retail/leisure)
        2.10, 1.95, 1.80, 1.70, 1.65, 1.55,  # 12:00 - 17:00
        1.35, 1.05, 0.75, 0.50, 0.35, 0.25   # 18:00 - 23:00
    ])

    for t, timestamp in enumerate(timestamps):

        # Release connectors belonging to departed vehicles
        for connector in connectors.values():
            if connector["departure"] <= t:
                connector["departure"] = -1

        hour = timestamp.hour
        is_weekend = timestamp.day_of_week >= 5

        # Add gentle day-to-day variation (+/- 10%) so days aren't identical
        daily_scale = 1.0 + 0.10 * np.sin(2.0 * np.pi * timestamp.day_of_year / 7.0)
        arrival_rate = (weekend_rates[hour] if is_weekend else weekday_rates[hour]) * daily_scale

        # Low-variance stochastic rounding preserves clean diurnal patterns
        arrival_count = int(np.floor(arrival_rate))
        if rng.random() < (arrival_rate - arrival_count):
            arrival_count += 1

        hourly_arrivals[t] = arrival_count

        for _ in range(arrival_count):

            free_dc = [
                name for name, c in connectors.items()
                if c["type"] == "DC" and c["departure"] == -1
            ]
            free_ac = [
                name for name, c in connectors.items()
                if c["type"] == "AC" and c["departure"] == -1
            ]

            if not free_dc and not free_ac:
                break

            # Realistic driver mix by time of day: [quick_charge, commuter, long_stay]
            if is_weekend:
                probabilities = [0.45, 0.35, 0.20]
            elif 7 <= hour <= 10:
                probabilities = [0.25, 0.55, 0.20]  # Morning workplace/commute arrivals
            elif 11 <= hour <= 16:
                probabilities = [0.50, 0.30, 0.20]  # Midday errands & transit top-ups
            elif 17 <= hour <= 20:
                probabilities = [0.55, 0.35, 0.10]  # Evening fast top-ups on way home
            else:
                probabilities = [0.20, 0.25, 0.55]  # Late-night / overnight stays

            session_type = rng.choice(
                ["quick_charge", "commuter", "long_stay"],
                p=probabilities
            )

            # Behavioral connector routing (drivers pick bays matching their dwell intent)
            if session_type == "quick_charge":
                if free_dc:
                    connector_name = rng.choice(free_dc)
                elif free_ac:
                    connector_name = rng.choice(free_ac)
                else:
                    break
            else:
                # Commuters and long-stay drivers prefer AC; only use DC if AC is full
                # and they are commuters (never park a 6-hour long_stay on a DC bay)
                if free_ac:
                    connector_name = rng.choice(free_ac)
                elif free_dc and session_type == "commuter":
                    connector_name = rng.choice(free_dc)
                else:
                    continue

            connector = connectors[connector_name]

            if connector["type"] == "DC":
                vehicle_power = rng.triangular(50.0, 75.0, 100.0)
                max_power = min(connector["power"], vehicle_power)

                # DC sessions turn over quickly (1-hour step)
                dwell_hours = 1
                required_energy = rng.triangular(22.0, 32.0, 45.0)

            else:
                vehicle_power = rng.triangular(6.6, 7.4, 11.0)
                max_power = min(connector["power"], vehicle_power)

                if session_type == "quick_charge":
                    dwell_hours = int(rng.integers(1, 3))
                    required_energy = rng.triangular(6.0, 9.0, 13.0)
                elif session_type == "commuter":
                    dwell_hours = int(rng.integers(2, 5))
                    required_energy = rng.triangular(10.0, 15.0, 22.0)
                else:  # long_stay
                    dwell_hours = int(rng.integers(5, 9))
                    required_energy = rng.triangular(20.0, 28.0, 38.0)

            # Cap energy by what can physically be delivered during dwell_hours
            required_energy = min(
                required_energy,
                max_power * dwell_hours * time_step
            )

            departure_index = t + dwell_hours
            connector["departure"] = departure_index

            remaining_energy = required_energy

            for future_t in range(t, min(departure_index, len(timestamps))):
                if remaining_energy <= 0:
                    break

                battery_energy = min(
                    max_power * time_step,
                    remaining_energy
                )

                # Account for charger efficiency so hourly_demand reflects grid/station draw
                grid_energy = battery_energy / connector["efficiency"]
                hourly_demand[future_t] += grid_energy
                remaining_energy -= battery_energy

            sessions.append({
                "session_id": f"EV_{len(sessions) + 1:05d}",
                "session_type": session_type,
                "arrival_time": timestamp,
                "departure_time": timestamp + pd.Timedelta(hours=dwell_hours),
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
# Event generation utilities
# ============================================================

def create_event(
    events,
    event_id,
    component,
    start_time,
    duration_hours,
    event_type="failure",
    announced=False,
    reason="Unexpected component failure"
):

    if component not in COMPONENTS:
        raise ValueError(f"Unknown component: {component}")

    if duration_hours <= 0:
        raise ValueError("Event duration must be positive.")

    end_time = start_time + pd.Timedelta(
        hours=duration_hours
    )

    events.append({
        "event_id": event_id,
        "component": component,
        "event_type": event_type,
        "start_time": start_time,
        "end_time": end_time,
        "duration_hours": duration_hours,
        "announced": int(announced),
        "outage_class": (
            "announced" if announced else "unannounced"
        ),
        "reason": reason
    })


# ============================================================
# Deterministic simulation event schedule
# ============================================================

def generate_simulation_events(timestamps):

    events = []

    simulation_start = timestamps[0]
    simulation_end = timestamps[-1] + pd.Timedelta(hours=1)

    def add(
        component,
        start_offset,
        duration,
        announced=False,
        reason=None
    ):

        start_time = simulation_start + pd.Timedelta(
            hours=start_offset
        )

        end_time = start_time + pd.Timedelta(
            hours=duration
        )

        if start_time >= simulation_end:
            return

        end_time = min(end_time, simulation_end)

        actual_duration = (
            end_time - start_time
        ).total_seconds() / 3600

        if actual_duration <= 0:
            return

        if reason is None:
            reason = (
                "Scheduled maintenance"
                if announced
                else "Unexpected component failure"
            )

        create_event(
            events=events,
            event_id=f"EVT_{len(events) + 1:03d}",
            component=component,
            start_time=start_time,
            duration_hours=actual_duration,
            announced=announced,
            reason=reason
        )

    # Day 1: announced grid disconnection.
    add(
        component="grid",
        start_offset=10,
        duration=3,
        announced=True,
        reason="Scheduled grid interruption"
    )

    # Day 2: unexpected grid outage.
    add(
        component="grid",
        start_offset=35,
        duration=2,
        announced=False
    )

    # Day 3: announced PV system maintenance.
    add(
        component="pv_system",
        start_offset=58,
        duration=4,
        announced=True,
        reason="Scheduled PV system maintenance"
    )

    # Day 4: announced battery disconnection.
    add(
        component="battery",
        start_offset=80,
        duration=3,
        announced=True,
        reason="Scheduled battery maintenance"
    )

    # Day 5: unexpected generator failure.
    add(
        component="generator",
        start_offset=105,
        duration=4,
        announced=False
    )

    # Day 6: announced DC charger disconnection.
    add(
        component="dc_charger_1",
        start_offset=125,
        duration=5,
        announced=True,
        reason="Scheduled DC charger maintenance"
    )

    # Day 6: unexpected AC charger failure.
    add(
        component="ac_charger_2",
        start_offset=127,
        duration=3,
        announced=False
    )

    # Day 7: announced AC charger disconnection.
    add(
        component="ac_charger_4",
        start_offset=151,
        duration=4,
        announced=True,
        reason="Scheduled AC charger maintenance"
    )

    events_df = pd.DataFrame(events)

    if not events_df.empty:

        events_df = events_df.sort_values(
            ["start_time", "component"]
        ).reset_index(drop=True)

        events_df["event_id"] = [
            f"EVT_{i + 1:03d}"
            for i in range(len(events_df))
        ]

    return events_df


# ============================================================
# Announced disconnection schedule
# ============================================================

def generate_announced_schedule(events):

    columns = [
        "event_id",
        "component",
        "disconnection_time",
        "announced",
        "reason"
    ]

    if events.empty:
        return pd.DataFrame(columns=columns)

    announced_events = events.loc[
        events["announced"] == 1
    ].copy()

    if announced_events.empty:
        return pd.DataFrame(columns=columns)

    schedule = pd.DataFrame({
        "event_id": announced_events["event_id"],
        "component": announced_events["component"],
        "disconnection_time": announced_events["start_time"],
        "announced": announced_events["announced"],
        "reason": announced_events["reason"]
    })

    return schedule.sort_values(
        "disconnection_time"
    ).reset_index(drop=True)


# ============================================================
# Availability generation from actual event schedule
# ============================================================

def generate_availability(timestamps, events):

    availability = pd.DataFrame(
        1,
        index=range(len(timestamps)),
        columns=list(AVAILABILITY_COLUMNS.values()),
        dtype=int
    )

    if events.empty:
        return availability

    for _, event in events.iterrows():

        component = event["component"]

        column = AVAILABILITY_COLUMNS[component]

        start_time = event["start_time"]
        end_time = event["end_time"]

        affected = (
            (timestamps >= start_time)
            & (timestamps < end_time)
        )

        availability.loc[affected, column] = 0

    return availability


# ============================================================
# Actual event log with restoration events
# ============================================================

def expand_event_log(events):

    columns = [
        "event_id",
        "component",
        "event_type",
        "event_time",
        "announced",
        "outage_class",
        "reason"
    ]

    if events.empty:
        return pd.DataFrame(columns=columns)

    records = []

    for _, event in events.iterrows():

        records.append({
            "event_id": event["event_id"],
            "component": event["component"],
            "event_type": "failure",
            "event_time": event["start_time"],
            "announced": event["announced"],
            "outage_class": event["outage_class"],
            "reason": event["reason"]
        })

        records.append({
            "event_id": event["event_id"],
            "component": event["component"],
            "event_type": "recovery",
            "event_time": event["end_time"],
            "announced": event["announced"],
            "outage_class": event["outage_class"],
            "reason": "Actual availability restored"
        })

    return pd.DataFrame(records).sort_values(
        "event_time"
    ).reset_index(drop=True)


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

    availability = pd.DataFrame(
        1,
        index=range(len(timestamps)),
        columns=list(AVAILABILITY_COLUMNS.values()),
        dtype=int
    )

    events = pd.DataFrame()

    if include_outages:

        events = generate_simulation_events(timestamps)

        availability = generate_availability(
            timestamps,
            events
        )

    hourly_data = pd.DataFrame({
        "timestamp": timestamps,
        "hour": timestamps.hour,
        "day_of_week": timestamps.day_of_week,
        "day_of_year": timestamps.day_of_year,
        "is_weekend": (timestamps.day_of_week >= 5).astype(int),
        "tariff_period": tariff_periods,
        "solar_irradiance_wm2": weather["solar_irradiance_wm2"],
        "cloud_cover": weather["cloud_cover"],
        "ambient_temperature_c": weather["ambient_temperature_c"],
        "solar_generation_kwh": solar_generation,
        "ev_demand_kwh": ev_demand,
        "ev_arrivals": ev_arrivals,
        "active_ev_sessions": active_sessions,
    })

    hourly_data = pd.concat(
        [hourly_data, availability],
        axis=1
    )

    return hourly_data, sessions, events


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

    (
        simulation_data,
        simulation_sessions,
        simulation_events
    ) = generate_dataset(
        start_date=SIMULATION_START,
        number_of_days=cfg.SIMULATION_DAYS,
        random_seed=cfg.RANDOM_SEED + 1,
        include_outages=True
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

    event_path = OUTPUT_DIR / "simulation_events.csv"

    simulation_events.to_csv(
        event_path,
        index=False
    )

    announcement_schedule = generate_announced_schedule(
        simulation_events
    )

    announcement_path = (
        OUTPUT_DIR / "simulation_announcements.csv"
    )

    announcement_schedule.to_csv(
        announcement_path,
        index=False
    )

    event_log = expand_event_log(simulation_events)

    event_log_path = OUTPUT_DIR / "simulation_event_log.csv"

    event_log.to_csv(
        event_log_path,
        index=False
    )

    print(f"Simulation dataset saved: {simulation_path}")
    print(f"Simulation observations: {len(simulation_data)}")

    print(f"EV sessions saved: {sessions_path}")
    print(f"Total EV sessions: {len(simulation_sessions)}")

    print(f"Actual event history saved: {event_path}")
    print(f"Total failure intervals: {len(simulation_events)}")

    print(f"Announced schedule saved: {announcement_path}")
    print(f"Total announced disconnections: {len(announcement_schedule)}")

    print(f"Actual event log saved: {event_log_path}")
    print(f"Total event transitions: {len(event_log)}")

    print("\nAnnounced disconnections:")

    if announcement_schedule.empty:
        print("No announced disconnections.")
    else:
        for _, event in announcement_schedule.iterrows():
            print(
                f"{event['event_id']}: "
                f"{event['component']} at "
                f"{event['disconnection_time']}"
            )

    print("\nComponent availability:")

    for column in AVAILABILITY_COLUMNS.values():

        if column in simulation_data.columns:

            unavailable = int(
                (simulation_data[column] == 0).sum()
            )

            print(
                f"{column}: {unavailable} unavailable hours"
            )

    print("\nDataset generation completed.")


if __name__ == "__main__":
    main()
