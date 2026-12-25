import pandas as pd

sessions = pd.read_csv(
    "data/datasets/simulation_ev_sessions.csv",
    parse_dates=["arrival_time", "departure_time"]
)
hourly = pd.read_csv(
    "data/datasets/simulation_hourly.csv",
    parse_dates=["timestamp"]
)

total_sim_hours = len(hourly)

# 1. Summary by individual connector (bay)
connector_summary = (
    sessions.groupby(["connector_id", "charger_type"], as_index=False)
    .agg(
        total_sessions=("session_id", "count"),
        total_requested_kwh=("required_energy_kwh", "sum"),
        total_occupied_hours=("parking_duration_hours", "sum"),
        avg_max_power_kw=("maximum_charging_power_kw", "mean")
    )
)

connector_summary["occupied_percent_of_sim"] = (
    connector_summary["total_occupied_hours"] / total_sim_hours * 100
).round(2)

connector_summary["idle_hours"] = (
    total_sim_hours - connector_summary["total_occupied_hours"]
).clip(lower=0).round(2)

print("=" * 75)
print(f"CHARGER / CONNECTOR USAGE SUMMARY (Total simulation hours: {total_sim_hours})")
print("=" * 75)
print(connector_summary.to_string(index=False))

# 2. Check which hours have ZERO active sessions across the entire station
hourly_active = []
for ts in hourly["timestamp"]:
    ts_end = ts + pd.Timedelta(hours=1)
    active = sessions[
        (sessions["arrival_time"] < ts_end) & (sessions["departure_time"] > ts)
    ]
    hourly_active.append({
        "timestamp": ts,
        "active_connectors": active["connector_id"].nunique(),
        "active_dc_connectors": active[active["charger_type"] == "DC"]["connector_id"].nunique(),
        "active_ac_connectors": active[active["charger_type"] == "AC"]["connector_id"].nunique()
    })

active_df = pd.DataFrame(hourly_active)

print("\n" + "=" * 75)
print("STATION CONCURRENCY BREAKDOWN (HOURS)")
print("=" * 75)
print(f"Hours with ALL connectors idle (0 active): {(active_df['active_connectors'] == 0).sum()} / {total_sim_hours}")
print(f"Hours with DC connectors idle (0 DC):      {(active_df['active_dc_connectors'] == 0).sum()} / {total_sim_hours}")
print(f"Hours with AC connectors idle (0 AC):      {(active_df['active_ac_connectors'] == 0).sum()} / {total_sim_hours}")
print(f"Peak simultaneous active connectors:       {active_df['active_connectors'].max()}")
