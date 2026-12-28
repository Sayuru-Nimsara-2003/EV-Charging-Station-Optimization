from pathlib import Path
import pandas as pd
import main as pipeline
from config import system_config as cfg

def run_prolonged_outage_test(announced=1):
    # 1. Load existing historical and simulation datasets
    historical_df = pipeline.load_dataset(pipeline.HISTORICAL_FILE)
    sim_df = pipeline.load_dataset(pipeline.SIMULATION_FILE).copy()

    events_file = Path(pipeline.DATA_DIR) / "simulation_events.csv"
    events_df = pd.read_csv(events_file)

    sim_df["timestamp"] = pd.to_datetime(sim_df["timestamp"])

    # 2. Define a 10-hour evening/night grid outage (exceeds 80 kWh usable battery)
    outage_start = pd.Timestamp("2026-04-02 18:00:00")
    outage_end = pd.Timestamp("2026-04-03 04:00:00")

    mask = (sim_df["timestamp"] >= outage_start) & (sim_df["timestamp"] < outage_end)
    sim_df.loc[mask, "grid_available"] = 0

    # Add corresponding event rows to events_df
    new_event_rows = [
        {
            "event_id": "EVT_PROLONGED_GRID",
            "component": "grid",
            "event_type": "failure",
            "start_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "announced": int(announced),
        }
        for ts in pd.date_range(outage_start, outage_end - pd.Timedelta(hours=1), freq="1h")
    ]
    events_df = pd.concat([events_df, pd.DataFrame(new_event_rows)], ignore_index=True)

    # Also build announcements_df if announced == 1
    announcements_file = Path(pipeline.DATA_DIR) / "simulation_announcements.csv"
    announcements_df = pd.read_csv(announcements_file) if announcements_file.exists() else pd.DataFrame()

    if announced == 1:
        ann_row = pd.DataFrame([{
            "event_id": "EVT_PROLONGED_GRID",
            "component": "grid",
            "start_time": outage_start.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": outage_end.strftime("%Y-%m-%d %H:%M:%S"),
            "announced_at": "2026-04-02 12:00:00",
        }])
        announcements_df = pd.concat([announcements_df, ann_row], ignore_index=True)

    # 3. Slice a 24-hour test window (6h pre-outage + 10h outage + 8h recovery)
    window_start = pd.Timestamp("2026-04-02 12:00:00")
    window_end = pd.Timestamp("2026-04-03 12:00:00")

    # Move observations before window_start into historical_df so ML forecasting has continuous history
    pre_window = sim_df[sim_df["timestamp"] < window_start]
    test_history_df = pd.concat([historical_df, pre_window], ignore_index=True)

    test_sim_df = sim_df[
        (sim_df["timestamp"] >= window_start) & (sim_df["timestamp"] < window_end)
    ].reset_index(drop=True)

    # 4. Load ML forecasting models
    solar_model, ev_model, solar_features, ev_features = pipeline.load_forecasting_artifacts()

    # 5. Run the rolling simulation on the 24-hour slice
    output_dir = Path(cfg.RESULTS_DIR) / "prolonged_outage_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = pipeline.run_rolling_simulation(
        historical_data=test_history_df,
        simulation_data=test_sim_df,
        events_data=events_df,
        announcements_data=announcements_df,
        solar_model=solar_model,
        ev_model=ev_model,
        solar_features=solar_features,
        ev_features=ev_features,
        output_dir=output_dir,
    )

    # 6. Print a concise generator & battery summary table
    sim_out = results["simulation_results"]
    cols = [
        "timestamp",
        "grid_available",
        "ev_demand_kwh",
        "ev_delivered_kwh",
        "ev_unserved_kwh",
        "battery_energy_end_kwh",
        "battery_discharge_kw",
        "generator_on",
        "generator_output_kw",
        "grid_import_kw",
    ]
    available_cols = [c for c in cols if c in sim_out.columns]
    print("\n" + "=" * 80)
    print("PROLONGED OUTAGE SIMULATION TRACE (24 HOURS)")
    print("=" * 80)
    print(sim_out[available_cols].to_string(index=False))

if __name__ == "__main__":
    # Set announced=1 to test scheduled maintenance pre-charging, or announced=0 for a sudden blackout
    run_prolonged_outage_test(announced=1)
