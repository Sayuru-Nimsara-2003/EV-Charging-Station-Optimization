
from pathlib import Path

import numpy as np
import pandas as pd

from config import system_config as cfg


class EventManager:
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

    CRITICAL_COMPONENTS = {
        "grid",
        "pv_system",
        "battery",
        "generator"
    }

    CHARGER_COMPONENTS = {
        "dc_charger_1",
        "ac_charger_1",
        "ac_charger_2",
        "ac_charger_3",
        "ac_charger_4"
    }

    ANNOUNCEMENT_COLUMNS = [
        "event_id",
        "component",
        "disconnection_time",
        "announced",
        "reason"
    ]

    def __init__(self, data_dir=None):

        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else cfg.DATA_DIR
        )

        self.hourly_data = self._load_csv(
            "simulation_hourly.csv",
            parse_dates=["timestamp"]
        )

        # Actual event intervals are retained for ground-truth
        # validation and evaluation, not future planning.
        self.failure_events = self._load_csv(
            "simulation_events.csv",
            parse_dates=["start_time", "end_time"]
        )

        # Only this file is used for advance event planning.
        self.announcements = self._load_csv(
            "simulation_announcements.csv",
            parse_dates=["disconnection_time"]
        )

        self.event_log = self._load_csv(
            "simulation_event_log.csv",
            parse_dates=["event_time"]
        )

        self._validate_data()

        self.hourly_data = (
            self.hourly_data
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        self.failure_events = (
            self.failure_events
            .sort_values("start_time")
            .reset_index(drop=True)
        )

        self.announcements = (
            self.announcements
            .sort_values("disconnection_time")
            .reset_index(drop=True)
        )

        self.event_log = (
            self.event_log
            .sort_values("event_time")
            .reset_index(drop=True)
        )

    # ========================================================
    # Dataset loading
    # ========================================================

    def _load_csv(self, filename, parse_dates=None):

        path = self.data_dir / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required event dataset not found: {path}"
            )

        return pd.read_csv(
            path,
            parse_dates=parse_dates
        )

    # ========================================================
    # Validation
    # ========================================================

    def _validate_binary_column(self, dataframe, column):

        try:
            values = pd.to_numeric(
                dataframe[column],
                errors="raise"
            ).to_numpy(dtype=float)

        except (ValueError, TypeError):
            raise ValueError(
                f"Column '{column}' must contain binary values."
            )

        if (
            not np.isfinite(values).all()
            or not np.isin(values, [0.0, 1.0]).all()
        ):
            raise ValueError(
                f"Column '{column}' must contain only 0 or 1."
            )

    def _validate_data(self):

        required_hourly = [
            "timestamp",
            *self.AVAILABILITY_COLUMNS.values()
        ]

        required_events = [
            "event_id",
            "component",
            "event_type",
            "start_time",
            "end_time",
            "duration_hours",
            "announced",
            "outage_class"
        ]

        required_log = [
            "event_id",
            "component",
            "event_type",
            "event_time",
            "announced",
            "outage_class"
        ]

        for column in required_hourly:

            if column not in self.hourly_data.columns:
                raise ValueError(
                    f"Missing hourly dataset column: {column}"
                )

        for column in required_events:

            if column not in self.failure_events.columns:
                raise ValueError(
                    f"Missing event dataset column: {column}"
                )

        for column in required_log:

            if column not in self.event_log.columns:
                raise ValueError(
                    f"Missing event log column: {column}"
                )

        for column in self.AVAILABILITY_COLUMNS.values():

            self._validate_binary_column(
                self.hourly_data,
                column
            )

        if self.hourly_data["timestamp"].isna().any():
            raise ValueError(
                "Hourly timestamps cannot contain missing values."
            )

        if self.hourly_data["timestamp"].duplicated().any():
            raise ValueError(
                "Hourly simulation timestamps must be unique."
            )

        if not self.hourly_data["timestamp"].is_monotonic_increasing:
            raise ValueError(
                "Hourly simulation timestamps must be ordered."
            )

        timestamps = self.hourly_data["timestamp"]

        if len(timestamps) > 1:

            differences = timestamps.diff().dropna()

            if not (
                differences == pd.Timedelta(hours=1)
            ).all():
                raise ValueError(
                    "Hourly simulation data must have consecutive "
                    "one-hour intervals."
                )

        # Validate actual event ground truth.
        invalid_components = (
            set(self.failure_events["component"].unique())
            - set(self.COMPONENTS)
        )

        if invalid_components:
            raise ValueError(
                f"Unknown components in event dataset: "
                f"{sorted(invalid_components)}"
            )

        if self.failure_events[
            ["start_time", "end_time"]
        ].isna().any().any():
            raise ValueError(
                "Actual event timestamps cannot contain missing values."
            )

        if (
            self.failure_events["end_time"]
            <= self.failure_events["start_time"]
        ).any():
            raise ValueError(
                "Actual event end times must follow start times."
            )

        self._validate_binary_column(
            self.failure_events,
            "announced"
        )

        # Validate advance announcements.
        for column in self.ANNOUNCEMENT_COLUMNS:

            if column not in self.announcements.columns:
                raise ValueError(
                    f"Missing announcement dataset column: {column}"
                )

        if self.announcements[
            ["event_id", "component", "disconnection_time"]
        ].isna().any().any():
            raise ValueError(
                "Announcement records contain missing required values."
            )

        invalid_announced_components = (
            set(self.announcements["component"].unique())
            - set(self.COMPONENTS)
        )

        if invalid_announced_components:
            raise ValueError(
                "Unknown components in announcement dataset: "
                f"{sorted(invalid_announced_components)}"
            )

        self._validate_binary_column(
            self.announcements,
            "announced"
        )

        if not (
            self.announcements["announced"] == 1
        ).all():
            raise ValueError(
                "Announcement dataset must contain only announced events."
            )

        if self.announcements["event_id"].duplicated().any():
            raise ValueError(
                "Announcement event IDs must be unique."
            )

        # The announcement file must not contain actual recovery
        # information or event duration.
        forbidden_columns = {
            "end_time",
            "recovery_time",
            "duration_hours",
            "actual_recovery_time"
        }

        exposed_columns = (
            set(self.announcements.columns)
            & forbidden_columns
        )

        if exposed_columns:
            raise ValueError(
                "Announcement dataset must not contain recovery "
                f"information: {sorted(exposed_columns)}"
            )

        # Validate event log.
        invalid_log_components = (
            set(self.event_log["component"].unique())
            - set(self.COMPONENTS)
        )

        if invalid_log_components:
            raise ValueError(
                f"Unknown components in event log: "
                f"{sorted(invalid_log_components)}"
            )

        self._validate_binary_column(
            self.event_log,
            "announced"
        )

    # ========================================================
    # Current component state
    # ========================================================

    def get_state(self, timestamp):

        timestamp = pd.Timestamp(timestamp)

        matches = self.hourly_data[
            self.hourly_data["timestamp"] == timestamp
        ]

        if matches.empty:
            raise ValueError(
                f"No simulation observation found for {timestamp}."
            )

        row = matches.iloc[0]

        availability = {
            component: int(row[column])
            for component, column in self.AVAILABILITY_COLUMNS.items()
        }

        active_failures = [
            component
            for component, available in availability.items()
            if available == 0
        ]

        # Only currently active event metadata is returned.
        # Actual end times and durations are deliberately excluded.
        active_events = self.failure_events[
            (self.failure_events["start_time"] <= timestamp)
            & (self.failure_events["end_time"] > timestamp)
        ].copy()

        active_events = active_events[[
            "event_id",
            "component",
            "event_type",
            "start_time",
            "announced",
            "outage_class"
        ]].reset_index(drop=True)

        grid_events = active_events[
            active_events["component"] == "grid"
        ]

        announced_grid_outage = (
            not grid_events.empty
            and bool((grid_events["announced"] == 1).any())
        )

        unannounced_grid_outage = (
            not grid_events.empty
            and bool((grid_events["announced"] == 0).any())
        )

        critical_failures = [
            component
            for component in active_failures
            if component in self.CRITICAL_COMPONENTS
        ]

        charger_failures = [
            component
            for component in active_failures
            if component in self.CHARGER_COMPONENTS
        ]

        return {
            "timestamp": timestamp,
            "availability": availability,
            "active_failures": active_failures,
            "critical_failures": critical_failures,
            "charger_failures": charger_failures,
            "announced_grid_outage": announced_grid_outage,
            "unannounced_grid_outage": unannounced_grid_outage,
            "active_events": active_events
        }

    # ========================================================
    # Advance announcement planning
    # ========================================================

    def get_announced_disconnections(
        self,
        start_time,
        horizon_hours=24
    ):

        start_time = pd.Timestamp(start_time)

        if horizon_hours < 1:
            raise ValueError(
                "Planning horizon must be at least one hour."
            )

        end_time = (
            start_time
            + pd.Timedelta(hours=horizon_hours)
        )

        announcements = self.announcements[
            (
                self.announcements["disconnection_time"]
                >= start_time
            )
            & (
                self.announcements["disconnection_time"]
                < end_time
            )
        ].copy()

        # Only announcement information is returned.
        return announcements[
            self.ANNOUNCEMENT_COLUMNS
        ].reset_index(drop=True)

    def get_future_events(
        self,
        start_time,
        horizon_hours=24
    ):
        # Backward-compatible method name.
        # It returns announced disconnections only.
        return self.get_announced_disconnections(
            start_time,
            horizon_hours
        )

    def get_next_announced_disconnection(self, timestamp):

        timestamp = pd.Timestamp(timestamp)

        future = self.announcements[
            self.announcements["disconnection_time"] > timestamp
        ]

        if future.empty:
            return None

        return future.iloc[0][
            self.ANNOUNCEMENT_COLUMNS
        ].to_dict()

    # ========================================================
    # Actual event information for evaluation
    # ========================================================

    def get_transitions(self, timestamp):

        timestamp = pd.Timestamp(timestamp)

        transitions = self.event_log[
            (
                self.event_log["event_time"] == timestamp
            )
            & (
                self.event_log["event_type"] == "failure"
            )
        ].copy()

        return transitions.reset_index(drop=True)

    # ========================================================
    # Dataset access
    # ========================================================

    def get_all_timestamps(self):

        return self.hourly_data["timestamp"].copy()

    def get_hourly_data(self):

        return self.hourly_data.copy()
