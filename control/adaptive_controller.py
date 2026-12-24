
from control.event_manager import EventManager


class AdaptiveController:
    NORMAL_HORIZON = 24

    def __init__(self, event_manager):
        if not isinstance(event_manager, EventManager):
            raise TypeError(
                "event_manager must be an EventManager instance."
            )

        self.event_manager = event_manager
        self.current_mode = "normal"
        self.last_decision = None

        self.processed_announcements = set()

    def evaluate(self, monitor_state, timestamp=None):

        active_failures = set(
            monitor_state["active_failures"]
        )

        new_failures = set(
            monitor_state["new_failures"]
        )

        recovered_components = set(
            monitor_state["recovered_components"]
        )

        critical_failures = (
            active_failures
            & self.event_manager.CRITICAL_COMPONENTS
        )

        charger_failures = (
            active_failures
            & self.event_manager.CHARGER_COMPONENTS
        )

        # Identify announced disconnections entering the
        # upcoming 24-hour planning horizon.
        new_announcements = []

        if timestamp is not None:

            announcements = (
                self.event_manager.get_announced_disconnections(
                    timestamp,
                    self.NORMAL_HORIZON
                )
            )

            for _, announcement in announcements.iterrows():

                event_id = announcement["event_id"]

                if event_id not in self.processed_announcements:

                    self.processed_announcements.add(event_id)

                    new_announcements.append({
                        "event_id": event_id,
                        "component": announcement["component"],
                        "disconnection_time": announcement[
                            "disconnection_time"
                        ],
                        "reason": announcement["reason"]
                    })

        reoptimization_required = bool(
            new_failures
            or recovered_components
            or new_announcements
        )

        if active_failures:
            self.current_mode = "failure_aware"
        else:
            self.current_mode = "normal"

        reasons = []

        if new_failures:
            reasons.append(
                "New failures detected: "
                + ", ".join(sorted(new_failures))
            )

        if recovered_components:
            reasons.append(
                "Recoveries confirmed: "
                + ", ".join(sorted(recovered_components))
            )

        if new_announcements:
            announcement_descriptions = [
                f"{item['event_id']} ({item['component']} at "
                f"{item['disconnection_time']})"
                for item in new_announcements
            ]

            reasons.append(
                "New announced disconnections entering planning "
                "horizon: "
                + ", ".join(announcement_descriptions)
            )

        if charger_failures:
            reasons.append(
                "Reduced charger availability: "
                + ", ".join(sorted(charger_failures))
            )

        if not reasons:
            reasons.append(
                "No new failure, recovery, or announced "
                "disconnection event."
            )

        decision = {
            "timestamp": timestamp,
            "mode": self.current_mode,
            "horizon_hours": self.NORMAL_HORIZON,
            "reoptimization_required": reoptimization_required,
            "reason": " ".join(reasons),
            "active_failures": sorted(active_failures),
            "critical_failures": sorted(critical_failures),
            "charger_failures": sorted(charger_failures),
            "new_failures": sorted(new_failures),
            "recovered_components": sorted(recovered_components),
            "new_announcements": new_announcements
        }

        self.last_decision = decision

        return decision

    def get_current_mode(self):
        return self.current_mode

    def get_last_decision(self):
        return self.last_decision
