
import math


class FailureMonitor:
    def __init__(self, recovery_confirmation_hours=2):

        if (
            not isinstance(recovery_confirmation_hours, int)
            or isinstance(recovery_confirmation_hours, bool)
            or recovery_confirmation_hours < 1
        ):
            raise ValueError(
                "Recovery confirmation hours must be an integer of at least 1."
            )

        self.recovery_confirmation_hours = recovery_confirmation_hours
        self.active_failures = set()
        self.recovery_counters = {}
        self.initialized = False

    def update(self, availability, timestamp=None):

        if not isinstance(availability, dict):
            raise TypeError("Availability must be a dictionary.")

        new_failures = []
        recovered_components = []

        for component, raw_value in availability.items():

            if isinstance(raw_value, bool):
                raise ValueError(
                    f"Availability for {component} must be numeric 0 or 1."
                )

            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"Invalid availability value for {component}: {raw_value}"
                )

            if not math.isfinite(value) or value not in (0.0, 1.0):
                raise ValueError(
                    f"Availability for {component} must be exactly 0 or 1."
                )

            available = int(value)

            if not self.initialized:

                if available == 0:
                    self.active_failures.add(component)
                    new_failures.append(component)

                continue

            if available == 0:

                # An unavailable reading resets pending recovery.
                self.recovery_counters.pop(component, None)

                if component not in self.active_failures:
                    self.active_failures.add(component)
                    new_failures.append(component)

            elif component in self.active_failures:

                # Require consecutive available readings.
                self.recovery_counters[component] = (
                    self.recovery_counters.get(component, 0) + 1
                )

                if (
                    self.recovery_counters[component]
                    >= self.recovery_confirmation_hours
                ):
                    self.active_failures.remove(component)
                    self.recovery_counters.pop(component, None)
                    recovered_components.append(component)

        self.initialized = True

        return {
            "timestamp": timestamp,
            "new_failures": sorted(new_failures),
            "recovered_components": sorted(recovered_components),
            "active_failures": sorted(self.active_failures),
            "recovery_pending": dict(self.recovery_counters)
        }

    def is_failed(self, component):
        return component in self.active_failures

    def has_critical_failure(self, critical_components):
        return bool(
            self.active_failures.intersection(critical_components)
        )

    def has_charger_failure(self, charger_components):
        return bool(
            self.active_failures.intersection(charger_components)
        )

    def reset(self):
        self.active_failures.clear()
        self.recovery_counters.clear()
        self.initialized = False
