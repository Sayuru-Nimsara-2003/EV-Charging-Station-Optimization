from control import (
    EventManager,
    FailureMonitor,
    AdaptiveController
)


def main():
    event_manager = EventManager()

    failure_monitor = FailureMonitor(
        recovery_confirmation_hours=2
    )

    adaptive_controller = AdaptiveController(
        event_manager
    )

    timestamps = event_manager.get_all_timestamps()

    print("=" * 70)
    print("FAILURE-AWARE CONTROL SYSTEM TEST")
    print("=" * 70)

    for timestamp in timestamps:
        state = event_manager.get_state(timestamp)

        monitor_state = failure_monitor.update(
            availability=state["availability"],
            timestamp=timestamp
        )

        decision = adaptive_controller.evaluate(
            monitor_state
        )

        if (
            decision["reoptimization_required"]
            or decision["mode"] == "emergency"
        ):
            print(f"\nTimestamp: {timestamp}")
            print(f"Mode: {decision['mode']}")
            print(f"Horizon: {decision['horizon_hours']} hours")
            print(f"Reason: {decision['reason']}")

            if monitor_state["new_failures"]:
                print(
                    "New failures:",
                    monitor_state["new_failures"]
                )

            if monitor_state["recovered_components"]:
                print(
                    "Confirmed recoveries:",
                    monitor_state["recovered_components"]
                )

            if monitor_state["recovery_pending"]:
                print(
                    "Recovery pending:",
                    monitor_state["recovery_pending"]
                )

    print("\nControl system test completed.")


if __name__ == "__main__":
    main()