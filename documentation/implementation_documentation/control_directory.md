# Control & Fault-Management Subsystem (`control/`)

## Overview
The `control/` package provides the real-time situational awareness, fault detection, and supervisory decision-making layer for the EV Charging Station Energy Management System (EMS). At each hourly rolling-horizon step, it tracks asset availability across all **9 microgrid and charging components**, filters transient telemetry glitches via multi-hour recovery confirmation, monitors scheduled utility disconnections, and determines whether the Genetic Algorithm (GA) optimizer must switch operating modes or trigger an immediate re-optimization.

```text
control/
├── event_manager.py         # Ground-truth state telemetry & leak-free advance announcements
├── failure_monitor.py       # Stateful fault tracking & multi-hour recovery debouncing
└── adaptive_controller.py   # Supervisory mode switching ("normal" vs. "failure_aware") & re-optimization triggers
```

---

## 1. End-to-End Control Pipeline

During each hourly simulation step $t$, data flows sequentially through the three modules:

1. **`EventManager.get_state(t)`** reads the current binary availability (`1` = online, `0` = offline) of all 9 assets and returns currently active fault metadata—deliberately stripping future event durations or recovery times.
2. **`FailureMonitor.update(availability, t)`** compares current readings against internal fault memory to detect new outages and requires `recovery_confirmation_hours` (default: `2` consecutive online hours) before clearing an active fault.
3. **`AdaptiveController.evaluate(monitor_state, t)`** combines confirmed fault states with newly visible scheduled disconnections (`get_announced_disconnections(t, 24)`) to select the controller mode (`"normal"` or `"failure_aware"`) and flag whether schedule re-optimization is required.

---

## 2. Monitored Microgrid & Charging Assets

`EventManager` partitions the 9 station components into two functional tiers:

| Tier | Component Identifiers | Availability Columns | Operational Impact |
| :--- | :--- | :--- | :--- |
| **Critical Microgrid Assets** (`CRITICAL_COMPONENTS`) | `grid`, `pv_system`, `battery`, `generator` | `grid_available`, `pv_system_available`, `battery_available`, `generator_available` | Directly alters station power balance, islanding capability, or energy storage capacity. |
| **EV Charging Dispensers** (`CHARGER_COMPONENTS`) | `dc_charger_1`, `ac_charger_1`, `ac_charger_2`, `ac_charger_3`, `ac_charger_4` | `dc_charger_1_available`, `ac_charger_1_available` – `ac_charger_4_available` | Reduces maximum deliverable EV charging capacity (kW) and alters fleet efficiency. |

---

## 3. Module Specifications

### 3.1 `control/event_manager.py` (`EventManager`)
Manages simulation event datasets and enforces **strict causality (anti-leakage)** between ground-truth evaluation logs and planning inputs.

* **Managed Datasets (`data_dir`):**
  * `simulation_hourly.csv`: Hourly time series with consecutive 1-hour intervals and binary (`0`/`1`) availability flags.
  * `simulation_events.csv`: Ground-truth failure intervals (`start_time`, `end_time`, `duration_hours`, `announced`, `outage_class`) retained strictly for validation and post-run evaluation.
  * `simulation_announcements.csv`: Advance disconnection notices (`event_id`, `component`, `disconnection_time`, `announced == 1`, `reason`). Validated at load time to ensure **no recovery or duration columns** (`end_time`, `recovery_time`, `duration_hours`, `actual_recovery_time`) are exposed.
  * `simulation_event_log.csv`: Discrete state-transition log used to query fault onset events (`get_transitions`).
* **Key Methods:**
  * `get_state(timestamp) -> dict`: Returns current component `availability`, `active_failures`, `critical_failures`, `charger_failures`, `announced_grid_outage`, `unannounced_grid_outage`, and active event metadata (excluding `end_time` and `duration_hours`).
  * `get_announced_disconnections(start_time, horizon_hours=24) -> pd.DataFrame`: Returns scheduled disconnections falling within `[start_time, start_time + horizon_hours)`.
  * `get_next_announced_disconnection(timestamp) -> dict | None`: Retrieves the next upcoming scheduled disconnection strictly after `timestamp`.
  * `get_transitions(timestamp) -> pd.DataFrame`: Returns failure transition records occurring exactly at `timestamp`.

---

### 3.2 `control/failure_monitor.py` (`FailureMonitor`)
Maintains stateful fault tracking and prevents premature return to normal dispatch when an intermittent component flickers back online.

* **Initialization (`__init__(recovery_confirmation_hours=2)`):**
  * `active_failures` (`set`): Components currently classified as faulted.
  * `recovery_counters` (`dict`): Tracks consecutive available (`1`) observations per faulted component.
  * `initialized` (`bool`): On the very first `update()` call, any component reading `0` is immediately registered in `active_failures` and `new_failures`.
* **State Transition Rules (`update(availability, timestamp=None) -> dict`):**
  * **Fault Onset / Persistence (`available == 0`):** Resets any pending recovery counter for that component (`recovery_counters.pop(component, None)`) and adds the component to `active_failures` (and `new_failures` if newly failed).
  * **Recovery Debouncing (`available == 1` while in `active_failures`):** Increments `recovery_counters[component]`. Only once `recovery_counters[component] >= recovery_confirmation_hours` is the component removed from `active_failures` and listed in `recovered_components`.
* **Helper Queries:**
  * `is_failed(component) -> bool`
  * `has_critical_failure(critical_components) -> bool`
  * `has_charger_failure(charger_components) -> bool`
  * `reset() -> None`: Clears active faults, counters, and initialization state.

---

### 3.3 `control/adaptive_controller.py` (`AdaptiveController`)
Acts as the supervisory decision layer bridging `FailureMonitor` and `EventManager` with the 24-hour GA dispatch optimizer (`NORMAL_HORIZON = 24`).

* **Supervisory Modes (`current_mode`):**
  * **`"normal"`:** All 9 microgrid and charger components are operational (`active_failures` is empty).
  * **`"failure_aware"`:** One or more components have an active confirmed failure (`bool(active_failures)` is `True`).
* **Re-Optimization Trigger Logic (`evaluate(monitor_state, timestamp=None) -> dict`):**
  * Scans `event_manager.get_announced_disconnections(timestamp, 24)` and tracks seen `event_id` values in `processed_announcements` so each scheduled outage triggers an alert exactly once when it enters the 24-hour lookahead window.
  * Sets `reoptimization_required = True` whenever **any** of the following occur:
    1. `new_failures` is non-empty.
    2. `recovered_components` is non-empty.
    3. `new_announcements` enters the 24-hour planning horizon.
* **Decision Output (`decision` dictionary):**
  Returns `timestamp`, `mode`, `horizon_hours` (`24`), `reoptimization_required`, a human-readable `reason` summary string, `active_failures`, `critical_failures`, `charger_failures`, `new_failures`, `recovered_components`, and `new_announcements`.
