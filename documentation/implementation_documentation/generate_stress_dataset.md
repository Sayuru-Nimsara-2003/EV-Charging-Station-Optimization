# Synthetic Stress-Test Dataset Generator (`generate_stress_dataset.py`)

## Overview

The `generate_stress_dataset.py` module generates a multi-day, high-severity synthetic operating dataset designed to benchmark the resilience of the microgrid and EV-charging dispatch optimizer under extreme operating conditions.

Unlike nominal training or baseline simulation datasets, this generator injects severe monsoon-like cloud streaks, a `+35%` EV charging demand surge, Time-of-Use (ToU) tariff schedules, and overlapping announced and unannounced equipment outages across grid, PV, battery, diesel generator, and EV charger assets. All outputs are written to a dedicated `stress_test/` subdirectory (`cfg.DATA_DIR / "stress_test"`) so baseline datasets remain untouched.

## 1. Synthetic Environmental & Load Modeling

### 1.1 Weather & Solar PV Generation

**Functions:** `generate_weather()`, `generate_solar_generation()`

Hourly meteorological profiles are generated over `STRESS_DAYS` (`14` days starting `2026-04-01`, totaling `336` hourly intervals):

- **Severe Cloud Cover (`stress_mode=True`):** Daily baseline cloud cover is drawn uniformly from \([0.25, 0.92]\), with `30%` of days designated as severe overcast streaks where daily cloud cover rises to \([0.82, 0.98]\), plus hourly Gaussian noise \(\mathcal{N}(0, 0.12^2)\) clipped to \([0, 1]\).
- **Solar Irradiance & Temperature:** Clear-sky irradiance follows a half-sine daylight curve peaking at \(900\,\text{W/m}^2\) between `06:00` and `18:00`, attenuated by cloud cover:

\[
I(t) = 900 \cdot \max\!\left(0,\; \sin\!\left(\frac{\pi(h - 6)}{12}\right)\right) \cdot \left(1 - 0.80 \, c(t)\right)
\]

Ambient temperature oscillates around \(27.0^\circ\text{C}\) with seasonal (\(\pm 1.5^\circ\text{C}\)), diurnal (\(\pm 3.0^\circ\text{C}\)), and Gaussian (\(\sigma = 1.0^\circ\text{C}\)) components.
- **PV Energy Conversion:** Irradiance is converted to hourly electrical energy (`solar_generation_kwh`) using rated PV capacity (`cfg.PV_CAPACITY_KWP`), system efficiency (`cfg.PV_SYSTEM_EFFICIENCY`), inverter clipping (`cfg.PV_INVERTER_CAPACITY_KW`), and interval duration (`cfg.TIME_STEP_HOURS`):

\[
E_{\text{PV}}(t) = \min\!\left(P_{\text{PV,inv}},\; P_{\text{PV,rated}} \cdot \frac{I(t)}{1000} \cdot \eta_{\text{PV}}\right) \cdot \Delta t
\]

### 1.2 EV Charging Demand Surge Simulation

**Function:** `generate_ev_sessions()`

Vehicle arrivals and charger occupancy are simulated using a non-homogeneous Poisson arrival process across discrete DC fast chargers and AC Level-2 ports:

- **Arrival Intensity:** Distinct 24-hour weekday and weekend arrival rate curves are scaled by a weekly sinusoidal factor, a daytime rush-hour boost (`1.15×` between `08:00` and `20:00`), and `stress_multiplier = 1.35`.
- **Session Archetypes:** Each arriving vehicle is assigned to `"quick_charge"`, `"commuter"`, or `"long_stay"` using time-of-day and weekend probability distributions, matched to free DC or AC connectors, and assigned triangularly distributed power limits, dwell durations (`1–8` hours), and energy requirements (`6–48` kWh).
- **Grid-Side Demand Aggregation:** Charger losses are accounted for via `DC_CHARGER_EFFICIENCY` and `AC_CHARGER_EFFICIENCY`, producing hourly `ev_demand_kwh`, `ev_arrivals`, `active_ev_sessions`, and individual session records.

### 1.3 Time-of-Use Tariff Classification

**Function:** `generate_tariff_periods()`

Each hourly timestamp is mapped to a Ceylon Electricity Board (CEB)-style three-tier Time-of-Use tariff period:

| Period Label | Hours of Day | Tariff Tier |
|---|---|---|
| `"peak"` | `18:00 – 21:59` | Evening peak tariff window |
| `"day"` | `06:00 – 17:59` | Standard daytime tariff window |
| `"off_peak"` | `22:00 – 05:59` | Overnight off-peak tariff window |

## 2. Compound Outage & Stress Event Injection

**Functions:** `generate_simulation_events()`, `create_event()`, `generate_announced_schedule()`, `generate_availability()`, `expand_event_log()`

To test islanded microgrid survival and multi-asset fault tolerance, `generate_simulation_events()` injects two layers of outages across all nine monitored components (`grid`, `pv_system`, `battery`, `generator`, `dc_charger_1`, and `ac_charger_1`–`ac_charger_4`):

### 2.1 Weekly Deterministic Compound Crisis Scenarios

For every 7-day block in the simulation horizon, seven structured multi-hour stress scenarios (`A` through `G`) are scheduled:

| Scenario | Day | Injected Faults & Overlaps | Class | Operational Challenge |
|---|:---:|---|---|---|
| **A** | Day 1 | `grid` offline (`8 h`) + `ac_charger_1` fault (`7 h`) | Mixed | Long scheduled grid islanding with simultaneous bay loss. |
| **B** | Day 2 | `grid` blackout (`7 h`, starting `16:00`) | Unannounced | Sudden evening peak blackout with zero advance warning. |
| **C** | Day 3 | `pv_system` outage (`10 h`) + `dc_charger_1` fault (`8 h`) | Mixed | Daytime solar loss paired with fast-charger thermal shutdown. |
| **D** | Day 4 | `battery` maintenance (`9 h`) + `grid` blackout (`8 h`) | Mixed | **Compound Crisis:** Sudden grid loss while storage is offline, forcing pure diesel-PV operation. |
| **E** | Day 5 | `generator` fuel fault (`12 h`) + `grid` outage (`6 h`) | Mixed | Backup diesel unavailable during afternoon substation switching. |
| **F** | Day 6 | `dc_charger_1` (`9 h`) + `ac_charger_2` (`8 h`) + `ac_charger_4` (`7 h`) | Mixed | Multi-charger cascade knocking out 3 of 5 charging bays simultaneously. |
| **G** | Day 7 | `grid` storm blackout (`10 h`) + `pv_system` trip (`6 h`) | Unannounced | Prolonged storm blackout with concurrent solar string loss. |

### 2.2 Stochastic Odd-Day Stress Injections

On every odd-numbered day (`day = 1, 3, 5, ...`), an additional random outage (`6–12` hours starting between `06:00` and `16:00`) is injected on a randomly chosen component, marked as `announced` (`1`) with probability `0.45` and `unannounced` (`0`) with probability `0.55`.

**Design justification:** Separating `announced` events (exposed in advance via `simulation_announcements.csv` so the optimizer can pre-charge) from `unannounced` events (hidden until real-time execution) enables realistic evaluation of both predictive planning and reactive reserve margins.

## 3. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `generate_weather(...)` | Simulates hourly irradiance, cloud cover, and ambient temperature with monsoon streaks. | `timestamps`, `rng`, `stress_mode` | `pd.DataFrame` of weather features. |
| `generate_solar_generation(weather)` | Converts hourly irradiance into inverter-clipped PV generation (`kWh`). | `weather` (`pd.DataFrame`) | `np.ndarray` of hourly PV generation (`kWh`). |
| `generate_ev_sessions(...)` | Simulates Poisson EV arrivals, connector allocation, and grid-side charging demand. | `timestamps`, `rng`, `stress_multiplier` | Tuple `(hourly_demand, hourly_arrivals, hourly_active_sessions, sessions_df)`. |
| `generate_tariff_periods(timestamps)` | Classifies hours into `"peak"`, `"day"`, or `"off_peak"` tariff periods. | `timestamps` (`DatetimeIndex`) | `list[str]` of tariff period labels. |
| `generate_simulation_events(...)` | Builds weekly compound outage scenarios plus stochastic odd-day stress events. | `timestamps`, `rng` | Sorted `pd.DataFrame` of failure/maintenance intervals. |
| `generate_announced_schedule(events)` | Filters `announced == 1` events into an advance disconnection notice table. | `events` (`pd.DataFrame`) | `pd.DataFrame` of announced disconnections. |
| `generate_availability(timestamps, events)` | Converts event intervals into hourly binary (`0`/`1`) availability flags for all 9 components. | `timestamps`, `events` | `pd.DataFrame` of binary `*_available` columns. |
| `expand_event_log(events)` | Expands each event interval into paired `"failure"` and `"recovery"` transition timestamps. | `events` (`pd.DataFrame`) | Chronological `pd.DataFrame` of state transitions. |
| `generate_stress_dataset(...)` | Orchestrates weather, solar, EV, tariff, event, and availability generation. | `start_date`, `number_of_days`, `random_seed` | Tuple `(hourly_data, sessions, events)`. |
| `main()` | Generates the 14-day stress dataset (`seed = cfg.RANDOM_SEED + 99`), exports 5 CSVs, and prints outage statistics. | None | `None`; writes CSV artifacts to `OUTPUT_DIR`. |

## 4. Generated Output Artifacts

Running `main()` writes five synchronized CSV datasets into `cfg.DATA_DIR / "stress_test"`:

| Output File | Description |
|---|---|
| `simulation_hourly.csv` | Complete 336-hour time series combining timestamps, calendar indicators, `tariff_period`, weather, `solar_generation_kwh`, `ev_demand_kwh`, session counts, and all 9 binary `*_available` flags. |
| `simulation_ev_sessions.csv` | Session-level log of individual EV arrivals, dwell durations, assigned connectors, and requested kWh. |
| `simulation_events.csv` | Master table of injected outage intervals (`start_time`, `end_time`, `duration_hours`, `announced`, `outage_class`, `reason`). |
| `simulation_announcements.csv` | Subset of scheduled outages (`announced == 1`) available to the forecaster/optimizer ahead of time. |
| `simulation_event_log.csv` | Chronological stream of discrete `"failure"` and `"recovery"` transitions for event-driven simulation replays. |

## 5. Pipeline Integration & Overall Role

`generate_stress_dataset.py` serves as the out-of-distribution stress benchmark for the energy management pipeline:

| Module / Stage | Integration |
|---|---|
| `config/system_config.py` | Supplies `DATA_DIR`, `INTERVALS_PER_DAY`, `TIME_STEP_HOURS`, `RANDOM_SEED`, PV ratings, and AC/DC charger capacities and efficiencies. |
| ML Forecasting Models | Consumes `simulation_hourly.csv` and `simulation_announcements.csv` to test forecast accuracy under high-variance weather and EV surges. |
| ga/optimizer.py & simulation/energy_simulator.py | Uses simulation_hourly.csv in rolling-horizon evaluation to verify that the GA maintains feasible operation, minimizes unserved EV demand, and survives unannounced blackouts without violating hardware limits. |