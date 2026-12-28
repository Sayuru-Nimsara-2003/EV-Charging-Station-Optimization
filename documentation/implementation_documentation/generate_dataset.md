# Synthetic Dataset Generator (`generate_dataset.py`)

## Overview
This script generates synthetic meteorological, solar PV generation, electric vehicle (EV) charging demand, time-of-use tariff, and component availability datasets for the **EV Charging Station Energy Management System (EMS)**. 

It produces two completely independent time-series datasets using distinct random seeds:
1. **Historical Dataset (`2026-01-01` onward):** Clean baseline operating data (`include_outages=False`) used to train, validate, and test Machine Learning forecasting models.
2. **Simulation Dataset (`2026-04-01` onward):** Evaluation period data (`include_outages=True`) injected with deterministic scheduled maintenance and unexpected component failures to benchmark the rolling-horizon Genetic Algorithm (GA) and baseline controllers.

---

## 1. Constants & Monitored Components

| Constant | Value | Description |
| :--- | :--- | :--- |
| `HISTORICAL_START` | `"2026-01-01"` | Start timestamp for the ML training/validation/test dataset. |
| `SIMULATION_START` | `"2026-04-01"` | Start timestamp for the EMS optimization benchmark dataset. |
| `OUTPUT_DIR` | `cfg.DATA_DIR` | Target directory where generated `.csv` datasets are saved. |
| `COMPONENTS` | 9 hardware units | `grid`, `pv_system`, `battery`, `generator`, `dc_charger_1`, `ac_charger_1`–`4`. |

---

## 2. Core Data Generation Functions

### `generate_weather(timestamps, rng)`
Simulates tropical Sri Lankan meteorological conditions at hourly resolution:
* **Cloud Cover (`cloud_cover`):** Draws a daily baseline cloud factor $\sim \mathcal{U}(0.1, 0.75)$ plus hourly Gaussian noise $\mathcal{N}(0, 0.12)$, clipped to $[0, 1]$.
* **Solar Irradiance (`solar_irradiance_wm2`):** Models a sinusoidal daytime curve between `06:00` and `18:00` peaking at $900\text{ W/m}^2$ under clear skies, attenuated by cloud cover:
  $$I_{\text{actual}} = 900 \cdot \max\left(0, \sin\left(\frac{\pi (\text{hour} - 6)}{12}\right)\right) \cdot (1 - 0.75 \cdot \text{cloud})$$
* **Ambient Temperature (`ambient_temperature_c`):** Models a $27.0^\circ\text{C}$ annual mean modulated by seasonal ($\pm 1.5^\circ\text{C}$) and diurnal ($\pm 3.0^\circ\text{C}$) sine waves plus $\mathcal{N}(0, 1.0)$ noise.

### `generate_solar_generation(weather)`
Converts simulated irradiance into hourly AC energy output ($\text{kWh}$):
* Scales irradiance by `cfg.PV_CAPACITY_KWP` ($60.5\text{ kWp}$) and `cfg.PV_SYSTEM_EFFICIENCY` ($0.95$).
* Caps active power at `cfg.PV_INVERTER_CAPACITY_KW` ($60.0\text{ kW}$) before multiplying by `cfg.TIME_STEP_HOURS`.

### `generate_ev_sessions(timestamps, rng)`
Simulates physical charger occupancy, driver arrival behavior, and hourly energy demand across the 6-bay hybrid station:
* **Connector Pool:** Tracks individual departure timestamps for DC fast ports (`DC_1`, `DC_2`, sharing `DC_CHARGER_OUTPUT_POWER_KW`) and four AC Level 2 ports (`AC_1`–`AC_4` at $11.0\text{ kW}$ each).
* **Arrival Profiles:** Uses distinct 24-hour arrival rate curves for weekdays (morning commute peak `08:00` and evening peak `18:00`) vs. weekends (broad midday retail/leisure peak `11:00–14:00`), modulated by a $\pm 10\%$ weekly cycle and low-variance stochastic rounding.
* **Driver Archetypes & Routing:** Classifies arrivals into three behavioral profiles based on time of day:
  * **`quick_charge`:** Prioritizes DC bays (`1 hr` dwell, $22\text{–}45\text{ kWh}$); falls back to AC (`1–2 hrs`, $6\text{–}13\text{ kWh}$).
  * **`commuter`:** Prefers AC bays (`2–4 hrs`, $10\text{–}22\text{ kWh}$); uses DC only if all AC bays are occupied.
  * **`long_stay`:** Strictly uses AC bays (`5–8 hrs`, $20\text{–}38\text{ kWh}$) and never blocks DC fast chargers.
* **Energy Accounting:** Caps requested energy by physical charger/vehicle power limits over the dwell duration and divides delivered battery energy by charger efficiency (`0.94` DC / `0.92` AC) so `hourly_demand` reflects total AC station draw.
* **Returns:** `(hourly_demand, hourly_arrivals, hourly_active_sessions, sessions_df)`.

### `generate_tariff_periods(timestamps)`
Maps each hourly timestamp to its corresponding **PUCSL EVC-2** tariff tier:
* **`peak`:** `18:00 – 21:59` (`18 <= hour < 22`)
* **`day`:** `06:00 – 17:59` (`6 <= hour < 18`)
* **`off_peak`:** `22:00 – 05:59`

---

## 3. Outage & Event Simulation Functions

### `generate_simulation_events(timestamps)`
Injects a deterministic sequence of 8 component outage scenarios during the first week of the simulation horizon to test EMS resilience under both advance-notice maintenance and sudden faults:

| Event ID | Component | Start Offset | Duration | Class |
| :--- | :--- | :--- | :--- | :--- |
| `EVT_001` | `grid` | Hour `10` (Day 1) | `3 hrs` | Announced |
| `EVT_002` | `grid` | Hour `35` (Day 2) | `2 hrs` | Unannounced |
| `EVT_003` | `pv_system` | Hour `58` (Day 3) | `4 hrs` | Announced |
| `EVT_004` | `battery` | Hour `80` (Day 4) | `3 hrs` | Announced |
| `EVT_005` | `generator` | Hour `105` (Day 5) | `4 hrs` | Unannounced |
| `EVT_006` | `dc_charger_1` | Hour `125` (Day 6) | `5 hrs` | Announced |
| `EVT_007` | `ac_charger_2` | Hour `127` (Day 6) | `3 hrs` | Unannounced |
| `EVT_008` | `ac_charger_4` | Hour `151` (Day 7) | `4 hrs` | Announced |

### `generate_announced_schedule(events)`
Filters `events` where `announced == 1` to create a forward-looking maintenance schedule (`disconnection_time` without end times, preserving realistic restoration uncertainty for the rolling-horizon EMS).

### `generate_availability(timestamps, events)`
Constructs binary availability flags (`1` = operational, `0` = unavailable) for all 9 components across every hourly timestamp (`[start_time, end_time)`).

### `expand_event_log(events)`
Expands each event interval into paired `failure` (start) and `recovery` (end) transition records sorted chronologically.

---

## 4. Pipeline Execution & Output Files

### `generate_dataset(start_date, number_of_days, random_seed, include_outages=False)`
Orchestrates timestamp indexing, weather, solar generation, EV sessions, tariff labeling, and availability assembly into a unified hourly `DataFrame`.

### `main()`
Executes the full data generation workflow and exports six `.csv` artifacts to `cfg.DATA_DIR`:

| Output File | Description |
| :--- | :--- |
| `historical_hourly.csv` | 90-day (`2,160` rows) clean hourly dataset for ML forecasting (`seed = 42`). |
| `simulation_hourly.csv` | 90-day (`2,160` rows) hourly evaluation dataset with component outages (`seed = 43`). |
| `simulation_ev_sessions.csv` | Session-level log of every EV arrival, connector assignment, dwell time, and energy requirement. |
| `simulation_events.csv` | Ground-truth table of outage intervals (`start_time`, `end_time`, `duration_hours`, `outage_class`). |
| `simulation_announcements.csv` | Advance-notice maintenance schedule visible to the EMS prior to disconnection. |
| `simulation_event_log.csv` | Chronological stream of `failure` and `recovery` state transitions. |

---

## 5. Dependencies & Integration
* **Upstream Dependencies:** `numpy`, `pandas`, and `config.system_config`.
* **Downstream Consumers:**
  * `historical_hourly.csv` feeds the ML forecasting training pipeline (`forecasting_utils.py`).
  * `simulation_hourly.csv` and `simulation_announcements.csv` feed the physical simulation engine and rolling-horizon GA optimizer.

## 6. Generated Dataset Schemas
#### A. `historical_hourly.csv` & `simulation_hourly.csv` (22 Columns, 2,160 Rows)

| Column | Data Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `timestamp` | `datetime` | `YYYY-MM-DD HH:MM:SS` | Hourly timestamp index (`freq="h"`). |
| `hour` | `int` | `0–23` | Hour of the day. |
| `day_of_week` | `int` | `0–6` | Day of week (`0` = Monday, `6` = Sunday). |
| `day_of_year` | `int` | `1–365` | Ordinal day of the year. |
| `is_weekend` | `int` | `0` or `1` | Binary flag (`1` for Saturday/Sunday). |
| `tariff_period` | `str` | `peak`, `day`, `off_peak` | PUCSL EVC-2 time-of-use tier. |
| `solar_irradiance_wm2` | `float` | $\text{W/m}^2$ | Simulated global horizontal irradiance. |
| `cloud_cover` | `float` | `0.0–1.0` | Fractional cloud cover (`0` = clear, `1` = overcast). |
| `ambient_temperature_c` | `float` | $^\circ\text{C}$ | Ambient air temperature. |
| `solar_generation_kwh` | `float` | $\text{kWh}$ | Net AC PV generation delivered during the hour. |
| `ev_demand_kwh` | `float` | $\text{kWh}$ | Total AC charging energy demanded across all active bays (efficiency-adjusted). |
| `ev_arrivals` | `float` | Vehicles | Number of new EV arrivals during the hour. |
| `active_ev_sessions` | `float` | Vehicles | Total vehicles actively occupying bays during the hour. |
| `grid_available` | `int` | `0` or `1` | Utility grid availability (`1` = online, `0` = outage). |
| `pv_system_available` | `int` | `0` or `1` | Solar PV system availability. |
| `battery_available` | `int` | `0` or `1` | Stationary BESS availability. |
| `generator_available` | `int` | `0` or `1` | Backup diesel generator availability. |
| `dc_charger_1_available` | `int` | `0` or `1` | Dual-port DC fast charger availability. |
| `ac_charger_1_available` | `int` | `0` or `1` | AC Level 2 charger #1 availability. |
| `ac_charger_2_available` | `int` | `0` or `1` | AC Level 2 charger #2 availability. |
| `ac_charger_3_available` | `int` | `0` or `1` | AC Level 2 charger #3 availability. |
| `ac_charger_4_available` | `int` | `0` or `1` | AC Level 2 charger #4 availability. |

#### B. `simulation_ev_sessions.csv` (10 Columns)

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `session_id` | `str` | Unique identifier (`EV_00001`, `EV_00002`, ...). |
| `session_type` | `str` | Driver behavioral archetype (`quick_charge`, `commuter`, or `long_stay`). |
| `arrival_time` | `datetime` | Timestamp when the EV plugged in. |
| `departure_time` | `datetime` | Timestamp when the EV unplugged and freed the bay. |
| `connector_id` | `str` | Assigned charger port (`DC_1`, `DC_2`, `AC_1`–`AC_4`). |
| `charger_type` | `str` | Charger category (`DC` or `AC`). |
| `required_energy_kwh` | `float` | Total battery energy requested ($\text{kWh}$), capped by physical dwell limits. |
| `maximum_charging_power_kw` | `float` | Effective charging power limit ($\min(\text{charger rating}, \text{vehicle acceptance})$). |
| `charging_efficiency` | `float` | Charger conversion efficiency (`0.94` for DC, `0.92` for AC). |
| `parking_duration_hours` | `int` | Total dwell duration in hours. |

#### C. `simulation_events.csv`, `simulation_announcements.csv`, & `simulation_event_log.csv`
* **`simulation_events.csv` (9 columns):** `event_id`, `component`, `event_type` (`"failure"`), `start_time`, `end_time`, `duration_hours`, `announced` (`0`/`1`), `outage_class` (`"announced"`/`"unannounced"`), `reason`.
* **`simulation_announcements.csv` (5 columns):** `event_id`, `component`, `disconnection_time`, `announced` (`1`), `reason`.
* **`simulation_event_log.csv` (7 columns):** `event_id`, `component`, `event_type` (`"failure"` or `"recovery"`), `event_time`, `announced`, `outage_class`, `reason`.

