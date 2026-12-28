# Physical Energy Simulation Engine (`simulation/energy_simulator.py`)

## Overview
The `simulation/energy_simulator.py` module serves as the deterministic physical plant model for the EV Charging Station Energy Management System (EMS). Given actual or forecasted operating conditions alongside a candidate dispatch schedule, it enforces equipment ratings, component availability flags, charging efficiencies, and energy conservation laws—clipping infeasible dispatch requests to physically realizable values while logging every constraint violation.

---

## 1. Microgrid Assets & Tariff Configuration

The simulator models an AC-coupled hybrid charging hub configured via `config/system_config.py`:

* **Charging Dispenser Fleet (`CHARGERS`):**
  * **DC Fast Charger (`dc_charger_1`):** Rated at `cfg.DC_CHARGER_OUTPUT_POWER_KW` with conversion efficiency `cfg.DC_CHARGER_EFFICIENCY`.
  * **AC Level 2 Chargers (`ac_charger_1` – `ac_charger_N`):** Dynamically registered up to `cfg.AC_CHARGER_COUNT`, each rated at `cfg.AC_CHARGER_OUTPUT_POWER_KW` with efficiency `cfg.AC_CHARGER_EFFICIENCY`.
  * **Dynamic Fleet Capacity (`get_available_chargers`):** Aggregates operational charger power limits and computes a capacity-weighted conversion efficiency ($\eta_{\text{chg}}$) across active chargers at each time step.
* **CEB Time-of-Use Tariffs (`TARIFF_RATES`):**
  Maps `"peak"`, `"day"`, and `"off_peak"` periods to their respective per-kWh utility import rates (`GRID_TARIFF_PEAK_PER_KWH`, `GRID_TARIFF_DAY_PER_KWH`, `GRID_TARIFF_OFF_PEAK_PER_KWH`).

---

## 2. Single-Interval Physical Simulation (`simulate_hour`)

For each time step $\Delta t = \text{cfg.TIME\_STEP\_HOURS}$, `simulate_hour()` executes a strict physical validation and dispatch-clipping pipeline:

### 2.1 Asset Availability & Equipment Constraints
Any requested setpoint exceeding physical ratings or requesting power from an offline asset (`available == 0`) appends a descriptive message to `violations` and clips the action:

| Subsystem | Physical & Operational Enforcement Rules |
| :--- | :--- |
| **Solar PV Inverter** | Clips raw generation at inverter capacity ($P_{\text{PV, inv}} \cdot \Delta t$) and zeroes output if `pv_system_available == 0`. |
| **Utility Grid** | Zeroes import during outages (`grid_available == 0`); otherwise caps import at `GRID_MAX_IMPORT_POWER_KW`. |
| **Stationary Battery** | Blocks operation if offline or if simultaneous charging and discharging are requested ($P_{\text{ch}} > 0 \land P_{\text{dis}} > 0$). Caps power at `BATTERY_MAX_CHARGE_POWER_KW` / `BATTERY_MAX_DISCHARGE_POWER_KW` and limits energy transfer by remaining storage headroom ($E_{\max} - E_{\text{start}}$) and usable reserve ($E_{\text{start}} - E_{\min}$). |
| **Diesel Generator** | Zeroes output if offline or `generator_on == 0`. When active (`generator_on == 1`), clamps output within `[GENERATOR_MINIMUM_OUTPUT_KW, GENERATOR_PRIME_POWER_KW]`. |
| **EV Dispensers** | Caps requested charging energy at available fleet capacity ($P_{\text{avail}} \cdot \Delta t$) and actual EV energy demand ($E_{\text{demand}}$). |

### 2.2 Priority-Based Energy Allocation & Conservation
Total available AC bus supply is partitioned into renewable PV ($E_{\text{PV}}$) and dispatchable non-PV supply ($E_{\text{non-PV}} = E_{\text{grid}} + E_{\text{dis}} + E_{\text{gen}}$):

1. **Priority 1 — EV Charging Load:**
   Delivered EV-side energy is bounded by available bus energy scaled by weighted charger efficiency ($\eta_{\text{chg}}$). Unserved EV energy is recorded as $E_{\text{unserved}} = \max(0, E_{\text{demand}} - E_{\text{delivered}})$.
2. **Priority 2 — Stationary Battery Charging:**
   Battery charging is served only from residual supply remaining after EV AC consumption ($E_{\text{total}} - E_{\text{EV, AC}}$).
3. **Source Merit Order (PV First):**
   Total station demand ($E_{\text{EV, AC}} + E_{\text{ch}}$) draws first from $E_{\text{PV}}$; any remaining deficit draws from $E_{\text{non-PV}}$. Unused PV is logged as `pv_curtailed_kwh`, and excess dispatchable generation is logged as `unused_non_pv_supply_kwh`.
4. **Energy Balance Verification:**
   Independently verifies that $|E_{\text{supply}} - E_{\text{consumption}} - E_{\text{surplus}}| \le 10^{-8}\text{ kWh}$.

### 2.3 Battery State-of-Charge Transition
At the end of the interval, battery stored energy updates according to round-trip efficiencies:

$$E_{\text{end}} = \text{clip}\!\left(E_{\text{start}} + E_{\text{ch}}\,\eta_{\text{ch}} - \frac{E_{\text{dis}}}{\eta_{\text{dis}}},\; E_{\min},\; E_{\max}\right)$$

---

## 3. Operating Cost Formulation

Total interval operating cost sums four financial and penalty terms:

$$C_{\text{total}} = C_{\text{grid}} + C_{\text{fuel}} + C_{\text{deg}} + C_{\text{unserved}}$$

* **Grid Import Cost ($C_{\text{grid}}$):** $E_{\text{grid}} \times \text{TARIFF\_RATES}[\text{tariff\_period}]$
* **Generator Fuel Cost ($C_{\text{fuel}}$):** $(E_{\text{gen}} \times \text{FUEL\_CONSUMPTION\_L\_PER\_KWH}) \times \text{FUEL\_PRICE\_PER\_LITRE}$
* **Battery Degradation Cost ($C_{\text{deg}}$):** $(E_{\text{ch}} + E_{\text{dis}}) \times \text{BATTERY\_DEGRADATION\_COST\_PER\_KWH}$
* **Unserved EV Penalty ($C_{\text{unserved}}$):** $E_{\text{unserved}} \times \text{UNSERVED\_EV\_ENERGY\_PENALTY\_PER\_KWH}$

---

## 4. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
| :--- | :--- | :--- | :--- |
| `get_availability(actual, column_name)` | Validates and extracts a binary (`0` or `1`) availability flag (defaulting to `1` if omitted). | `actual` (`dict`/`pd.Series`), `column_name` (`str`) | `int` (`0` or `1`) |
| `get_available_chargers(actual)` | Filters active EV chargers and calculates aggregate kW capacity and weighted efficiency. | `actual` (`dict`/`pd.Series`) | `tuple` (`available_chargers`, `available_capacity`, `weighted_efficiency`) |
| `validate_nonnegative_value(value, name)` | Verifies that a scalar physical or dispatch value is finite and $\ge 0$. | `value`, `name` (`str`) | `float` |
| `simulate_hour(actual, dispatch, battery_energy_kwh)` | Simulates one time step of microgrid physics, clips infeasible requests, updates SoC, and computes costs. | `actual`, `dispatch`, `battery_energy_kwh` (`float`) | `dict` (50+ interval energy, SoC, cost, and violation fields) |
| `simulate_schedule(actual_data, dispatch_schedule, initial_battery_energy)` | Steps sequentially through a multi-hour schedule while carrying battery energy forward across intervals. | `actual_data` (`pd.DataFrame`), `dispatch_schedule` (`pd.DataFrame`), `initial_battery_energy` (`float`) | `pd.DataFrame` (hourly simulation results) |
| `calculate_simulation_metrics(results)` | Aggregates interval logs into summary KPIs (EV fulfilment %, solar utilization %, fuel, costs, violations, max balance error). | `results` (`pd.DataFrame`) | `dict` |
| `create_demo_dispatch(actual_data)` | Generates a simple PV-and-grid-only baseline schedule (without battery or diesel usage) for standalone testing. | `actual_data` (`pd.DataFrame`) | `pd.DataFrame` |
| `main()` | Standalone entry point that loads `data/simulation_hourly.csv`, runs `create_demo_dispatch()`, and saves results/metrics CSVs. | — | `None` |
