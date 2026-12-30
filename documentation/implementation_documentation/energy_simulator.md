# Physical Microgrid & EV Charging Energy Simulator (`simulation/energy_simulator.py`)

## Overview

The `simulation/energy_simulator.py` module implements the discrete-time physical simulation engine for the solar-battery-diesel-grid Electric Vehicle (EV) charging microgrid. It evaluates proposed hourly dispatch schedules against physical equipment limits, component outage flags, energy conservation laws, battery State-of-Charge (SoC) dynamics, diesel fuel consumption curves, and Ceylon Electricity Board (CEB)-style Time-of-Use (ToU) tariffs.

Rather than assuming that every candidate dispatch command is physically achievable, `simulate_schedule()` enforces hardware and energy constraints step-by-step, logs every constraint violation encountered, and computes realized energy flows alongside granular economic and reliability metrics via `calculate_simulation_metrics()`.

## 1. Physical System Modeling & Dispatch Execution

**Function:** `simulate_schedule()`

For each time step \(t \in \{0, \dots, T - 1\}\) of duration \(\Delta t\) (`cfg.TIME_STEP_HOURS`), the simulator resolves realized equipment actions and power balance in five deterministic stages:

### 1.1 Component Availability & Charger Capacity Enforcement

Binary availability flags (`1` = available, `0` = offline) are enforced across all primary assets and individual EV chargers:

- **Primary Assets:** `grid_available`, `pv_system_available`, `battery_available`, and `generator_available`. Any commanded power on an unavailable asset is forced to zero and recorded as a constraint violation.
- **EV Chargers (`_calculate_available_ev_capacity()`):** Aggregates active charger capacities across `dc_charger_1_available` (`cfg.DC_CHARGER_1_POWER_KW`), `dc_charger_2_available` (`cfg.DC_CHARGER_2_POWER_KW`), and `ac_charger_1_available`–`ac_charger_3_available` (`cfg.AC_CHARGER_1_POWER_KW`–`cfg.AC_CHARGER_3_POWER_KW`). Commanded `ev_charging_power_kw` cannot exceed either the active charger ceiling or the forecast EV demand power \(P_{\text{EV,dem}}(t) = E_{\text{EV,dem}}(t) / \Delta t\).

### 1.2 Diesel Generator Commitment & Loading Limits

When `generator_available == 1` and `generator_on == 1`, requested output \(P_{\text{gen,req}}(t)\) must lie within `[cfg.GENERATOR_MINIMUM_OUTPUT_KW, cfg.GENERATOR_PRIME_POWER_KW]`:

- Requests exceeding `GENERATOR_PRIME_POWER_KW` are clipped to prime power and flagged as violations.
- Requests below `GENERATOR_MINIMUM_OUTPUT_KW` are rejected (`generator_output_kw = 0.0`, `generator_on = 0`) and flagged as minimum-loading violations.

### 1.3 Battery State-of-Charge (SoC) & Exclusivity Dynamics

Simultaneous charging and discharging in the same interval is flagged as a violation, retaining only the dominant command. Realized charge/discharge power is further bounded by available energy headroom and round-trip efficiencies:

\[
P_{\text{chg,max}}(t) = \min\!\left(P_{\text{chg,limit}},\; \frac{E_{\text{batt,max}} - E_{\text{batt}}(t)}{\eta_{\text{chg}} \cdot \Delta t}\right)
\]

\[
P_{\text{dis,max}}(t) = \min\!\left(P_{\text{dis,limit}},\; \frac{\left(E_{\text{batt}}(t) - E_{\text{batt,min}}\right) \cdot \eta_{\text{dis}}}{\Delta t}\right)
\]

The battery energy state transitions to interval \(t + 1\) according to:

\[
E_{\text{batt}}(t + 1) = \text{clip}\!\left(E_{\text{batt}}(t) + \left(P_{\text{chg}}(t)\,\eta_{\text{chg}} - \frac{P_{\text{dis}}(t)}{\eta_{\text{dis}}}\right)\Delta t,\; E_{\text{batt,min}},\; E_{\text{batt,max}}\right)
\]

### 1.4 Priority-Based Energy Balance Allocation

Realized electrical energy sources are allocated to sinks in strict physical merit order:

1. **Solar PV (`pv_available_kwh`)**: Supplies EV charging demand first; any surplus charges the battery up to `battery_charge_kwh`, and remaining excess is recorded as `pv_curtailed_kwh`.
2. **Battery Discharge (`battery_discharge_kwh`)**: Supplies remaining EV demand after PV allocation.
3. **Diesel Generator (`generator_energy_kwh`)**: Supplies remaining EV demand first, then remaining battery charging demand; any excess is logged as `unused_non_pv_supply_kwh`.
4. **Utility Grid Import (`grid_import_kwh`)**: Covers residual EV demand and residual battery charging demand, with any over-import logged as `unused_non_pv_supply_kwh`.

Any EV demand remaining unallocated after all four sources is recorded as `unserved_ev_kwh`, and any requested battery charge energy not met by PV, generator, or grid is logged as `unmet_battery_charge_kwh` (incrementing `constraint_violations`).

**Design justification:** Separating PV curtailment from `unused_non_pv_supply_kwh` (excess diesel or grid import) allows the optimizer to curtail free solar generation without penalty during high-irradiance periods while heavily penalizing wasteful fuel burn or excess utility imports.

## 2. Economic Cost & Fuel Models

**Functions:** `get_grid_tariff()`, `calculate_generator_fuel_liters()`, `calculate_simulation_metrics()`

### 2.1 Time-of-Use (ToU) Grid Tariff Lookup

`get_grid_tariff(tariff_period)` maps normalized period labels to unit electricity rates (`LKR/kWh`) from `config/system_config.py`:

| Tariff Period | Configuration Constant |
|---|---|
| `"peak"` | `cfg.GRID_TARIFF_PEAK_LKR_PER_KWH` |
| `"day"` | `cfg.GRID_TARIFF_DAY_LKR_PER_KWH` |
| `"off_peak"` | `cfg.GRID_TARIFF_OFF_PEAK_LKR_PER_KWH` |

### 2.2 Piecewise-Linear Diesel Fuel Consumption

`calculate_generator_fuel_liters(generator_output_kw, duration_hours)` interpolates hourly fuel burn (`L/h`) across four load points (`25%`, `50%`, `75%`, and `100%` of `GENERATOR_PRIME_POWER_KW`) using `np.interp()` against `cfg.GENERATOR_FUEL_L_PER_H_25` through `cfg.GENERATOR_FUEL_L_PER_H_100`. When `generator_output_kw <= 0`, fuel consumption is strictly `0.0 L`.

### 2.3 Total Operating Cost Formulation

`calculate_simulation_metrics()` aggregates interval cash flows across the horizon:

\[
C_{\text{total}} = C_{\text{grid}} + C_{\text{fuel}} + C_{\text{batt}} + C_{\text{unserved}}
\]

Where:

- \(C_{\text{grid}} = \sum_t E_{\text{grid,import}}(t) \cdot \pi_{\text{grid}}(t)\) (`total_grid_cost_lkr`)
- \(C_{\text{fuel}} = \sum_t V_{\text{fuel}}(t) \cdot \pi_{\text{diesel}}\) (`total_fuel_cost_lkr`, using `cfg.DIESEL_FUEL_PRICE_LKR_PER_LITER`)
- \(C_{\text{batt}} = \sum_t \left(E_{\text{batt,chg}}(t) + E_{\text{batt,dis}}(t)\right) \cdot c_{\text{deg}}\) (`total_battery_degradation_cost_lkr`, using `cfg.BATTERY_DEGRADATION_COST_LKR_PER_KWH`)
- \(C_{\text{unserved}} = \sum_t E_{\text{EV,unserved}}(t) \cdot c_{\text{penalty}}\) (`unserved_ev_penalty_lkr`, using `cfg.UNSERVED_EV_PENALTY_LKR_PER_KWH`)

## 3. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `get_grid_tariff(tariff_period)` | Returns the ToU electricity import rate (`LKR/kWh`) for a tariff period label. | `tariff_period` (`str`) | Tariff rate (`float`, `LKR/kWh`). |
| `calculate_generator_fuel_liters(...)` | Computes diesel fuel consumption (`L`) via piecewise-linear load-curve interpolation. | `generator_output_kw`, `duration_hours` | Fuel consumed (`float`, liters). |
| `_calculate_available_ev_capacity(row)` | Sums rated kW capacities across all online DC and AC chargers in a time step. | `row` (`pd.Series`) | Maximum available EV charging power (`float`, kW). |
| `simulate_schedule(...)` | Simulates hourly microgrid operation, enforces hardware/SoC limits, and logs violations. | `forecast`, `dispatch_schedule`, `initial_battery_energy_kwh` | `pd.DataFrame` of realized energy flows, SoC trajectory, costs, and violation flags. |
| `calculate_simulation_metrics(sim_df)` | Aggregates energy totals, renewable share, EV service reliability, fuel burn, and operating costs. | `simulation_results` (`pd.DataFrame`) | `dict` of summary energy, reliability, and economic KPIs. |

## 4. Key Simulation Output KPIs

`calculate_simulation_metrics()` produces a standardized metrics dictionary consumed by both the GA fitness evaluator and post-run reporting scripts:

- **Energy Balances:** `total_ev_demand_kwh`, `total_ev_served_kwh`, `total_unserved_ev_kwh`, `total_solar_available_kwh`, `total_solar_used_kwh`, `total_pv_curtailed_kwh`, `total_grid_import_kwh`, `total_battery_charge_kwh`, `total_battery_discharge_kwh`, `total_generator_energy_kwh`, `total_unused_non_pv_supply_kwh`.
- **Reliability & Efficiency:** `ev_service_ratio` (fraction of EV demand met), `renewable_share_of_ev_supply`, `generator_operating_hours`, `total_fuel_liters`, `constraint_violations`, `final_battery_energy_kwh`, `final_battery_soc`.
- **Economic Breakdown:** `total_grid_cost_lkr`, `total_fuel_cost_lkr`, `total_battery_degradation_cost_lkr`, `unserved_ev_penalty_lkr`, `total_operating_cost_lkr`.

## 5. Pipeline Integration & Overall Role

`simulation/energy_simulator.py` serves as the physical ground-truth digital twin of the microgrid across the entire project:

| Module | Integration |
|---|---|
| `config/system_config.py` | Supplies equipment ratings, battery capacity/SoC bounds/efficiencies, generator minimum/prime limits, fuel curve points, ToU tariffs, and penalty rates. |
| `ga/fitness.py` | Calls `simulate_schedule()` and `calculate_simulation_metrics()` inside `evaluate_scenario()` to score candidate chromosomes across all five stochastic scenarios. |
| `ga/optimizer.py` | Uses `simulate_schedule()` in `run_rolling_horizon_optimization()` to propagate realized battery energy between rolling windows and evaluate full multi-day schedules. |

By decoupling physical simulation from evolutionary search, `simulation/energy_simulator.py` guarantees that every candidate schedule is judged by identical energy-balance physics, equipment constraints, and economic cost equations.
