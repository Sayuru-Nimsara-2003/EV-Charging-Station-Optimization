# Chromosome Representation, Constraint Repair & Population Initialization (`ga/chromosome.py`)

## Overview

The `ga/chromosome.py` module defines the real-valued chromosome encoding, physical constraint repair pipeline, domain-informed heuristic initialization, and bidirectional schedule conversion for the Genetic Algorithm (GA) microgrid and EV-charging dispatch optimizer.

Each candidate dispatch schedule is represented as a one-dimensional floating-point vector containing hourly control decisions across the optimization horizon. Before any candidate is evaluated or converted into a dispatch schedule, it passes through a deterministic repair layer that enforces box bounds, component outage rules, diesel generator commitment thresholds, and battery charge/discharge exclusivity.

## 1. Chromosome Encoding Structure

### 1.1 Vector Dimensions

A chromosome \(\mathbf{x}\) covering an optimization horizon of \(H\) time intervals (`cfg.GA_CHROMOSOME_HOURS`, default `24`) with \(G = 6\) decision variables per interval (`cfg.GA_GENES_PER_HOUR`) has total length:

\[
L = H \times G
\]

The flat array is reshaped into an \(H \times 6\) matrix during repair and decoding, where row \(t \in \{0, \dots, H - 1\}\) corresponds to a single time interval of duration \(\Delta t\) (`cfg.TIME_STEP_HOURS`).

### 1.2 Per-Interval Gene Definitions

| Gene Index | Gene Name | Units | Lower Bound | Upper Bound | Operational Role |
|:---:|---|---|:---:|:---:|---|
| **0** | `grid_import_kw` | kW | `0.0` | `cfg.GRID_MAX_IMPORT_POWER_KW` | Active power imported from the utility grid. |
| **1** | `battery_charge_kw` | kW | `0.0` | `cfg.BATTERY_MAX_CHARGE_POWER_KW` | Charging power delivered into the stationary battery. |
| **2** | `battery_discharge_kw` | kW | `0.0` | `cfg.BATTERY_MAX_DISCHARGE_POWER_KW` | Discharging power drawn from the stationary battery. |
| **3** | `generator_output_kw` | kW | `0.0` | `cfg.GENERATOR_PRIME_POWER_KW` | Active power output of the backup diesel generator. |
| **4** | `generator_on` | Binary | `0.0` | `1.0` | Generator commitment state (`1` = online, `0` = offline). |
| **5** | `ev_charging_power_kw` | kW | `0.0` | `cfg.TOTAL_EV_CHARGING_OUTPUT_KW` | Aggregate EV charging power delivered across active chargers. |

**Design justification:** Encoding both continuous generator output (`generator_output_kw`) and binary commitment (`generator_on`) allows crossover and mutation operators to toggle unit commitment independently from dispatch power levels, while the repair layer resolves any mismatch between the two genes.

## 2. Configuration & Input Validation

### 2.1 Module-Level Configuration Validation

**Function:** `validate_configuration()`

Executed automatically upon module import, `validate_configuration()` verifies that system parameters loaded from `config/system_config.py` are physically consistent:

- `GENES_PER_HOUR` matches the length of `GENE_NAMES` (`6`).
- All upper bounds are finite and strictly greater than lower bounds (`UPPER_BOUNDS > LOWER_BOUNDS`).
- Generator limits satisfy \(0 < P_{\text{gen,min}} \leq P_{\text{gen,prime}}\).
- Battery charge and discharge efficiencies lie within \((0, 1]\).
- Time step duration satisfies \(\Delta t > 0\) and is finite.

### 2.2 Chromosome & Availability Validation

- **`validate_chromosome(chromosome, expected_horizon=None)`**: Confirms that the input is a 1D, finite numeric array whose length is a positive multiple of `GENES_PER_HOUR` and matches `expected_horizon` when specified.
- **`prepare_availability(availability, horizon_hours)`**: Normalizes asset and charger availability schedules into an \(H\)-row DataFrame with strictly binary (`0` or `1`) values. Omitted columns default to `1.0` (fully available).

Validated availability columns span two categories:

- **Microgrid Assets (`AVAILABILITY_COLUMNS`):** `grid_available`, `pv_system_available`, `battery_available`, `generator_available`.
- **EV Chargers (`CHARGER_AVAILABILITY_COLUMNS`):** `dc_charger_1_available`, `ac_charger_1_available`, `ac_charger_2_available`, `ac_charger_3_available`, `ac_charger_4_available`.

## 3. Deterministic Constraint Repair Pipeline

**Function:** `repair_chromosome(chromosome, availability=None, forecast=None)`

Evolutionary operators (crossover and mutation) frequently produce infeasible gene combinations. `repair_chromosome()` projects every candidate onto the feasible operating space across five sequential stages for each time interval \(t\):

### 3.1 Box-Bound Clipping

All genes are clipped to their hardware limits:

\[
\mathbf{x}_t \leftarrow \text{clip}(\mathbf{x}_t, \mathbf{l}, \mathbf{u})
\]

### 3.2 Component & Charger Outage Enforcement

When an asset's binary availability flag equals `0`, its associated dispatch genes are forced to zero:

- `grid_available == 0` \(\implies P_{\text{grid}}(t) = 0\)
- `battery_available == 0` \(\implies P_{\text{chg}}(t) = 0,\; P_{\text{dis}}(t) = 0\)
- `generator_available == 0` \(\implies P_{\text{gen}}(t) = 0,\; u_{\text{gen}}(t) = 0\)
- All charger flags `== 0` \(\implies P_{\text{EV}}(t) = 0\)

### 3.3 Diesel Generator Minimum Loading Consistency

Diesel generators cannot operate below their minimum stable loading threshold (`cfg.GENERATOR_MINIMUM_OUTPUT_KW`). Commitment and output are reconciled as follows:

\[
\begin{cases}
P_{\text{gen}}(t) = 0,\; u_{\text{gen}}(t) = 0 & \text{if } u_{\text{gen}}(t) < 0.5 \text{ or } P_{\text{gen}}(t) \leq 0 \\
P_{\text{gen}}(t) = \text{clip}\!\left(P_{\text{gen}}(t), P_{\text{gen,min}}, P_{\text{gen,prime}}\right),\; u_{\text{gen}}(t) = 1 & \text{otherwise}
\end{cases}
\]

### 3.4 Battery Mutual Exclusivity

Simultaneous charging and discharging in the same time step is physically invalid. When both \(P_{\text{chg}}(t) > 0\) and \(P_{\text{dis}}(t) > 0\), the dominant action is retained and the smaller value is zeroed:

\[
\begin{cases}
P_{\text{dis}}(t) = 0 & \text{if } P_{\text{chg}}(t) \geq P_{\text{dis}}(t) \\
P_{\text{chg}}(t) = 0 & \text{if } P_{\text{chg}}(t) < P_{\text{dis}}(t)
\end{cases}
\]

### 3.5 Forecast-Aware Power Balance Clipping (Optional)

When a `forecast` DataFrame is supplied to `repair_chromosome()`, two additional supply-demand bounds are enforced:

1. **EV Charging Cap:** Caps `ev_charging_power_kw` at \(\min(P_{\text{EV,forecast}}(t), P_{\text{chargers,avail}}(t))\) based on active charger capacities.
2. **Non-PV Oversupply Prevention:** Limits generator output and grid import so total non-PV generation does not exceed total demand (\(P_{\text{EV}}(t) + P_{\text{chg}}(t)\)), shutting down the generator if the remaining required output falls below \(P_{\text{gen,min}}\).

**Design justification:** Repairing chromosomes deterministically prevents the GA from wasting generations exploring physically impossible states (such as simultaneous battery charge/discharge or sub-minimum generator operation), accelerating convergence toward economically optimal schedules.

## 4. Hybrid Population Initialization

**Functions:** `create_initial_population()`, `create_random_chromosome()`, `create_heuristic_chromosome()`

### 4.1 Population Composition

When `forecast` is omitted, `create_initial_population()` generates a 100% randomized population via `create_random_chromosome()`. When `forecast` is provided, it constructs a **hybrid seeded population** combining exploration diversity with domain-specific dispatch heuristics:

| Initialization Share | Strategy | Dispatch Behavior |
|:---:|---|---|
| **40%** | `random` | Uniformly sampled continuous genes (50% charge vs. discharge probability, 25% generator commitment probability) passed through `repair_chromosome()`. |
| **15%** | `grid` | Covers net EV demand \(\max(0, P_{\text{EV}} - P_{\text{PV}})\) solely through utility grid import; battery and generator remain idle. |
| **15%** | `pv_battery` | Charges the battery from surplus PV (`pv_power > ev_power`), discharges during PV deficits within State-of-Charge (SoC) and efficiency limits, and uses grid import for remaining load. |
| **15%** | `generator` | Prioritizes PV and grid import first, dispatching the diesel generator only when residual demand meets or exceeds \(P_{\text{gen,min}}\). |
| **15%** | `outage_prep` | Scans ahead for future `grid_available == 0` intervals, pre-charging the battery from both surplus PV and spare grid capacity before outages, then discharging the battery followed by the generator during outages. |

### 4.2 Heuristic Perturbation

To prevent identical heuristic clones from dominating early selection, continuous genes (`grid_import_kw`, `battery_charge_kw`, `battery_discharge_kw`, `generator_output_kw`, `ev_charging_power_kw`) in each heuristic candidate receive independent Gaussian noise \(\mathcal{N}(0, 0.06)\) before final repair:

\[
x_{t,g} \leftarrow x_{t,g} \cdot \left(1 + \epsilon_{t,g}\right), \quad \epsilon_{t,g} \sim \mathcal{N}(0, 0.06^2)
\]

**Design justification:** Purely random initialization rarely discovers multi-hour pre-charging patterns ahead of grid outages. Seeding 60% of the initial population with perturbed operational heuristics provides immediate feasible baselines while retaining 40% random individuals for global search diversity.

## 5. Core Functions Reference

The following table summarizes the principal functions implemented in `ga/chromosome.py`, their responsibilities, required inputs, and return values.

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `validate_configuration()` | Verifies system bounds, efficiencies, and time-step parameters on import. | None (reads `cfg`) | `None`; raises `ValueError` on invalid config. |
| `validate_chromosome(...)` | Validates shape, finiteness, and horizon alignment of a chromosome vector. | `chromosome`, `expected_horizon` | Validated 1D `np.ndarray` (`float`). |
| `prepare_availability(...)` | Normalizes and validates binary equipment and charger availability flags. | `availability`, `horizon_hours` | Normalized `pd.DataFrame` of binary flags. |
| `repair_chromosome(...)` | Enforces box bounds, outages, generator limits, battery exclusivity, and optional power balance. | `chromosome`, `availability`, `forecast` | Repaired 1D `np.ndarray` (`float`). |
| `create_random_chromosome(...)` | Samples a single randomized chromosome and repairs it. | `rng`, `horizon_hours`, `availability`, `forecast` | Repaired 1D `np.ndarray` (`float`). |
| `create_heuristic_chromosome(...)` | Builds a perturbed heuristic schedule (`grid`, `pv_battery`, `generator`, or `outage_prep`). | `strategy`, `solar`, `demand`, `availability`, `initial_battery_energy_kwh`, `rng` | Repaired 1D `np.ndarray` (`float`). |
| `create_initial_population(...)` | Generates either a random or 40/60 hybrid random-heuristic initial population. | `population_size`, `forecast`, `initial_battery_energy_kwh`, `availability`, `rng`, `horizon_hours` | 2D `np.ndarray` of shape `(population_size, L)`. |
| `decode_chromosome(...)` | Repairs a chromosome and converts it into an hourly dispatch schedule DataFrame. | `chromosome`, `availability` | `pd.DataFrame` with `GENE_NAMES` columns. |
| `encode_dispatch(...)` | Flattens a dispatch schedule DataFrame into a repaired chromosome vector. | `dispatch_schedule`, `availability` | Repaired 1D `np.ndarray` (`float`). |
| `get_chromosome_summary(...)` | Computes horizon-wide kWh totals and generator operating hours for a candidate. | `chromosome`, `availability` | `dict` of aggregate energy and runtime metrics. |

## 6. Pipeline Integration

`ga/chromosome.py` serves as the structural foundation shared across the Genetic Algorithm and simulation layers.

| Module | Integration |
|---|---|
| `config/system_config.py` | Supplies gene bounds, time-step duration, battery capacities/efficiencies, generator limits, and charger ratings. |
| `ga/optimizer.py` | Calls `create_initial_population()` to seed generation `0` and applies `repair_chromosome()` to offspring after crossover and mutation. |
| `ga/fitness.py` | Uses `decode_chromosome()` to translate candidate vectors into hourly schedules prior to multi-scenario simulation. |
| `simulation/energy_simulator.py` | Consumes the decoded `pd.DataFrame` produced by `decode_chromosome()` to simulate physical power flows and SoC trajectories. |

## 7. Overall Role in the Optimization System

The chromosome module defines the search space of the entire energy management optimizer. By combining a compact 6-gene hourly encoding, deterministic constraint repair, and outage-aware heuristic seeding, `ga/chromosome.py` ensures that every candidate evaluated by `ga/fitness.py` and evolved by `ga/optimizer.py` respects hardware limits and component availability schedules.