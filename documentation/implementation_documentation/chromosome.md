# GA Chromosome Encoding, Repair & Initialization (`ga/chromosome.py`)

## Purpose

`ga/chromosome.py` defines how a 24-hour microgrid dispatch schedule is represented as a numerical chromosome vector for the Genetic Algorithm (GA).

It handles:

- Chromosome structure and gene bounds.
- Configuration and chromosome validation.
- Hardware availability preparation.
- Hard-constraint feasibility repair.
- Hybrid population initialization.
- Encoding and decoding between 1D NumPy arrays and hourly dispatch DataFrames.
- Dispatch energy summaries.

## 1. Chromosome Structure

Each candidate schedule is flattened into a one-dimensional array containing **144 genes**:

\[
24\text{ hours}\times 6\text{ decision variables}=144\text{ genes}
\]

Each consecutive group of six genes represents the dispatch decisions for one hour.

| Gene Index | Variable Name | Lower Bound | Upper Bound | Type |
|:---:|---|---:|---:|---|
| `0` | `grid_import_kw` | `0.0` | `85.0 kW` (`GRID_MAX_IMPORT_POWER_KW`) | Continuous |
| `1` | `battery_charge_kw` | `0.0` | `100.0 kW` (`BATTERY_MAX_CHARGE_POWER_KW`) | Continuous |
| `2` | `battery_discharge_kw` | `0.0` | `100.0 kW` (`BATTERY_MAX_DISCHARGE_POWER_KW`) | Continuous |
| `3` | `generator_output_kw` | `0.0` | `120.0 kW` (`GENERATOR_PRIME_POWER_KW`) | Continuous |
| `4` | `generator_on` | `0.0` | `1.0` | Binary (`0` or `1`) |
| `5` | `ev_charging_power_kw` | `0.0` | `164.0 kW` (`TOTAL_EV_CHARGING_OUTPUT_KW`) | Continuous |

The chromosome therefore represents the complete 24-hour dispatch schedule, with each hourly section containing the grid, battery, generator, and EV charging decisions.

### Configuration Guard (`validate_configuration`)

`validate_configuration()` runs automatically when the module is imported. It checks that:

- Gene bounds are finite.
- Upper bounds are greater than their corresponding lower bounds.
- The generator minimum output of `24 kW` is valid.
- Battery charging and discharging efficiencies are within the interval \((0,1]\).

This provides an early configuration check before chromosome generation or optimization begins.

## 2. Core Functions and Design Justifications

### 2.1 Validation and Hardware Availability

**Functions:** `validate_chromosome()`, `prepare_availability()`

These functions prepare and validate the data required for chromosome processing.

`validate_chromosome()` checks that a chromosome:

- Is a one-dimensional numeric array.
- Contains only finite values.
- Has a length that is a multiple of six.

`prepare_availability()` standardizes binary availability flags for the nine hardware components:

- Grid.
- PV system.
- Battery.
- Generator.
- Five EV chargers.

**Design justification:** These checks prevent malformed chromosome arrays and inconsistent hardware availability information from propagating into downstream optimization and simulation operations.

### 2.2 Feasibility Repair

**Function:** `repair_chromosome()`

Genetic operations such as crossover and mutation can produce schedules that violate operating constraints. `repair_chromosome()` projects these candidate schedules back into the permitted operating region before they are evaluated.

The repair process applies the following rules:

1. **Gene-bound enforcement:** Clips all genes to their corresponding lower and upper bounds.
2. **Hardware availability:** Forces the relevant power decisions to zero when their corresponding hardware is unavailable:
   - Grid import when `grid_available == 0`.
   - Battery charging and discharging when `battery_available == 0`.
   - Generator output when `generator_available == 0`.
   - EV charging when all chargers are offline.
3. **Generator minimum-load constraint:**
   - If `generator_on < 0.5` or generator output is non-positive, both generator variables are set to zero.
   - Otherwise, `generator_on` is set to `1.0`, and generator output is clamped between `24.0 kW` and `120.0 kW`.
4. **Mutually exclusive battery operation:** If battery charging and discharging are both positive during the same hour, the larger value is retained and the smaller value is set to zero.

**Design justification:** Applying repair after chromosome creation, crossover, and mutation prevents the GA from repeatedly evaluating schedules that violate these operating rules. It also ensures that the generator respects its minimum operating output and that the battery does not charge and discharge simultaneously.

### 2.3 Hybrid Population Initialization

**Functions:** `create_random_chromosome()`, `create_heuristic_chromosome()`, `create_initial_population()`

The initial population combines random exploration with domain-informed heuristic schedules when a forecast is supplied.

The population composition is:

| Initialization Strategy | Population Share | Description |
|---|---:|---|
| Random chromosomes | 40% | Provides exploration and diversity. |
| Grid strategy | 15% | Prioritizes PV generation and uses grid imports to cover remaining EV demand. |
| PV-battery strategy | 15% | Charges the battery using surplus PV generation and discharges it during solar deficits before importing from the grid. |
| Generator strategy | 15% | Uses PV and grid power within transformer limits, activating the generator when residual demand exceeds its minimum output of `24 kW`. |
| Outage-preparation strategy | 15% | Identifies upcoming grid outages, pre-charges the battery using available PV and grid power, and uses battery and generator resources during the outage. |

The heuristic candidates are perturbed using **6% Gaussian noise** to introduce variation rather than producing identical schedules.

**Design justification:** Purely random initialization can struggle to discover coordinated, multi-hour operating strategies, particularly when a schedule requires preparation before a known grid outage. Allocating 60% of the initial population to heuristic candidates gives the GA useful starting solutions, while retaining 40% random candidates supports exploration of alternative schedules.

This hybrid approach is particularly relevant when the GA operates with a limited evaluation budget, such as a population of 30 individuals over 20 generations.

### 2.4 Encoding, Decoding, and Dispatch Summary

**Functions:** `decode_chromosome()`, `encode_dispatch()`, `get_chromosome_summary()`

These functions connect the GA's numerical representation with the dispatch format used by the energy simulation.

| Function | Responsibility |
|---|---|
| `decode_chromosome()` | Converts a one-dimensional chromosome into a 24-row hourly dispatch DataFrame. |
| `encode_dispatch()` | Converts an hourly dispatch DataFrame into a one-dimensional chromosome vector. |
| `get_chromosome_summary()` | Calculates aggregate energy quantities represented by a chromosome. |

Both encoding and decoding enforce chromosome repair, helping maintain consistency between the numerical representation and the dispatch schedule.

`get_chromosome_summary()` provides aggregate energy summaries, including:

- Grid energy imported (`kWh`).
- Battery energy charged (`kWh`).
- Battery energy discharged (`kWh`).
- Generator energy produced (`kWh`).
- EV charging demand served (`kWh`).

These summaries provide a convenient way to inspect candidate schedules without examining all 144 genes individually.

## 3. Pipeline Integration

`ga/chromosome.py` provides the chromosome representation and feasibility-handling functionality used throughout the GA pipeline.

| Dependent Module | Integration |
|---|---|
| `ga/operators.py` | Uses `repair_chromosome()` and gene bounds during crossover and mutation operations. |
| `ga/fitness.py` | Uses `decode_chromosome()` to convert candidate chromosomes into dispatch schedules for fitness evaluation. |
| `ga/optimizer.py` | Uses `create_initial_population()` to generate the starting population and `get_chromosome_summary()` to inspect dispatch schedules. |

## 4. Overall Role in the Optimization System

The chromosome module establishes the interface between the GA's evolutionary operations and the physical energy-management simulation.

Its main contribution is ensuring that candidate dispatch schedules have a consistent numerical representation, respect the encoded operating constraints, and begin optimization from a mixture of exploratory and domain-informed solutions.

This reduces unnecessary fitness evaluations on invalid schedules and helps the GA search for coordinated energy-management strategies across the 24-hour planning horizon.