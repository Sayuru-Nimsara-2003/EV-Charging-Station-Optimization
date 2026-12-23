# Stage 5.3 – Physical Energy Simulation Engine

## 1. Objective

The purpose of this stage was to implement the physical energy simulation engine for the proposed Hybrid ML-GA Energy Management System.

The simulation engine represents the operational behaviour of the grid-connected EV charging station and evaluates whether a particular energy dispatch schedule can satisfy EV charging demand while respecting the physical operating limits of the station.

It models the interaction between:

- Solar photovoltaic generation.
- Grid electricity supply.
- Battery energy storage.
- Standby diesel generator.
- EV charging demand.
- Energy conversion losses.
- Operating costs and constraint violations.

The engine operates using hourly time intervals and is designed to evaluate the seven-day simulation dataset containing 168 observations.

It will later serve as the common evaluation environment for the Genetic Algorithm and the rule-based baseline controller.

## 2. Implementation Structure

The simulation engine was implemented in:

```text
simulation/
└── energy_simulator.py
```

The implementation contains the following main functions:

| Function | Responsibility |
|---|---|
| `simulate_hour()` | Simulates one hourly operating interval. |
| `simulate_schedule()` | Executes a complete dispatch schedule over the simulation period. |
| `calculate_simulation_metrics()` | Calculates aggregate performance indicators. |
| `create_demo_dispatch()` | Creates a temporary demonstration dispatch schedule. |
| `main()` | Loads the simulation data, executes the simulation and saves results. |

The implementation imports the central system configuration from `config/system_config.py` to maintain consistency with the equipment specifications and operating parameters defined during Stage 5.1.

## 3. Energy System Modelling

### 3.1 Solar PV generation

The solar PV system provides energy according to the hourly generation values supplied by the simulation dataset.

The configured system has:

- Installed PV capacity: 60.5 kWp.
- Inverter capacity: 60 kW.
- Assumed system efficiency: 95%.

The simulation treats the generated hourly PV energy as the available renewable energy supply.

Any available PV energy that cannot be consumed or stored is recorded as curtailed energy.

The following variables are tracked:

- Available PV energy.
- Utilised PV energy.
- Curtailed PV energy.

### 3.2 Grid electricity

The grid connection is modelled with a maximum active power import limit of 85 kW.

For each hourly interval:

\[
0 \leq P_{\text{grid}} \leq 85\text{ kW}
\]

When the grid is unavailable due to a simulated outage:

\[
P_{\text{grid}}=0
\]

The simulator also records an operating constraint violation if a dispatch schedule requests grid import during an outage or requests import above the configured limit.

Grid electricity cost is calculated using the tariff period associated with each observation:

\[
C_{\text{grid}}=E_{\text{grid}}\times T_{\text{period}}
\]

Where \(T_{\text{period}}\) is the applicable configured tariff rate.

The tariff rates are currently placeholders and must be replaced before meaningful electricity cost comparisons are performed.

### 3.3 Battery energy storage

The battery is modelled using its stored energy in kWh rather than relying only on an instantaneous power value.

The configured parameters are:

| Parameter | Value |
|---|---:|
| Nominal capacity | 200 kWh |
| Minimum stored energy | 40 kWh |
| Maximum stored energy | 200 kWh |
| Initial stored energy | 120 kWh |
| Maximum charging power | 100 kW |
| Maximum discharging power | 100 kW |
| Charging efficiency | 95% |
| Discharging efficiency | 95% |

The battery state is updated after every simulation interval.

The battery energy transition is represented by:

\[
E_{t+1}=E_t+
\eta_c E_{\text{charge,input}}
-\frac{E_{\text{discharge,output}}}{\eta_d}
\]

Where:

- \(E_t\) is the battery energy at the beginning of the interval.
- \(\eta_c\) is the charging efficiency.
- \(\eta_d\) is the discharging efficiency.
- \(E_{\text{charge,input}}\) is the energy supplied to the battery.
- \(E_{\text{discharge,output}}\) is the energy delivered by the battery.

The battery is restricted to its configured minimum and maximum energy limits.

The simulator also prevents simultaneous charging and discharging. If both operations are requested in the same interval, both are disabled and a constraint violation is recorded.

The state of charge percentage is calculated as:

\[
SoC_t=\frac{E_t}{E_{\text{capacity}}}\times100
\]

Battery degradation cost is estimated using the total charging and discharging energy throughput multiplied by the configured degradation cost per kWh.

This is a simplified throughput-based degradation model rather than a detailed electrochemical battery ageing model.

### 3.4 Diesel generator

The standby diesel generator is represented using an on/off operating status and an output power decision.

The configured parameters are:

| Parameter | Value |
|---|---:|
| Standby rating | 150 kVA |
| Assumed power factor | 0.80 |
| Provisional prime output | 120 kW |
| Minimum output assumption | 24 kW |

The generator is only permitted to supply power when its operating status is enabled.

Its output is constrained by the configured minimum and maximum operating values.

Fuel consumption is estimated using:

\[
F_{\text{diesel}}=
E_{\text{generator}}\times f
\]

Where:

- \(F_{\text{diesel}}\) is fuel consumption in litres.
- \(E_{\text{generator}}\) is generated electrical energy in kWh.
- \(f\) is the assumed fuel consumption in litres per kWh.

Generator fuel cost is calculated as:

\[
C_{\text{diesel}}=
F_{\text{diesel}}\times P_{\text{fuel}}
\]

The generator's prime output, minimum stable output and fuel consumption rate are provisional modelling assumptions. They require appropriate manufacturer or technical references before being treated as verified equipment characteristics.

The current implementation does not yet model generator start-up delays, minimum run times or fuel tank capacity.

## 4. EV Charging Demand Modelling

The EV charging station has an aggregate EV-side charging output capacity of:

\[
P_{\text{EV,max}}=120+(4\times11)
\]

\[
P_{\text{EV,max}}=164\text{ kW}
\]

The simulation uses a capacity-weighted average charging efficiency:

\[
\eta_{\text{EV}}=
\frac{
(120\times0.94)+(44\times0.92)
}{164}
\]

This gives an approximate aggregate charging efficiency of 93.46%.

The AC-side energy required to deliver a particular quantity of energy to EVs is calculated as:

\[
E_{\text{AC demand}}=
\frac{E_{\text{EV delivered}}}{\eta_{\text{EV}}}
\]

This accounts for charging conversion losses when calculating the station's electricity demand.

The simulator limits EV charging according to:

- Requested EV charging demand.
- Maximum aggregate charger output.
- Available electrical energy.

Unserved EV energy is calculated as:

\[
E_{\text{unserved}}=
E_{\text{EV demand}}-E_{\text{EV delivered}}
\]

A high penalty is assigned to unserved EV energy so that the later optimisation process prioritises satisfying charging requirements.

The current simulator uses aggregate hourly EV demand. Individual session allocation and explicit vehicle departure-deadline enforcement remain to be integrated into the later implementation.

## 5. Energy Balance

The simulation engine evaluates the energy supplied and consumed during every hourly interval.

The available energy consists of:

\[
E_{\text{supply}}=
E_{\text{PV}}+
E_{\text{grid}}+
E_{\text{battery discharge}}+
E_{\text{generator}}
\]

The principal energy consumption consists of:

\[
E_{\text{consumption}}=
E_{\text{EV AC demand}}+
E_{\text{battery charge}}
\]

Any excess energy that cannot be consumed or stored is accounted for as curtailed PV energy or surplus energy.

The balance check is:

\[
E_{\text{balance error}}=
E_{\text{supply}}-
E_{\text{consumption}}-
E_{\text{PV curtailed}}-
E_{\text{surplus}}
\]

The simulator records the energy balance error for each interval.

This provides a way to identify inconsistencies in the energy accounting and verify that the simulated energy flows are internally consistent.

## 6. Operating Cost Calculation

The simulator calculates the following operating cost components:

### 6.1 Grid electricity cost

\[
C_{\text{grid}}=
E_{\text{grid}}\times T_{\text{period}}
\]

### 6.2 Diesel generator fuel cost

\[
C_{\text{diesel}}=
E_{\text{generator}}\times
f_{\text{fuel}}\times P_{\text{fuel}}
\]

### 6.3 Battery degradation cost

\[
C_{\text{battery}}=
(E_{\text{charge}}+E_{\text{discharge}})
\times C_{\text{degradation}}
\]

### 6.4 Unserved EV energy penalty

\[
C_{\text{unserved}}=
E_{\text{unserved}}\times
P_{\text{unserved}}
\]

### 6.5 Total operating cost

The total cost is calculated as:

\[
J=
C_{\text{grid}}+
C_{\text{diesel}}+
C_{\text{battery}}+
C_{\text{unserved}}
\]

This cost structure will later provide the principal objective for evaluating the GA-generated energy schedules.

A separate constraint violation penalty is intended for use in the optimisation fitness function. The physical simulator currently records violations rather than adding the configured constraint penalty directly to its operating cost.

## 7. Simulation Execution

The complete simulation is executed through the `simulate_schedule()` function.

The function receives:

1. The actual hourly operating conditions.
2. A dispatch schedule containing the energy management decisions.
3. The initial battery energy.

For each hourly interval, it calls `simulate_hour()` and updates the battery state before proceeding to the next interval.

The resulting output contains detailed operational information for every simulation interval.

The current implementation uses a temporary demonstration dispatch generated by `create_demo_dispatch()`.

This temporary schedule:

- Uses PV generation where available.
- Imports grid electricity when required and available.
- Requests EV charging up to the aggregate demand and charger capacity.
- Keeps battery charging disabled.
- Keeps battery discharging disabled.
- Keeps the diesel generator disabled.

This schedule is intended to verify the basic simulation and energy accounting functionality. It is not the final rule-based EMS controller or the GA optimiser.

## 8. Performance Evaluation Metrics

The `calculate_simulation_metrics()` function aggregates the hourly results into seven-day performance indicators.

The calculated metrics include:

| Metric | Description |
|---|---|
| Total EV demand | Total requested EV charging energy |
| Total EV delivered | Total energy delivered to EVs |
| Total EV unserved | EV charging energy that could not be supplied |
| EV fulfilment | Percentage of requested EV energy delivered |
| Total PV generation | Total available solar energy |
| PV utilised | Solar energy consumed or stored |
| PV curtailed | Solar energy not utilised |
| Solar utilisation | Percentage of available PV energy utilised |
| Grid import | Total grid electricity imported |
| Generator energy | Total electrical energy produced by the generator |
| Generator fuel | Estimated diesel consumption |
| Battery throughput | Total charging and discharging energy |
| Final battery energy | Stored energy at the end of the simulation |
| Operating cost | Sum of the calculated operating cost components |
| Constraint violations | Total recorded constraint violations |
| Energy balance error | Maximum absolute hourly balance error |

EV fulfilment is calculated as:

\[
\text{EV Fulfilment}=
\frac{E_{\text{EV delivered}}}
{E_{\text{EV demand}}}\times100
\]

Solar utilisation is calculated as:

\[
\text{Solar Utilisation}=
\frac{E_{\text{PV utilised}}}
{E_{\text{PV generated}}}\times100
\]

These indicators will later be used to compare the GA-based EMS against the rule-based baseline.

## 9. Execution and Verification

The simulation engine was executed from the project root using:

```powershell
python -m simulation.energy_simulator
```

The simulation successfully processed all 168 hourly observations.

### 9.1 Obtained results

| Metric | Result |
|---|---:|
| Simulation intervals | 168 |
| Total EV demand | 3,990.06 kWh |
| EV energy delivered | 3,920.40 kWh |
| EV energy unserved | 69.66 kWh |
| EV fulfilment | 98.25% |
| Total PV generation | 1,937.63 kWh |
| PV utilised | 1,590.58 kWh |
| Grid electricity imported | 2,604.01 kWh |
| Generator energy | 0.00 kWh |
| Final battery energy | 120.00 kWh |
| Total operating cost | 69,662.53 |
| Constraint violations | 0 |
| Maximum energy balance error | 0.0000000000 kWh |

### 9.2 Interpretation

The initial simulation achieved 98.25% EV energy fulfilment using the available PV generation and grid electricity.

A total of 69.66 kWh of EV demand remained unserved because the available energy and grid import capacity were insufficient to satisfy all requested charging demand during the relevant intervals.

The simulation utilised 1,590.58 kWh of the 1,937.63 kWh of available solar generation. The remaining energy was curtailed or recorded as surplus according to the simulated energy balance.

The battery's final stored energy remained at 120 kWh because battery charging and discharging were disabled in the temporary demonstration dispatch.

Similarly, the diesel generator produced no energy because generator operation was disabled.

The simulation reported zero constraint violations and a maximum energy balance error of zero at the displayed precision. This confirms that the tested demonstration schedule completed without triggering the implemented constraint checks and that its energy accounting was internally balanced.

### 9.3 Interpretation of operating cost

The reported operating cost of 69,662.53 should not yet be treated as a realistic estimate of the station's actual seven-day operating expenditure.

The grid tariff rates are currently zero-valued placeholders, and the demonstration schedule does not use the battery or diesel generator.

Consequently, the reported cost is dominated by the penalty associated with unserved EV energy.

Meaningful economic comparisons will require validated tariff values and the subsequent integration of battery and generator operation.

## 10. Generated Output Files

The simulation generated two output files:

```text
results/
├── physical_simulation_results.csv
└── physical_simulation_metrics.csv
```

### `physical_simulation_results.csv`

Contains the detailed results for all 168 hourly intervals, including:

- PV generation and utilisation.
- Grid availability and import.
- Battery charging, discharging and stored energy.
- Generator status, output and fuel consumption.
- EV demand, delivered energy and unserved energy.
- Energy balance information.
- Individual operating cost components.
- Constraint violation records.

### `physical_simulation_metrics.csv`

Contains the aggregated seven-day performance metrics calculated from the hourly results.

These files will be reused during the evaluation and comparison stages.

## 11. Current Limitations and Further Refinements

The initial simulation engine successfully executes the demonstration schedule, but several aspects require further development before final optimisation experiments.

1. **Battery operation testing:** Dedicated dispatch schedules must verify battery charging, discharging, efficiency losses and minimum/maximum energy limits.

2. **Generator operation testing:** Generator start-up, minimum output, maximum output, fuel consumption and outage operation must be tested.

3. **EV session allocation:** The current model uses aggregate hourly EV demand. Individual charging session requirements and departure deadlines must be incorporated into the final EMS evaluation.

4. **Outage response:** Unexpected outages must trigger a new feasible dispatch schedule. Emergency protection and supply isolation must operate independently of GA execution.

5. **Tariff configuration:** Actual or defensible electricity tariff assumptions must replace the current zero-valued placeholders.

6. **Generator parameters:** Manufacturer-supported or otherwise defensible generator output and fuel consumption parameters should replace provisional assumptions where possible.

7. **Battery degradation:** The current throughput-based degradation model is a simplified economic approximation.

8. **Physical feasibility:** The current engine records several requested dispatch violations and applies some operational limits. The final GA must generate feasible schedules, and additional validation tests must ensure that all equipment constraints are handled consistently.

9. **Scenario evaluation:** The engine will eventually be used to evaluate dispatch decisions against multiple plausible operating scenarios as part of the scenario-based optimisation methodology.

## 12. Stage Completion

**Status: Initial implementation executed successfully; further component testing and refinement required.**

The physical energy simulation engine has been implemented and executed successfully over the complete seven-day simulation dataset.

The initial test verified:

- Successful processing of 168 hourly intervals.
- Grid availability and import limit handling.
- Aggregate EV charging and energy conversion losses.
- PV energy accounting.
- Operating cost calculation.
- Energy balance consistency.
- Generation of detailed and aggregated result files.

The next development work will focus on dedicated battery and generator tests, followed by refinement of the simulation engine for integration with the ML forecasting and GA optimisation components.