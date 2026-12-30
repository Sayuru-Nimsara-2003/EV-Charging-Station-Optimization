# Evolutionary Genetic Operators (`ga/operators.py`)

## Overview

The `ga/operators.py` module implements the evolutionary search operators used by the Genetic Algorithm (GA) to iteratively improve candidate dispatch schedules. It provides tournament-based parent selection, multi-mode crossover tailored to hourly dispatch blocks, mixed Gaussian/discrete mutation with physical constraint repair, and elitism preservation.

Rather than applying purely generic bit-string operations, the operators account for the structured, time-indexed layout of microgrid dispatch chromosomes—preserving multi-hour battery charging trajectories while allowing fine-grained exploration of continuous power setpoints and binary diesel generator commitment decisions.

## 1. Selection & Elitism Operators

### 1.1 Tournament Selection

**Function:** `tournament_selection()`

Parent individuals are chosen via stochastic \(k\)-way tournament selection without replacement:

1. Validate that `population` is a non-empty 2D array \((N \times L)\), `fitness` is a finite 1D array of length \(N\), and \(1 \leq k \leq N\) (`tournament_size`, default `3`).
2. Sample \(k\) distinct candidate indices uniformly from \(\{0, \dots, N - 1\}\).
3. Select the candidate achieving the minimum fitness value:

\[
i^* = \arg\min_{i \in \mathcal{T}} f_i
\]

Where \(\mathcal{T}\) is the sampled tournament subset and \(f_i\) is the scalar fitness score (lower is better).

**Design justification:** Tournament selection provides tunable selection pressure through `tournament_size` without requiring fitness scaling or positive-only objective values, making it invariant to shifts in cost and penalty magnitudes.

### 1.2 Elitism Preservation

**Function:** `apply_elitism()`

To guarantee monotonic preservation of the best-discovered dispatch schedules across generations, `apply_elitism()` extracts the top \(E\) individuals (`elite_count`, default `2`) sorted in ascending fitness order:

\[
\mathcal{E} = \left\{ \mathbf{x}_{(1)}, \mathbf{x}_{(2)}, \dots, \mathbf{x}_{(E)} \right\}, \quad f_{(1)} \leq f_{(2)} \leq \dots \leq f_{(E)}
\]

When `elite_count == 0`, an empty array of shape `(0, L)` is returned. Returned elites are deep-copied (`copy()`) so downstream mutation or crossover operations cannot corrupt preserved solutions.

## 2. Crossover Operators

**Function:** `crossover()`

Given two parent chromosomes \(\mathbf{p}_1, \mathbf{p}_2 \in \mathbb{R}^L\), `crossover()` produces two offspring \(\mathbf{c}_1, \mathbf{c}_2\) with probability \(p_c\) (`crossover_rate`, default `0.8`). If a uniform random draw exceeds \(p_c\), identical copies of both parents are returned unchanged.

When crossover triggers, the module supports three recombination modes:

| Method | Granularity | Recombination Mechanism | Operational Effect |
|---|---|---|---|
| **`"two_point"`** *(default)* | Hourly block (\(G = 6\) genes) | Selects two cut points \(0 \leq h_1 < h_2 \leq H\) along the time-step axis and swaps the contiguous block \([h_1, h_2)\) between \(\mathbf{p}_1\) and \(\mathbf{p}_2\). | Preserves complete multi-hour charging/discharging windows and keeps intra-hour gene couplings intact. |
| **`"uniform"`** | Hourly block (\(G = 6\) genes) | Draws an independent Bernoulli mask \(m_h \sim \text{Bernoulli}(0.5)\) for each hour \(h \in \{0, \dots, H - 1\}\) and swaps all 6 genes in hours where \(m_h = 1\). | Mixes hourly dispatch decisions across the entire horizon while keeping within-hour generator commitment and power aligned. |
| **`"blend"`** (BLX-\(\alpha\)) | Individual gene (\(j \in \{0, \dots, L - 1\}\)) | Samples independent weights \(\alpha_{1,j}, \alpha_{2,j} \sim \mathcal{U}(0, 1)\) and forms convex combinations: \(c_{1,j} = \alpha_{1,j} p_{1,j} + (1 - \alpha_{1,j}) p_{2,j}\) and \(c_{2,j} = \alpha_{2,j} p_{1,j} + (1 - \alpha_{2,j}) p_{2,j}\). | Explores intermediate continuous power levels between two parent schedules. |

**Design justification:** Operating at hourly boundaries (`GENES_PER_HOUR` strides) in `"two_point"` and `"uniform"` modes prevents splitting correlated intra-hour decisions—such as `generator_output_kw` and `generator_on`—during recombination.

## 3. Mutation & Constraint Repair

**Function:** `mutate()`

`mutate()` introduces stochastic variation into a candidate chromosome \(\mathbf{x}\) and immediately projects the result back onto the feasible hardware space.

### 3.1 Gene-Level Perturbation Rules

For each gene \(j \in \{0, \dots, L - 1\}\), mutation occurs independently with probability \(p_m\) (`mutation_rate`, default `0.1`). The perturbation rule depends on the gene's role within the 6-gene hourly block (`gene_type = j % GENES_PER_HOUR`):

1. **Generator Commitment Toggle (`gene_type == 4`, `generator_on`):**
   Flips the binary commitment state:

   \[
   x'_j = \begin{cases} 0.0 & \text{if } x_j \geq 0.5 \\ 1.0 & \text{if } x_j < 0.5 \end{cases}
   \]

   When toggled **on** (\(x'_j = 1.0\)) while the paired `generator_output_kw` gene (`j - 1`) is zero, `generator_output_kw` is simultaneously initialized to `cfg.GENERATOR_MINIMUM_OUTPUT_KW` so the commitment change is immediately effective.

2. **Continuous Dispatch Genes (`gene_type != 4`):**
   Adds zero-mean Gaussian noise scaled to `mutation_strength` (default `0.15`) times the gene's feasible range \((u_g - l_g)\):

   \[
   x'_j = x_j + \epsilon_j, \quad \epsilon_j \sim \mathcal{N}\!\left(0,\; \left[\sigma_{\text{mut}} \cdot (u_g - l_g)\right]^2\right)
   \]

### 3.2 Automatic Post-Mutation Repair

After mutating genes across the horizon, `mutate()` calls `repair_chromosome(mutated, availability=availability, forecast=forecast)` from `ga/chromosome.py`. This ensures every mutated offspring satisfies box bounds, component outage flags, diesel generator minimum loading thresholds, battery charge/discharge mutual exclusivity, and optional forecast power-balance limits.

**Design justification:** Separating continuous Gaussian scaling (proportional to each gene's physical kW range) from discrete unit-commitment flipping avoids vanishingly small perturbations on `generator_on` while preventing large-range variables (such as grid import) from drowning out smaller-range charger or battery limits.

## 4. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
|---|---|---|---|
| `tournament_selection(...)` | Selects one parent chromosome using \(k\)-way tournament competition. | `population`, `fitness`, `tournament_size`, `rng` | Copy of the winning 1D chromosome (`np.ndarray`). |
| `crossover(...)` | Recombines two parent chromosomes via `"two_point"`, `"uniform"`, or `"blend"` crossover. | `parent1`, `parent2`, `crossover_rate`, `method`, `rng` | Tuple `(child1, child2)` of 1D chromosomes. |
| `mutate(...)` | Applies range-scaled Gaussian mutation to continuous genes, flips `generator_on`, and repairs constraints. | `chromosome`, `mutation_rate`, `mutation_strength`, `availability`, `forecast`, `rng` | Repaired mutated 1D chromosome (`np.ndarray`). |
| `apply_elitism(...)` | Extracts copies of the top \(E\) lowest-fitness chromosomes for direct survival into the next generation. | `population`, `fitness`, `elite_count` | 2D `np.ndarray` of shape `(elite_count, L)`. |

## 5. Pipeline Integration

`ga/operators.py` connects population representation and constraint enforcement with the main generational optimization loop:

| Module | Integration |
|---|---|
| `ga/chromosome.py` | Provides `GENES_PER_HOUR`, `LOWER_BOUNDS`, `UPPER_BOUNDS`, `validate_chromosome()`, and `repair_chromosome()` to maintain structural and physical validity during recombination and mutation. |
| `config/system_config.py` | Supplies `GENERATOR_MINIMUM_OUTPUT_KW` when a mutation toggles a diesel generator online from an idle state. |
| `ga/optimizer.py` | Invokes `apply_elitism()`, `tournament_selection()`, `crossover()`, and `mutate()` on every generation to construct each new population. |

## 6. Overall Role in the Optimization System

The operators module provides the variation and selection mechanisms that drive evolutionary search across the multi-scenario fitness landscape. By pairing hour-aligned block crossover with range-normalized Gaussian mutation, discrete generator commitment toggling, and deterministic post-mutation repair, `ga/operators.py` balances global exploration of new dispatch strategies with local refinement of continuous power setpoints while guaranteeing physical feasibility at every step.
