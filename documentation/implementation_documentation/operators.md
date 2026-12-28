# Genetic Operators (`ga/operators.py`)

## Overview
The `ga/operators.py` module implements the evolutionary search operators—**tournament selection**, **hybrid crossover**, and **hybrid mutation**—used by the Genetic Algorithm (GA) to explore and refine 24-hour microgrid dispatch schedules. Because each hourly block in a chromosome mixes continuous power setpoints with binary generator status flags, crossover and mutation apply tailored mathematical transformations to each gene type before invoking `repair_chromosome()` to guarantee physical and availability feasibility.

---

## 1. Mixed-Integer Chromosome Handling

Each planning interval $t \in \{0, \dots, T-1\}$ consists of `GENES_PER_HOUR` decision variables defined in `ga/chromosome.py`:
* **Discrete Gene (`generator_on`):** Binary commitment flag ($0$ = off, $1$ = on) located at offset `GENERATOR_ON_INDEX`.
* **Continuous Genes:** Real-valued power setpoints (including `generator_output_kw` at `GENERATOR_OUTPUT_INDEX` and battery/grid dispatch variables) bounded by `[LOWER_BOUNDS, UPPER_BOUNDS]`.

All operators require an explicit `np.random.Generator` instance (`validate_rng`) to ensure reproducible stochastic experiments across rolling-horizon runs.

---

## 2. Evolutionary Operators

### 2.1 Tournament Selection (`tournament_selection`)
Selects a parent chromosome for reproduction using **minimization tournament selection** without replacement:

1. Samples $k = \min(\text{tournament\_size},\; N_{\text{pop}})$ distinct candidate indices uniformly at random (defaulting to `cfg.GA_TOURNAMENT_SIZE`).
2. Selects the candidate with the lowest fitness score:
   $$i^* = \arg\min_{i \in \mathcal{C}} F(i)$$
3. Returns an independent `.copy()` of the winning chromosome to prevent unintended in-place mutations.

---

### 2.2 Hybrid Crossover (`crossover`)
Combines two validated parent chromosomes ($P_1, P_2$) with probability $p_c = \text{cfg.GA\_CROSSOVER\_PROBABILITY}$:

* **If skipped ($u \ge p_c$):** Both parents are cloned, passed through `repair_chromosome(..., availability=availability)`, and returned unchanged.
* **Continuous Genes (Whole Arithmetic Crossover):**
  For every gene index $j$, a blending weight $\alpha_j \sim \mathcal{U}(0, 1)$ is drawn independently:
  $$C_{1, j} = \alpha_j P_{1, j} + (1 - \alpha_j) P_{2, j}$$
  $$C_{2, j} = \alpha_j P_{2, j} + (1 - \alpha_j) P_{1, j}$$
* **Binary Generator Genes (Uniform Crossover):**
  At every hourly `generator_on` index, arithmetic blending is overwritten by a coin-flip swap ($p = 0.5$) between $P_1$ and $P_2$ so generator commitment remains strictly binary (`0.0` or `1.0`).
* **Post-Crossover Repair:**
  Both offspring are passed through `repair_chromosome(..., availability=availability)` to enforce equipment bounds, generator minimum/prime loading limits, and outage availability masks.

---

### 2.3 Hybrid Mutation (`mutate`)
Iterates independently over every gene index $j$ in a validated chromosome copy, applying mutation whenever $u_j < p_m$ ($p_m = \text{cfg.GA\_MUTATION\_PROBABILITY}$):

* **Binary Generator Flip (`generator_on`):**
  * Flips the commitment state: $g_{\text{on}} \leftarrow 1.0 - g_{\text{on}}$.
  * **Coupled Output Initialization:** If the generator is switched **ON** ($1.0$) while its corresponding `generator_output_kw` gene is $\le 0.0$, the output gene is immediately sampled uniformly within the generator's valid operating band:
    $$P_{\text{gen}} \sim \mathcal{U}\left(P_{\text{gen, min}},\; P_{\text{gen, prime}}\right)$$
    This prevents the mutation from being immediately nullified by zero-output repair rules.
* **Continuous Gene Perturbation (Gaussian Mutation):**
  Adds zero-mean Gaussian noise scaled to **10%** of that gene's feasible range ($R_g = \text{UPPER\_BOUNDS}_g - \text{LOWER\_BOUNDS}_g$):
  $$x_j \leftarrow x_j + \mathcal{N}\left(0,\; (0.10 \cdot R_{j \bmod G})^2\right)$$
  where $G = \text{GENES\_PER\_HOUR}$.
* **Post-Mutation Repair:**
  The mutated chromosome is passed through `repair_chromosome(..., availability=availability)` to clamp out-of-bounds perturbations and synchronize coupled variables.

---

## 3. Core Functions Reference

| Function | Purpose | Key Inputs | Returns |
| :--- | :--- | :--- | :--- |
| `validate_rng(rng)` | Verifies that `rng` is a `np.random.Generator` instance. | `rng` | `None` (raises `TypeError` if invalid) |
| `tournament_selection(...)` | Selects one parent chromosome via minimization tournament without replacement. | `population`, `fitness_values`, `rng`, `tournament_size` | `np.ndarray` (1D copy of winning chromosome) |
| `crossover(...)` | Performs arithmetic crossover on continuous genes and uniform swap on `generator_on` genes, followed by feasibility repair. | `parent1`, `parent2`, `rng`, `availability` | `tuple[np.ndarray, np.ndarray]` (`child1`, `child2`) |
| `mutate(...)` | Applies bit-flip mutation (with coupled generator output initialization) and 10%-range Gaussian perturbation, followed by repair. | `chromosome`, `rng`, `availability` | `np.ndarray` (repaired mutated chromosome) |
