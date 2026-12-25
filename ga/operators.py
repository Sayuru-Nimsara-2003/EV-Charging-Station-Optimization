import numpy as np

from config import system_config as cfg
from ga.chromosome import (
    GENES_PER_HOUR,
    GENE_NAMES,
    LOWER_BOUNDS,
    UPPER_BOUNDS,
    repair_chromosome,
    validate_chromosome
)


GENERATOR_ON_INDEX = GENE_NAMES.index("generator_on")
GENERATOR_OUTPUT_INDEX = GENE_NAMES.index("generator_output_kw")


# ============================================================
# Shared validation
# ============================================================

def validate_rng(rng):

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator.")


# ============================================================
# Tournament selection
# ============================================================

def tournament_selection(
    population,
    fitness_values,
    rng,
    tournament_size=None
):
    """
    Select one chromosome using tournament selection.

    Lower fitness values are better.
    """

    validate_rng(rng)

    population = np.asarray(population, dtype=float)
    fitness_values = np.asarray(fitness_values, dtype=float)

    if population.ndim != 2 or len(population) == 0:
        raise ValueError("Population must be a non-empty 2D array.")

    if len(population) != len(fitness_values):
        raise ValueError(
            "Population and fitness arrays must have equal lengths."
        )

    if not np.all(np.isfinite(population)):
        raise ValueError("Population contains non-finite values.")

    if not np.all(np.isfinite(fitness_values)):
        raise ValueError("Fitness values must be finite.")

    if tournament_size is None:
        tournament_size = cfg.GA_TOURNAMENT_SIZE

    if (
        not isinstance(tournament_size, (int, np.integer))
        or tournament_size < 1
    ):
        raise ValueError("Tournament size must be a positive integer.")

    tournament_size = min(tournament_size, len(population))

    candidates = rng.choice(
        len(population),
        size=tournament_size,
        replace=False
    )

    winner_index = candidates[
        np.argmin(fitness_values[candidates])
    ]

    return population[winner_index].copy()


# ============================================================
# Crossover
# ============================================================

def crossover(parent1, parent2, rng, availability=None):
    """
    Arithmetic crossover for continuous genes and uniform
    crossover for binary generator activation genes.
    """

    validate_rng(rng)

    parent1 = validate_chromosome(parent1)
    parent2 = validate_chromosome(parent2)

    if parent1.shape != parent2.shape:
        raise ValueError(
            "Parent chromosomes must have equal shapes."
        )

    child1 = parent1.copy()
    child2 = parent2.copy()

    if rng.random() >= cfg.GA_CROSSOVER_PROBABILITY:
        return (
            repair_chromosome(child1, availability=availability),
            repair_chromosome(child2, availability=availability)
        )

    alpha = rng.random(len(parent1))

    # Arithmetic crossover for continuous decision variables.
    child1 = alpha * parent1 + (1.0 - alpha) * parent2
    child2 = alpha * parent2 + (1.0 - alpha) * parent1

    # Uniform crossover for generator on/off decisions.
    generator_indices = np.arange(
        GENERATOR_ON_INDEX,
        len(parent1),
        GENES_PER_HOUR
    )

    swap_mask = rng.random(len(generator_indices)) < 0.5

    for index, swap in zip(generator_indices, swap_mask):

        if swap:
            child1[index], child2[index] = (
                child2[index],
                child1[index]
            )

    return (
        repair_chromosome(child1, availability=availability),
        repair_chromosome(child2, availability=availability)
    )


# ============================================================
# Mutation
# ============================================================

def mutate(chromosome, rng, availability=None):
    """
    Apply Gaussian mutation to continuous genes and bit-flip
    mutation to generator activation genes.

    Mutation probability is applied independently per gene.
    """

    validate_rng(rng)

    chromosome = validate_chromosome(chromosome).copy()

    mutation_probability = cfg.GA_MUTATION_PROBABILITY

    if (
        not np.isfinite(mutation_probability)
        or not 0.0 <= mutation_probability <= 1.0
    ):
        raise ValueError(
            "Mutation probability must be between 0 and 1."
        )

    gene_ranges = np.tile(
        UPPER_BOUNDS - LOWER_BOUNDS,
        len(chromosome) // GENES_PER_HOUR
    )

    for index in range(len(chromosome)):

        if rng.random() >= mutation_probability:
            continue

        gene_offset = index % GENES_PER_HOUR

        if gene_offset == GENERATOR_ON_INDEX:

            chromosome[index] = (
                1.0 if chromosome[index] < 0.5 else 0.0
            )

            output_idx = index - GENERATOR_ON_INDEX + GENERATOR_OUTPUT_INDEX
            if chromosome[index] == 1.0 and chromosome[output_idx] <= 0.0:
                chromosome[output_idx] = rng.uniform(
                    cfg.GENERATOR_MINIMUM_OUTPUT_KW,
                    cfg.GENERATOR_PRIME_POWER_KW
                )

        else:

            mutation_scale = 0.10 * gene_ranges[gene_offset]

            chromosome[index] += rng.normal(
                loc=0.0,
                scale=mutation_scale
            )

    return repair_chromosome(
        chromosome,
        availability=availability
    )
