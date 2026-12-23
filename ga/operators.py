
import numpy as np

from config import system_config as cfg
from ga.chromosome import (
    LOWER_BOUNDS,
    UPPER_BOUNDS,
    repair_chromosome
)


GENES_PER_HOUR = 6
GENERATOR_ON_INDEX = 4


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

    if tournament_size is None:
        tournament_size = cfg.GA_TOURNAMENT_SIZE

    if len(population) != len(fitness_values):
        raise ValueError(
            "Population and fitness arrays must have equal lengths."
        )

    if tournament_size < 1:
        raise ValueError("Tournament size must be positive.")

    tournament_size = min(tournament_size, len(population))

    candidates = rng.choice(
        len(population),
        size=tournament_size,
        replace=False
    )

    winner_index = min(
        candidates,
        key=lambda index: fitness_values[index]
    )

    return population[winner_index].copy()


# ============================================================
# Crossover
# ============================================================

def crossover(parent1, parent2, rng):
    """
    Arithmetic crossover for continuous genes and uniform
    crossover for binary generator activation genes.
    """

    parent1 = np.asarray(parent1, dtype=float)
    parent2 = np.asarray(parent2, dtype=float)

    if parent1.shape != parent2.shape:
        raise ValueError("Parent chromosomes must have equal shapes.")

    child1 = parent1.copy()
    child2 = parent2.copy()

    if rng.random() >= cfg.GA_CROSSOVER_PROBABILITY:
        return (
            repair_chromosome(child1),
            repair_chromosome(child2)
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

    child1 = repair_chromosome(child1)
    child2 = repair_chromosome(child2)

    return child1, child2


# ============================================================
# Mutation
# ============================================================

def mutate(chromosome, rng):
    """
    Apply Gaussian mutation to continuous genes and bit-flip
    mutation to generator activation genes.

    Mutation probability is applied independently per gene.
    """

    chromosome = np.asarray(
        chromosome,
        dtype=float
    ).copy()

    mutation_probability = cfg.GA_MUTATION_PROBABILITY

    if not 0.0 <= mutation_probability <= 1.0:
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

        if index % GENES_PER_HOUR == GENERATOR_ON_INDEX:
            chromosome[index] = (
                1.0 if chromosome[index] < 0.5 else 0.0
            )

        else:
            mutation_scale = 0.10 * gene_ranges[index]

            chromosome[index] += rng.normal(
                loc=0.0,
                scale=mutation_scale
            )

    return repair_chromosome(chromosome)
