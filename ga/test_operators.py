
import numpy as np

from config import system_config as cfg
from ga.chromosome import create_random_chromosome
from ga.operators import (
    tournament_selection,
    crossover,
    mutate
)

rng = np.random.default_rng(cfg.RANDOM_SEED)

# Create a small test population.
population = [
    create_random_chromosome(rng)
    for _ in range(10)
]

fitness_values = np.array([
    500000, 450000, 600000, 700000, 400000,
    550000, 480000, 650000, 420000, 800000
], dtype=float)

# Test tournament selection.
parent1 = tournament_selection(
    population,
    fitness_values,
    rng
)

parent2 = tournament_selection(
    population,
    fitness_values,
    rng
)

# Test crossover.
child1, child2 = crossover(
    parent1,
    parent2,
    rng
)

# Test mutation.
mutated_child = mutate(
    child1,
    rng
)

print("Parent length:", len(parent1))
print("Child 1 length:", len(child1))
print("Child 2 length:", len(child2))
print("Mutated chromosome length:", len(mutated_child))

print(
    "All chromosomes have valid lengths:",
    all(
        len(chromosome) == 144
        for chromosome in [
            parent1, parent2, child1, child2, mutated_child
        ]
    )
)

print("Operator tests completed.")
