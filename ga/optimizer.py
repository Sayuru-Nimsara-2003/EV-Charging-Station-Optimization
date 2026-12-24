import numpy as np

from config import system_config as cfg
from ga.chromosome import (
    create_random_chromosome,
    decode_chromosome
)
from ga.fitness import evaluate_chromosome
from ga.operators import (
    tournament_selection,
    crossover,
    mutate
)


# ============================================================
# Population evaluation
# ============================================================

def evaluate_population(
    population,
    scenarios,
    initial_battery_energy=None
):
    """
    Evaluate every chromosome in the population.
    """

    evaluations = []

    for chromosome in population:
        result = evaluate_chromosome(
            chromosome=chromosome,
            scenarios=scenarios,
            initial_battery_energy=initial_battery_energy
        )

        evaluations.append(result)

    fitness_values = np.array([
        result["fitness"]
        for result in evaluations
    ])

    return fitness_values, evaluations


# ============================================================
# Main genetic algorithm
# ============================================================

def optimize_dispatch(
    scenarios,
    population_size=None,
    max_generations=None,
    initial_battery_energy=None,
    random_seed=None,
    verbose=True,
    horizon_hours=None
):
    """
    Optimise an energy dispatch schedule using a GA.

    Supports both normal 24-hour optimisation and
    short-horizon emergency optimisation.

    Lower fitness values are better.
    """

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    if population_size is None:
        population_size = cfg.GA_POPULATION_SIZE

    if max_generations is None:
        max_generations = cfg.GA_MAX_GENERATIONS

    if random_seed is None:
        random_seed = cfg.RANDOM_SEED

    if population_size < 2:
        raise ValueError("Population size must be at least 2.")

    if max_generations < 1:
        raise ValueError("Maximum generations must be positive.")

    # --------------------------------------------------------
    # Determine optimisation horizon
    # --------------------------------------------------------

    scenario_lengths = [
        len(scenario)
        for scenario in scenarios
    ]

    if len(set(scenario_lengths)) != 1:
        raise ValueError(
            "All scenarios must have the same number of intervals."
        )

    scenario_horizon = scenario_lengths[0]

    if horizon_hours is None:
        horizon_hours = scenario_horizon

    if horizon_hours < 1:
        raise ValueError("Planning horizon must be positive.")

    if horizon_hours != scenario_horizon:
        raise ValueError(
            f"Planning horizon ({horizon_hours}) does not match "
            f"scenario length ({scenario_horizon})."
        )

    rng = np.random.default_rng(random_seed)

    if initial_battery_energy is None:
        initial_battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    elitism_count = cfg.GA_ELITISM_COUNT
    stagnation_limit = cfg.GA_STAGNATION_LIMIT

    if not 1 <= elitism_count < population_size:
        raise ValueError(
            "Elitism count must be at least 1 and smaller "
            "than the population size."
        )

    # --------------------------------------------------------
    # Initial population
    # --------------------------------------------------------

    population = [
        create_random_chromosome(
            rng,
            horizon_hours
        )
        for _ in range(population_size)
    ]

    best_chromosome = None
    best_fitness = float("inf")
    best_evaluation = None

    generations_without_improvement = 0
    history = []

    # --------------------------------------------------------
    # Evolutionary process
    # --------------------------------------------------------

    for generation in range(max_generations):

        fitness_values, evaluations = evaluate_population(
            population=population,
            scenarios=scenarios,
            initial_battery_energy=initial_battery_energy
        )

        generation_best_index = int(
            np.argmin(fitness_values)
        )

        generation_best_fitness = float(
            fitness_values[generation_best_index]
        )

        generation_mean_fitness = float(
            np.mean(fitness_values)
        )

        generation_best_chromosome = (
            population[generation_best_index].copy()
        )

        generation_best_evaluation = evaluations[
            generation_best_index
        ]

        # ----------------------------------------------------
        # Global best tracking
        # ----------------------------------------------------

        improved = generation_best_fitness < best_fitness

        if improved:
            best_fitness = generation_best_fitness
            best_chromosome = generation_best_chromosome.copy()
            best_evaluation = generation_best_evaluation
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        history.append({
            "generation": generation + 1,
            "best_fitness": generation_best_fitness,
            "mean_fitness": generation_mean_fitness,
            "global_best_fitness": best_fitness
        })

        if verbose and (
            generation == 0
            or (generation + 1) % 10 == 0
            or improved
        ):
            print(
                f"Generation {generation + 1:3d} | "
                f"Best: {generation_best_fitness:,.2f} | "
                f"Mean: {generation_mean_fitness:,.2f} | "
                f"Global best: {best_fitness:,.2f}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if generations_without_improvement >= stagnation_limit:
            if verbose:
                print(
                    "\nEarly stopping: no improvement for "
                    f"{stagnation_limit} generations."
                )
            break

        if generation == max_generations - 1:
            break

        # ----------------------------------------------------
        # Elitism
        # ----------------------------------------------------

        elite_indices = np.argsort(fitness_values)[
            :elitism_count
        ]

        new_population = [
            population[index].copy()
            for index in elite_indices
        ]

        # ----------------------------------------------------
        # Generate offspring
        # ----------------------------------------------------

        while len(new_population) < population_size:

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

            child1, child2 = crossover(
                parent1,
                parent2,
                rng
            )

            child1 = mutate(child1, rng)
            new_population.append(child1)

            if len(new_population) < population_size:
                child2 = mutate(child2, rng)
                new_population.append(child2)

        population = new_population

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    best_dispatch = decode_chromosome(best_chromosome)

    if verbose:
        print("\n" + "=" * 60)
        print("GENETIC ALGORITHM COMPLETED")
        print("=" * 60)
        print("Planning horizon:", f"{horizon_hours} hour(s)")
        print("Best fitness:", f"{best_fitness:,.2f}")
        print("Generations completed:", len(history))
        print(
            "Weighted operating cost:",
            f"{best_evaluation['weighted_operating_cost']:,.2f}"
        )
        print(
            "Weighted unserved EV energy:",
            f"{best_evaluation['weighted_unserved_ev_kwh']:.2f} kWh"
        )

    return {
        "best_chromosome": best_chromosome,
        "best_dispatch": best_dispatch,
        "best_fitness": best_fitness,
        "best_evaluation": best_evaluation,
        "history": history,
        "generations_completed": len(history),
        "horizon_hours": horizon_hours
    }