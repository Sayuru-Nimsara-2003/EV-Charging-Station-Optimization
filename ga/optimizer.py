import os
import atexit
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import system_config as cfg
from ga.chromosome import (
    create_initial_population,
    decode_chromosome,
)
from ga.fitness import evaluate_chromosome
from ga.operators import (
    tournament_selection,
    crossover,
    mutate,
)


_POOL = None
_POOL_WORKERS = None


def _eval_chromosome_worker(args):
    """Top-level picklable worker function for parallel fitness evaluation."""
    chromosome, scenarios, initial_battery_energy = args

    return evaluate_chromosome(
        chromosome=chromosome,
        scenarios=scenarios,
        initial_battery_energy=initial_battery_energy,
        return_details=False,
    )


def _get_executor(num_workers):
    """Returns a persistent ProcessPoolExecutor reused across rolling intervals."""
    global _POOL, _POOL_WORKERS

    if _POOL is None or _POOL_WORKERS != num_workers:
        if _POOL is not None:
            _POOL.shutdown(wait=False)

        _POOL = ProcessPoolExecutor(max_workers=num_workers)
        _POOL_WORKERS = num_workers
        atexit.register(_POOL.shutdown, wait=False)

    return _POOL


# ============================================================
# Population evaluation
# ============================================================

def evaluate_population(
    population,
    scenarios,
    initial_battery_energy=None,
    executor=None,
):
    """
    Evaluate every chromosome in the population.

    Lower fitness values are better.
    """
    if len(population) == 0:
        return np.asarray([], dtype=float), []

    if executor is not None and len(population) > 1:
        tasks = [
            (chromosome, scenarios, initial_battery_energy)
            for chromosome in population
        ]

        evaluations = list(
            executor.map(_eval_chromosome_worker, tasks)
        )

    else:
        evaluations = [
            evaluate_chromosome(
                chromosome=chromosome,
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                return_details=False,
            )
            for chromosome in population
        ]

    fitness_values = np.asarray(
        [result["fitness"] for result in evaluations],
        dtype=float,
    )

    if not np.all(np.isfinite(fitness_values)):
        raise ValueError(
            "Population evaluation produced non-finite fitness values."
        )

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
    horizon_hours=None,
):
    """
    Optimise an energy dispatch schedule using a GA.

    Uses a hybrid initial population containing random and
    forecast-informed candidate schedules.

    Supports normal and shorter emergency optimisation horizons.
    """
    if scenarios is None or len(scenarios) == 0:
        raise ValueError("At least one scenario is required.")

    if population_size is None:
        population_size = cfg.GA_POPULATION_SIZE

    if max_generations is None:
        max_generations = cfg.GA_MAX_GENERATIONS

    if random_seed is None:
        random_seed = cfg.RANDOM_SEED

    if (
        not isinstance(population_size, (int, np.integer))
        or population_size < 2
    ):
        raise ValueError("Population size must be an integer of at least 2.")

    if (
        not isinstance(max_generations, (int, np.integer))
        or max_generations < 1
    ):
        raise ValueError("Maximum generations must be a positive integer.")

    if (
        not isinstance(random_seed, (int, np.integer))
        or random_seed < 0
    ):
        raise ValueError("Random seed must be a non-negative integer.")

    # --------------------------------------------------------
    # Determine optimisation horizon
    # --------------------------------------------------------

    scenario_lengths = [
        len(scenario)
        for scenario in scenarios
    ]

    if (
        not scenario_lengths
        or any(length < 1 for length in scenario_lengths)
    ):
        raise ValueError("Scenarios must contain at least one interval.")

    if len(set(scenario_lengths)) != 1:
        raise ValueError(
            "All scenarios must have the same number of intervals."
        )

    scenario_horizon = scenario_lengths[0]

    if horizon_hours is None:
        horizon_hours = scenario_horizon

    if (
        not isinstance(horizon_hours, (int, np.integer))
        or horizon_hours < 1
    ):
        raise ValueError("Planning horizon must be a positive integer.")

    if horizon_hours != scenario_horizon:
        raise ValueError(
            f"Planning horizon ({horizon_hours}) does not match "
            f"scenario length ({scenario_horizon})."
        )

    # --------------------------------------------------------
    # GA configuration
    # --------------------------------------------------------

    elitism_count = cfg.GA_ELITISM_COUNT
    stagnation_limit = cfg.GA_STAGNATION_LIMIT

    if not 1 <= elitism_count < population_size:
        raise ValueError(
            "Elitism count must be at least 1 and smaller "
            "than the population size."
        )

    if (
        not isinstance(stagnation_limit, (int, np.integer))
        or stagnation_limit < 1
    ):
        raise ValueError("Stagnation limit must be a positive integer.")

    rng = np.random.default_rng(random_seed)

    if initial_battery_energy is None:
        initial_battery_energy = cfg.BATTERY_INITIAL_ENERGY_KWH

    # --------------------------------------------------------
    # Hybrid initial population
    # --------------------------------------------------------

    # The first scenario supplies the nominal forecast and
    # component availability used to construct heuristic seeds.
    nominal_scenario = scenarios[0]

    population = create_initial_population(
        population_size=population_size,
        forecast=nominal_scenario,
        initial_battery_energy_kwh=initial_battery_energy,
        availability=nominal_scenario,
        rng=rng,
        horizon_hours=horizon_hours,
    )

    if population.shape != (
        population_size,
        horizon_hours * cfg.GA_GENES_PER_HOUR,
    ):
        raise ValueError(
            "Initial population has an unexpected shape."
        )

    # --------------------------------------------------------
    # Parallel worker pool setup
    # --------------------------------------------------------

    num_workers = min(
        max(1, (os.cpu_count() or 4) - 1),
        population_size,
    )

    executor = _get_executor(num_workers) if num_workers > 1 else None

    # --------------------------------------------------------
    # Best-solution tracking
    # --------------------------------------------------------

    best_chromosome = None
    best_fitness = float("inf")
    best_evaluation = None

    generations_without_improvement = 0
    history = []

    fitness_values = None
    evaluations = None

    # --------------------------------------------------------
    # Evolutionary process
    # --------------------------------------------------------

    for generation in range(max_generations):

        if generation == 0:
            fitness_values, evaluations = evaluate_population(
                population=population,
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                executor=executor,
            )

        else:
            # Elites at [:elitism_count] are unchanged; only evaluate new offspring
            child_fitness, child_evaluations = evaluate_population(
                population=population[elitism_count:],
                scenarios=scenarios,
                initial_battery_energy=initial_battery_energy,
                executor=executor,
            )

            fitness_values = np.concatenate([
                fitness_values[:elitism_count],
                child_fitness,
            ])

            evaluations = (
                evaluations[:elitism_count] + child_evaluations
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
            "global_best_fitness": best_fitness,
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

        elite_indices = np.argsort(fitness_values)[:elitism_count]

        new_population = [
            population[index].copy()
            for index in elite_indices
        ]

        elite_fitness = fitness_values[elite_indices]

        elite_evaluations = [
            evaluations[index]
            for index in elite_indices
        ]

        # ----------------------------------------------------
        # Generate offspring
        # ----------------------------------------------------

        while len(new_population) < population_size:
            parent1 = tournament_selection(
                population,
                fitness_values,
                rng,
            )

            parent2 = tournament_selection(
                population,
                fitness_values,
                rng,
            )

            child1, child2 = crossover(
                parent1,
                parent2,
                rng,
                availability=nominal_scenario,
            )

            child1 = mutate(
                child1,
                rng,
                availability=nominal_scenario,
            )

            new_population.append(child1)

            if len(new_population) < population_size:
                child2 = mutate(
                    child2,
                    rng,
                    availability=nominal_scenario,
                )

                new_population.append(child2)

        population = np.asarray(new_population, dtype=float)

        fitness_values = elite_fitness
        evaluations = elite_evaluations

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    if best_chromosome is None or best_evaluation is None:
        raise RuntimeError("GA did not produce a valid solution.")

    best_dispatch = decode_chromosome(
        best_chromosome,
        availability=nominal_scenario,
    )

    if verbose:
        print("\n" + "=" * 60)
        print("GENETIC ALGORITHM COMPLETED")
        print("=" * 60)
        print("Planning horizon:", f"{horizon_hours} hour(s)")
        print("Best fitness:", f"{best_fitness:,.2f}")
        print("Generations completed:", len(history))

        print(
            "Weighted operating cost:",
            f"{best_evaluation['weighted_operating_cost']:,.2f}",
        )

        print(
            "Weighted unserved EV energy:",
            f"{best_evaluation['weighted_unserved_ev_kwh']:.2f} kWh",
        )

    return {
        "best_chromosome": best_chromosome,
        "best_dispatch": best_dispatch,
        "best_fitness": best_fitness,
        "best_evaluation": best_evaluation,
        "history": history,
        "generations_completed": len(history),
        "horizon_hours": horizon_hours,
    }