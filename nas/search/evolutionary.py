"""Evolutionary Neural Architecture Search.

Uses a genetic algorithm with:
- Tournament selection
- Single-point and uniform crossover
- Point mutation of operations, connections, and topology
- Elitism to preserve top performers across generations

Operates on the macro search space by default, but can work with any genotype
that supports mutation and crossover.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Callable

import torch

from nas.search.base import BaseSearcher, SearchResult
from nas.spaces.macro import (
    MacroGenotype, MacroSearchSpace,
    random_macro_genotype, mutate_macro, crossover_macro,
)

logger = logging.getLogger(__name__)


@dataclass
class Individual:
    """A single member of the population."""
    genotype: MacroGenotype
    fitness: float = 0.0
    age: int = 0


class EvolutionarySearcher(BaseSearcher):
    """Evolutionary NAS with tournament selection, crossover, and mutation."""

    def __init__(
        self,
        population_size: int = 50,
        num_generations: int = 100,
        tournament_size: int = 5,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.1,
        elite_count: int = 5,
        fitness_fn: Callable[[MacroGenotype], float] | None = None,
        num_classes: int = 10,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ):
        super().__init__(device)
        self.population_size = population_size
        self.num_generations = num_generations
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite_count = elite_count
        self.num_classes = num_classes
        self.rng = random.Random(seed)

        # Fitness function: user can inject their own evaluator
        self._fitness_fn = fitness_fn or self._default_fitness

    def search(self, **kwargs: Any) -> SearchResult:
        """Run evolutionary search."""
        self._start_timer()

        # Initialize population
        population = [
            Individual(genotype=random_macro_genotype(self.rng))
            for _ in range(self.population_size)
        ]
        self._evaluate_population(population)

        best_ever = max(population, key=lambda ind: ind.fitness)

        for gen in range(self.num_generations):
            # Sort by fitness (descending)
            population.sort(key=lambda ind: ind.fitness, reverse=True)

            # Elitism — carry top individuals unchanged
            next_gen = [Individual(genotype=ind.genotype, fitness=ind.fitness)
                        for ind in population[:self.elite_count]]

            # Fill the rest via selection + crossover + mutation
            while len(next_gen) < self.population_size:
                parent_a = self._tournament_select(population)
                parent_b = self._tournament_select(population)

                if self.rng.random() < self.crossover_rate:
                    child_geno = crossover_macro(parent_a.genotype, parent_b.genotype, self.rng)
                else:
                    child_geno = parent_a.genotype

                if self.rng.random() < self.mutation_rate:
                    child_geno = mutate_macro(child_geno, self.rng)

                next_gen.append(Individual(genotype=child_geno))

            # Evaluate new individuals (skip elites that already have fitness)
            new_individuals = [ind for ind in next_gen if ind.fitness == 0.0]
            self._evaluate_population(new_individuals)

            population = next_gen[:self.population_size]

            gen_best = max(population, key=lambda ind: ind.fitness)
            if gen_best.fitness > best_ever.fitness:
                best_ever = gen_best

            avg_fitness = sum(ind.fitness for ind in population) / len(population)
            self._log_step(
                gen, best_fitness=gen_best.fitness,
                avg_fitness=avg_fitness, best_ever=best_ever.fitness,
            )
            logger.info(
                f"Gen {gen:3d} | best={gen_best.fitness:.4f} "
                f"avg={avg_fitness:.4f} | best_ever={best_ever.fitness:.4f}"
            )

        return SearchResult(
            architecture=best_ever.genotype,
            validation_accuracy=best_ever.fitness,
            search_time_seconds=self._elapsed(),
            history=self.history,
            metadata={
                "strategy": "evolutionary",
                "generations": self.num_generations,
                "population_size": self.population_size,
            },
        )

    def _tournament_select(self, population: list[Individual]) -> Individual:
        """Select the best individual from a random tournament subset."""
        contestants = self.rng.sample(population, min(self.tournament_size, len(population)))
        return max(contestants, key=lambda ind: ind.fitness)

    def _evaluate_population(self, individuals: list[Individual]) -> None:
        """Evaluate fitness for a list of individuals."""
        for ind in individuals:
            ind.fitness = self._fitness_fn(ind.genotype)

    def _default_fitness(self, genotype: MacroGenotype) -> float:
        """Default proxy fitness using zero-cost proxy (SynFlow score).

        For real experiments, replace with actual training or a learned predictor.
        """
        try:
            model = MacroSearchSpace(genotype, num_classes=self.num_classes).to(self.device)
            model.eval()

            # Use SynFlow as a quick zero-cost proxy
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.abs()

            x = torch.ones(1, 3, 32, 32, device=self.device)
            logits = model(x)
            loss = logits.sum()
            loss.backward()

            score = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    score += (p.data * p.grad.data).abs().sum().item()

            # Normalize by parameter count (prefer efficient architectures)
            num_params = sum(p.numel() for p in model.parameters())
            normalized = score / max(num_params, 1)

            del model
            return normalized

        except Exception as e:
            logger.warning(f"Fitness evaluation failed: {e}")
            return 0.0
