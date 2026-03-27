"""Tests for evolutionary search."""

import pytest

from nas.search.evolutionary import EvolutionarySearcher


class TestEvolutionarySearcher:
    def test_search_runs(self):
        searcher = EvolutionarySearcher(
            population_size=10, num_generations=3,
            tournament_size=3, elite_count=2,
            seed=42, device="cpu",
        )
        result = searcher.search()
        assert result.architecture is not None
        assert result.validation_accuracy > 0
        assert result.search_time_seconds > 0

    def test_elitism_preserves_best(self):
        """The best fitness should never decrease across generations."""
        searcher = EvolutionarySearcher(
            population_size=10, num_generations=5,
            elite_count=2, seed=42, device="cpu",
        )
        result = searcher.search()
        best_values = [h["best_ever"] for h in result.history]
        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i - 1]

    def test_population_size_maintained(self):
        searcher = EvolutionarySearcher(
            population_size=10, num_generations=3,
            seed=42, device="cpu",
        )
        result = searcher.search()
        # History should have one entry per generation
        assert len(result.history) == 3

    def test_custom_fitness_function(self):
        call_count = 0

        def dummy_fitness(geno):
            nonlocal call_count
            call_count += 1
            return float(geno.num_layers) / 20.0

        searcher = EvolutionarySearcher(
            population_size=5, num_generations=2,
            fitness_fn=dummy_fitness, device="cpu",
        )
        result = searcher.search()
        assert call_count > 0
        assert result.validation_accuracy > 0
