#!/usr/bin/env python3
"""Example: Run DARTS architecture search on CIFAR-10.

Usage:
    python examples/search_cifar10.py --strategy darts --epochs 5
"""

import argparse
import logging
import torch

from nas.search.darts import DARTSSearcher
from nas.search.evolutionary import EvolutionarySearcher
from nas.search.random_search import RandomSearcher
from nas.search.bayesian import BayesianSearcher
from nas.evaluation.benchmark import BenchmarkSuite
from nas.spaces.macro import MacroSearchSpace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main():
    parser = argparse.ArgumentParser(description="NAS on CIFAR-10")
    parser.add_argument("--strategy", choices=["darts", "evolutionary", "random", "bayesian"],
                        default="darts")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(42)

    if args.strategy == "darts":
        searcher = DARTSSearcher(
            num_cells=4, num_nodes=2, init_channels=8,
            search_epochs=args.epochs, device=args.device,
        )
    elif args.strategy == "evolutionary":
        searcher = EvolutionarySearcher(
            population_size=20, num_generations=args.epochs,
            device=args.device,
        )
    elif args.strategy == "bayesian":
        searcher = BayesianSearcher(
            num_iterations=args.epochs + 10, initial_random=10,
            device=args.device,
        )
    else:
        searcher = RandomSearcher(num_samples=args.epochs * 10, device=args.device)

    print(f"\n{'='*60}")
    print(f"  Running {args.strategy.upper()} search ({args.epochs} epochs)")
    print(f"{'='*60}\n")

    result = searcher.search()

    print(f"\nBest architecture: {result.architecture}")
    print(f"Validation proxy score: {result.validation_accuracy:.6f}")
    print(f"Search time: {result.search_time_seconds:.1f}s")

    # Benchmark the found architecture (for macro-space strategies)
    if args.strategy != "darts" and result.architecture is not None:
        model = MacroSearchSpace(result.architecture, num_classes=10)
        suite = BenchmarkSuite(device=args.device)
        bench = suite.benchmark(model, name=f"{args.strategy}_best")
        print(f"\nBenchmark: {bench.params_m:.2f}M params, "
              f"{bench.flops_m:.1f}M FLOPs, {bench.latency_mean_ms:.2f}ms")


if __name__ == "__main__":
    main()
