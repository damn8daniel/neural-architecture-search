#!/usr/bin/env python3
"""Example: Compare all four search strategies head-to-head.

Runs a quick search with each strategy, benchmarks the discovered
architectures, and generates a comparison report.

Usage:
    python examples/compare_strategies.py
"""

import logging
import json
from pathlib import Path

import torch

from nas.search.darts import DARTSSearcher
from nas.search.evolutionary import EvolutionarySearcher
from nas.search.random_search import RandomSearcher
from nas.search.bayesian import BayesianSearcher
from nas.evaluation.benchmark import BenchmarkSuite
from nas.spaces.macro import MacroSearchSpace
from nas.visualization.charts import plot_search_progress, plot_pareto_front
from nas.visualization.report import generate_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main():
    torch.manual_seed(42)
    device = "cpu"
    output_dir = Path("./results/comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = {
        "evolutionary": EvolutionarySearcher(
            population_size=15, num_generations=10,
            device=device, seed=42,
        ),
        "bayesian": BayesianSearcher(
            num_iterations=20, initial_random=10,
            device=device, seed=42,
        ),
        "random": RandomSearcher(
            num_samples=30, device=device, seed=42,
        ),
    }

    results = []
    benchmark_results = []
    suite = BenchmarkSuite(device=device)

    for name, searcher in strategies.items():
        print(f"\n{'='*50}")
        print(f"  {name.upper()} Search")
        print(f"{'='*50}")

        result = searcher.search()
        results.append({
            "architecture": str(result.architecture),
            "validation_accuracy": result.validation_accuracy,
            "search_time_seconds": result.search_time_seconds,
            "metadata": result.metadata,
        })

        # Plot individual search progress
        plot_search_progress(
            result.history,
            title=f"{name.title()} Search Progress",
            output=str(output_dir / f"{name}_progress.html"),
        )

        # Benchmark
        if result.architecture is not None:
            model = MacroSearchSpace(result.architecture, num_classes=10)
            bench = suite.benchmark(model, name=name)
            benchmark_results.append(bench.to_dict())

    # Pareto front
    if benchmark_results:
        plot_pareto_front(
            benchmark_results,
            output=str(output_dir / "pareto_front.html"),
        )

    # Full report
    generate_report(
        results,
        benchmark_results=benchmark_results,
        output=str(output_dir / "report.html"),
        title="NAS Strategy Comparison",
    )

    print(f"\n{'='*50}")
    print("  Comparison Summary")
    print(f"{'='*50}")
    for r, b in zip(results, benchmark_results):
        strategy = r["metadata"]["strategy"]
        print(f"  {strategy:15s} | proxy={r['validation_accuracy']:.4f} | "
              f"params={b['params_M']:.2f}M | FLOPs={b['flops_M']:.1f}M | "
              f"time={r['search_time_seconds']:.1f}s")

    print(f"\nReport: {output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
