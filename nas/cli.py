"""Command-line interface for the NAS engine."""

from __future__ import annotations

import logging
import json
from pathlib import Path
from typing import Any

import click
import torch

from nas.config import NASConfig


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
@click.option("--config", "-c", type=click.Path(exists=True), default=None,
              help="Path to YAML config file")
@click.option("--device", "-d", default="auto", help="Device: cpu, cuda, mps, or auto")
@click.pass_context
def main(ctx: click.Context, config: str | None, device: str) -> None:
    """Neural Architecture Search Engine.

    Search for optimal neural network architectures using DARTS, evolutionary,
    Bayesian, or random strategies.
    """
    cfg = NASConfig.from_yaml(config) if config else NASConfig()
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    ctx.ensure_object(dict)
    ctx.obj["config"] = cfg
    ctx.obj["device"] = device
    _setup_logging(cfg.log_level)


@main.command()
@click.option("--strategy", "-s", type=click.Choice(["darts", "evolutionary", "random", "bayesian"]),
              default=None, help="Override search strategy")
@click.option("--epochs", "-e", type=int, default=None, help="Override search epochs")
@click.option("--output", "-o", default="./results", help="Output directory")
@click.pass_context
def search(ctx: click.Context, strategy: str | None, epochs: int | None,
           output: str) -> None:
    """Run architecture search."""
    cfg: NASConfig = ctx.obj["config"]
    device = ctx.obj["device"]

    if strategy:
        cfg.strategy = strategy
    if epochs:
        cfg.search_epochs = epochs

    Path(output).mkdir(parents=True, exist_ok=True)
    click.echo(f"Running {cfg.strategy.upper()} search on {device}")

    torch.manual_seed(cfg.seed)

    if cfg.strategy == "darts":
        from nas.search.darts import DARTSSearcher
        searcher = DARTSSearcher(
            search_epochs=cfg.search_epochs,
            arch_lr=cfg.darts.arch_learning_rate,
            arch_wd=cfg.darts.arch_weight_decay,
            weight_lr=cfg.darts.weight_learning_rate,
            weight_momentum=cfg.darts.weight_momentum,
            weight_wd=cfg.darts.weight_decay,
            grad_clip=cfg.darts.grad_clip,
            unrolled=cfg.darts.unrolled,
            device=device,
        )
    elif cfg.strategy == "evolutionary":
        from nas.search.evolutionary import EvolutionarySearcher
        searcher = EvolutionarySearcher(
            population_size=cfg.evolutionary.population_size,
            num_generations=cfg.evolutionary.num_generations,
            tournament_size=cfg.evolutionary.tournament_size,
            crossover_rate=cfg.evolutionary.crossover_rate,
            mutation_rate=cfg.evolutionary.mutation_rate,
            elite_count=cfg.evolutionary.elite_count,
            seed=cfg.seed,
            device=device,
        )
    elif cfg.strategy == "bayesian":
        from nas.search.bayesian import BayesianSearcher
        searcher = BayesianSearcher(
            num_iterations=cfg.bayesian.num_iterations,
            initial_random=cfg.bayesian.initial_random,
            acquisition=cfg.bayesian.acquisition,
            kernel=cfg.bayesian.kernel,
            ucb_kappa=cfg.bayesian.ucb_kappa,
            xi=cfg.bayesian.xi,
            seed=cfg.seed,
            device=device,
        )
    else:
        from nas.search.random_search import RandomSearcher
        searcher = RandomSearcher(
            num_samples=cfg.search_epochs * 4,
            seed=cfg.seed,
            device=device,
        )

    result = searcher.search()

    # Save result
    result_path = Path(output) / f"{cfg.strategy}_result.json"
    with open(result_path, "w") as f:
        json.dump({
            "architecture": str(result.architecture),
            "validation_accuracy": result.validation_accuracy,
            "search_time_seconds": result.search_time_seconds,
            "metadata": result.metadata,
        }, f, indent=2)

    click.echo(f"Best architecture saved to {result_path}")
    click.echo(f"Validation accuracy: {result.validation_accuracy:.4f}")
    click.echo(f"Search time: {result.search_time_seconds:.1f}s")


@main.command()
@click.option("--model-path", type=click.Path(exists=True), help="Path to saved model")
@click.option("--output", "-o", default="./results", help="Output directory")
@click.pass_context
def benchmark(ctx: click.Context, model_path: str | None, output: str) -> None:
    """Benchmark an architecture (FLOPs, params, latency)."""
    device = ctx.obj["device"]
    Path(output).mkdir(parents=True, exist_ok=True)

    from nas.spaces.macro import MacroSearchSpace, random_macro_genotype
    from nas.evaluation.benchmark import BenchmarkSuite

    click.echo("Running benchmark suite...")
    suite = BenchmarkSuite(device=device)

    # Demo: benchmark a random architecture
    import random
    geno = random_macro_genotype(random.Random(42))
    model = MacroSearchSpace(geno)
    result = suite.benchmark(model, "random_arch")

    result_path = Path(output) / "benchmark.json"
    with open(result_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)

    click.echo(f"Results saved to {result_path}")
    click.echo(f"Params: {result.params_m:.2f}M | FLOPs: {result.flops_m:.1f}M | "
               f"Latency: {result.latency_mean_ms:.2f}ms")


@main.command()
@click.option("--output", "-o", default="./results/report.html", help="Output HTML file")
@click.pass_context
def report(ctx: click.Context, output: str) -> None:
    """Generate an HTML report from search results."""
    from nas.visualization.report import generate_report

    # Load any existing results
    results_dir = Path(output).parent
    search_results = []
    for p in results_dir.glob("*_result.json"):
        with open(p) as f:
            search_results.append(json.load(f))

    if not search_results:
        click.echo("No search results found. Run 'nas search' first.")
        return

    path = generate_report(search_results, output=output)
    click.echo(f"Report generated: {path}")


if __name__ == "__main__":
    main()
