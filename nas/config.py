"""Configuration management for NAS experiments."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DARTSConfig:
    arch_learning_rate: float = 3e-4
    arch_weight_decay: float = 1e-3
    weight_learning_rate: float = 0.025
    weight_momentum: float = 0.9
    weight_decay: float = 3e-4
    grad_clip: float = 5.0
    unrolled: bool = False


@dataclass
class EvolutionaryConfig:
    population_size: int = 50
    num_generations: int = 100
    tournament_size: int = 5
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    elite_count: int = 5


@dataclass
class BayesianConfig:
    num_iterations: int = 100
    initial_random: int = 20
    acquisition: str = "ei"
    kernel: str = "rbf"
    ucb_kappa: float = 2.576
    xi: float = 0.01


@dataclass
class SearchSpaceConfig:
    type: str = "cell"
    num_cells: int = 8
    num_nodes: int = 4
    init_channels: int = 16
    stem_multiplier: int = 3
    operations: list[str] = field(default_factory=lambda: [
        "sep_conv_3x3", "sep_conv_5x5", "dil_conv_3x3", "dil_conv_5x5",
        "max_pool_3x3", "avg_pool_3x3", "skip_connect", "none",
    ])


@dataclass
class DatasetConfig:
    name: str = "cifar10"
    root: str = "./data"
    batch_size: int = 64
    num_workers: int = 4
    cutout_length: int = 16
    auto_augment: bool = True


@dataclass
class EvaluationConfig:
    epochs: int = 600
    batch_size: int = 96
    learning_rate: float = 0.025
    momentum: float = 0.9
    weight_decay: float = 3e-4
    drop_path_prob: float = 0.2
    auxiliary_weight: float = 0.4
    grad_clip: float = 5.0
    scheduler: str = "cosine"


@dataclass
class NASConfig:
    """Root configuration for the NAS system."""

    strategy: str = "darts"
    search_epochs: int = 50
    seed: int = 42
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    search_space: SearchSpaceConfig = field(default_factory=SearchSpaceConfig)
    darts: DARTSConfig = field(default_factory=DARTSConfig)
    evolutionary: EvolutionaryConfig = field(default_factory=EvolutionaryConfig)
    bayesian: BayesianConfig = field(default_factory=BayesianConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output_dir: str = "./results"
    log_level: str = "INFO"

    @classmethod
    def from_yaml(cls, path: str | Path) -> NASConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> NASConfig:
        cfg = cls()
        search = raw.get("search", {})
        cfg.strategy = search.get("strategy", cfg.strategy)
        cfg.search_epochs = search.get("epochs", cfg.search_epochs)
        cfg.seed = search.get("seed", cfg.seed)

        ds = raw.get("dataset", {})
        cfg.dataset = DatasetConfig(**{k: v for k, v in ds.items() if hasattr(cfg.dataset, k)})

        ss = raw.get("search_space", {})
        cfg.search_space = SearchSpaceConfig(**{k: v for k, v in ss.items() if hasattr(cfg.search_space, k)})

        for section_name, section_cls in [
            ("darts", DARTSConfig),
            ("evolutionary", EvolutionaryConfig),
            ("bayesian", BayesianConfig),
            ("evaluation", EvaluationConfig),
        ]:
            section_raw = raw.get(section_name, {})
            default = section_cls()
            obj = section_cls(**{k: v for k, v in section_raw.items() if hasattr(default, k)})
            setattr(cfg, section_name, obj)

        viz = raw.get("visualization", {})
        cfg.output_dir = viz.get("output_dir", cfg.output_dir)
        log = raw.get("logging", {})
        cfg.log_level = log.get("level", cfg.log_level)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a plain dict."""
        import dataclasses
        def _asdict(obj: Any) -> Any:
            if dataclasses.is_dataclass(obj):
                return {k: _asdict(v) for k, v in dataclasses.asdict(obj).items()}
            return obj
        return _asdict(self)
