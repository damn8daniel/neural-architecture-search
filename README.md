# Neural Architecture Search Engine

<p align="center">
  <strong>Automated discovery of optimal neural network architectures</strong><br>
  DARTS | Evolutionary | Bayesian Optimization | Random Search
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/NAS-from%20scratch-orange" alt="NAS from scratch">
</p>

---

A production-quality Neural Architecture Search (NAS) system implementing four search strategies from scratch, three search spaces, zero-cost performance predictors, and comprehensive benchmarking -- all without external API keys or NAS-specific libraries.

## Architecture Overview

```
                        +------------------+
                        |    CLI / Config  |
                        +--------+---------+
                                 |
              +------------------+------------------+
              |                  |                  |
    +---------v------+  +--------v--------+  +------v---------+
    |  Search Space  |  | Search Strategy |  |  Predictors    |
    |                |  |                 |  |                |
    | - Cell (DARTS) |  | - DARTS         |  | - SynFlow      |
    | - Macro        |  | - Evolutionary  |  | - NASWOT       |
    | - SuperNet     |  | - Bayesian (GP) |  | - Jacob_cov    |
    +-------+--------+  | - Random        |  | - One-shot     |
            |           +--------+--------+  | - Learning     |
            |                    |           |   curve         |
            +----------+---------+           +--------+-------+
                       |                              |
              +--------v--------+            +--------v--------+
              | Training        |            | Evaluation       |
              |                 |            |                  |
              | - CIFAR-10/100  |            | - FLOPs counter  |
              | - Cutout        |            | - Param counter  |
              | - AutoAugment   |            | - Latency        |
              | - Cosine LR     |            | - Benchmark      |
              +--------+--------+            +--------+---------+
                       |                              |
                       +----------+-------------------+
                                  |
                       +----------v-----------+
                       |   Visualization       |
                       |                       |
                       | - Architecture graphs |
                       | - Search progress     |
                       | - Pareto front        |
                       | - HTML report         |
                       +-----------------------+
```

## Mathematical Formulation

### DARTS -- Differentiable Architecture Search

DARTS relaxes the discrete architecture search into a continuous optimization problem using the **softmax relaxation**:

$$\bar{o}^{(i,j)}(x) = \sum_{o \in \mathcal{O}} \frac{\exp(\alpha_o^{(i,j)})}{\sum_{o' \in \mathcal{O}} \exp(\alpha_{o'}^{(i,j)})} \cdot o(x)$$

The search solves a **bilevel optimization** problem:

$$\min_\alpha \quad \mathcal{L}_{val}(w^*(\alpha), \alpha)$$
$$\text{s.t.} \quad w^*(\alpha) = \arg\min_w \; \mathcal{L}_{train}(w, \alpha)$$

**First-order approximation:**
$$\nabla_\alpha \mathcal{L}_{val}(w - \xi \nabla_w \mathcal{L}_{train}(w, \alpha), \alpha)$$

**Second-order approximation (unrolled):**
$$\nabla_\alpha \mathcal{L}_{val}(w', \alpha) - \xi \; \nabla^2_{\alpha, w} \mathcal{L}_{train}(w, \alpha) \cdot \nabla_{w'} \mathcal{L}_{val}(w', \alpha)$$

where the Hessian-vector product is approximated via finite differences.

### Bayesian Optimization with Gaussian Process

The GP posterior predictive distribution:

$$\mu(x_*) = k_*^T (K + \sigma^2 I)^{-1} y$$
$$\sigma^2(x_*) = k_{**} - k_*^T (K + \sigma^2 I)^{-1} k_*$$

**Acquisition functions:**

| Function | Formula |
|----------|---------|
| Expected Improvement | $\text{EI}(x) = (\mu(x) - f^+ - \xi) \Phi(Z) + \sigma(x) \phi(Z)$ |
| Upper Confidence Bound | $\text{UCB}(x) = \mu(x) + \kappa \sigma(x)$ |
| Probability of Improvement | $\text{PI}(x) = \Phi\left(\frac{\mu(x) - f^+ - \xi}{\sigma(x)}\right)$ |

### Zero-Cost Proxies

| Proxy | Definition | Intuition |
|-------|-----------|-----------|
| **SynFlow** | $S = \sum_\theta \|\theta \odot \frac{\partial R}{\partial \theta}\|$ | Synaptic flow conservation -- measures path connectivity |
| **NASWOT** | $S = \log\det(K_H)$ where $K_H[i,j] = \text{hamming\_sim}(h_i, h_j)$ | Diversity of binary activation patterns across samples |
| **Jacob\_cov** | $S = \log\det(\text{Cov}[J])$ where $J = \partial f / \partial x$ | Expressivity of the input-output Jacobian |

### Evolutionary Search

```
Algorithm: (mu + lambda) Evolution Strategy
1. Initialize population P of size mu
2. For each generation:
   a. Tournament selection: choose parents from P
   b. Crossover: single-point recombination of parent genotypes
   c. Mutation: randomly alter operations, channels, or topology
   d. Evaluate fitness of offspring via zero-cost proxy
   e. Elitism: top-k individuals survive unchanged
3. Return individual with highest fitness
```

## Features

### Search Strategies
- **DARTS** -- Continuous relaxation with real bilevel optimization (first-order and second-order/unrolled)
- **Evolutionary** -- Tournament selection, single-point crossover, point mutation, elitism
- **Bayesian** -- GP surrogate with RBF/Matern kernels, EI/UCB/PI acquisition, hyperparameter optimization via marginal likelihood
- **Random** -- Uniform sampling baseline for calibration

### Search Spaces
- **Cell-based** (NASNet-style) -- Normal + reduction cells, mixed operations on edges, DAG topology
- **Macro** -- End-to-end: layer count, channel widths, block types (plain/residual/bottleneck), downsampling
- **SuperNet** -- Weight-sharing one-shot evaluation with single-path sampling

### Performance Predictors
- **SynFlow** -- Zero-cost, training-free, single forward-backward pass
- **NASWOT** -- ReLU activation diversity, no training needed
- **Jacob\_cov** -- Jacobian covariance expressivity metric
- **One-shot** -- Weight-sharing supernet evaluation
- **Learning curve** -- Power-law extrapolation for early stopping

### Evaluation & Benchmarking
- FLOPs counter via operation-level hook tracing
- Parameter counter (total + trainable)
- Latency profiler with warmup, mean/p50/p95/p99 statistics
- Throughput measurement (samples/sec)

### Visualization
- Architecture DAG rendering via Graphviz + Mermaid fallback
- Interactive Plotly search progress charts
- Pareto front (accuracy vs FLOPs/params/latency)
- Full HTML report with embedded interactive charts

## Installation

```bash
git clone https://github.com/yourusername/neural-architecture-search.git
cd neural-architecture-search
pip install -e ".[dev]"
```

**Requirements:** Python 3.11+, PyTorch 2.0+. No external API keys needed.

## Quick Start

### CLI

```bash
# Run DARTS search
nas search --strategy darts --epochs 50

# Run evolutionary search
nas search --strategy evolutionary --epochs 100

# Benchmark an architecture
nas benchmark

# Generate HTML report
nas report
```

### Python API

```python
from nas.search.darts import DARTSSearcher
from nas.evaluation.benchmark import BenchmarkSuite

# Search
searcher = DARTSSearcher(search_epochs=50, device="cuda")
result = searcher.search(train_loader, val_loader)
print(f"Best genotype: {result.architecture}")

# Benchmark
model = searcher.model.discretize()
suite = BenchmarkSuite(device="cuda")
bench = suite.benchmark(model, name="darts_best")
print(f"{bench.params_m:.2f}M params, {bench.flops_m:.1f}M FLOPs")
```

### Compare Strategies

```bash
python examples/compare_strategies.py
```

This runs all four strategies, benchmarks the results, and generates a full comparison report.

## Configuration

All hyperparameters are configurable via `config.yaml`:

```yaml
search:
  strategy: "darts"
  epochs: 50

darts:
  arch_learning_rate: 3.0e-4
  unrolled: false            # set true for second-order approximation

evolutionary:
  population_size: 50
  tournament_size: 5
  crossover_rate: 0.9
  mutation_rate: 0.1

bayesian:
  acquisition: "ei"          # ei | ucb | pi
  kernel: "rbf"              # rbf | matern
```

## Project Structure

```
neural-architecture-search/
├── nas/
│   ├── search/              # Search strategies
│   │   ├── darts.py         # DARTS with bilevel optimization
│   │   ├── evolutionary.py  # Genetic algorithm NAS
│   │   ├── bayesian.py      # BO with from-scratch GP
│   │   └── random_search.py # Random baseline
│   ├── spaces/              # Search spaces
│   │   ├── operations.py    # All ops: sep_conv, dil_conv, pool, skip, zero
│   │   ├── cell.py          # Cell-based space (NASNet-style)
│   │   ├── macro.py         # Macro space: layers, channels, blocks
│   │   └── supernet.py      # Weight-sharing supernet
│   ├── predictors/          # Performance prediction
│   │   ├── zero_cost.py     # SynFlow, NASWOT, Jacob_cov
│   │   ├── one_shot.py      # One-shot with weight sharing
│   │   └── learning_curve.py# Power-law extrapolation
│   ├── training/            # Training pipeline
│   │   ├── trainer.py       # Full training loop
│   │   ├── dataset.py       # CIFAR-10/100 with augmentations
│   │   └── augmentation.py  # Cutout, AutoAugment
│   ├── evaluation/          # Benchmarking
│   │   ├── flops.py         # Hook-based FLOPs counter
│   │   ├── latency.py       # Latency profiler
│   │   └── benchmark.py     # Full benchmark suite
│   ├── visualization/       # Reporting
│   │   ├── architecture.py  # Graphviz + Mermaid rendering
│   │   ├── charts.py        # Plotly interactive charts
│   │   └── report.py        # HTML report generator
│   ├── config.py            # Configuration management
│   └── cli.py               # Click CLI
├── tests/                   # Comprehensive test suite
├── examples/                # Ready-to-run examples
├── config.yaml              # Default configuration
└── pyproject.toml           # Modern Python packaging
```

## Implementation Highlights

| Component | Detail |
|-----------|--------|
| DARTS bilevel optimization | Real two-loop: arch params updated on val data, weights on train data. Supports both first-order and unrolled second-order with finite-difference Hessian-vector products. |
| Gaussian Process | From scratch: Cholesky-based inference, log marginal likelihood hyperparameter optimization, RBF + Matern-5/2 kernels. |
| Zero-cost proxies | Real implementations -- SynFlow uses path-product scoring, NASWOT computes Hamming kernel log-determinant, Jacob\_cov uses full input-output Jacobian. |
| FLOPs counter | Hooks on Conv2d, Linear, BN, Pool -- analytically computes FLOPs from kernel sizes and tensor shapes, not estimated. |
| Evolutionary search | Proper genetic operators: tournament selection, single-point crossover with variable-length genotypes, structure-aware mutation. |

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
