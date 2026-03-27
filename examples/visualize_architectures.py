#!/usr/bin/env python3
"""Example: Visualize discovered architectures.

Usage:
    python examples/visualize_architectures.py
"""

import logging
from pathlib import Path

import torch

from nas.spaces.cell import CellSearchSpace
from nas.spaces.macro import random_macro_genotype
from nas.visualization.architecture import render_genotype, render_macro, genotype_to_mermaid
from nas.evaluation.flops import count_flops, count_parameters
from nas.evaluation.latency import measure_latency
from nas.spaces.macro import MacroSearchSpace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main():
    output_dir = Path("./results/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cell-based architecture
    print("Generating cell-based architecture visualization...")
    model = CellSearchSpace(num_cells=4, num_nodes=3, init_channels=8)
    x = torch.randn(1, 3, 32, 32)
    model(x)  # forward pass to initialize
    genotype = model.genotype()
    print(f"Genotype: {genotype}")

    # Render graph
    render_genotype(genotype, filename=str(output_dir / "cell_arch"))

    # Mermaid output
    mermaid = genotype_to_mermaid(genotype)
    print(f"\nMermaid diagram:\n{mermaid}")
    with open(output_dir / "cell_arch.md", "w") as f:
        f.write(mermaid)

    # 2. Macro architecture
    print("\nGenerating macro architecture visualization...")
    import random
    geno = random_macro_genotype(random.Random(42))
    render_macro(geno, filename=str(output_dir / "macro_arch"))

    # 3. Benchmark stats
    macro_model = MacroSearchSpace(geno, num_classes=10)
    flops = count_flops(macro_model)
    params = count_parameters(macro_model)
    latency = measure_latency(macro_model)

    print(f"\nMacro architecture stats:")
    print(f"  Parameters: {params['total_m']:.2f}M ({params['trainable_params']:,} trainable)")
    print(f"  FLOPs: {flops['total_mflops']:.1f}M")
    print(f"  Latency: {latency['mean_ms']:.2f}ms (p95={latency['p95_ms']:.2f}ms)")
    print(f"  Throughput: {latency['throughput_samples_per_sec']:.0f} samples/s")

    print(f"\nVisualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()
