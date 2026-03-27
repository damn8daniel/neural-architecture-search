"""Architecture graph rendering using Graphviz (DOT) and Mermaid."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def render_genotype(genotype: Any, filename: str = "architecture",
                    fmt: str = "svg", engine: str = "dot") -> str | None:
    """Render a cell-based Genotype as a DAG using Graphviz.

    Returns the output file path, or None if Graphviz is not installed.
    Also produces a Mermaid markdown string as a fallback.
    """
    mermaid = genotype_to_mermaid(genotype)

    try:
        import graphviz

        for cell_type in ["normal", "reduce"]:
            edges = getattr(genotype, cell_type)
            g = graphviz.Digraph(
                name=f"{cell_type}_cell",
                format=fmt,
                engine=engine,
                graph_attr={"rankdir": "TB", "dpi": "150"},
                node_attr={"shape": "box", "style": "filled,rounded",
                           "fontname": "Helvetica", "fontsize": "11"},
                edge_attr={"fontname": "Helvetica", "fontsize": "9"},
            )

            # Input nodes
            g.node("c_{k-2}", fillcolor="#E8F5E9")
            g.node("c_{k-1}", fillcolor="#E8F5E9")

            # Determine number of intermediate nodes
            num_nodes = len(edges) // 2

            # Intermediate nodes
            for i in range(num_nodes):
                g.node(f"node_{i}", fillcolor="#E3F2FD")

            # Output node
            g.node("output", fillcolor="#FFF3E0")

            # Edges
            node_names = ["c_{k-2}", "c_{k-1}"] + [f"node_{i}" for i in range(num_nodes)]
            for idx in range(0, len(edges), 2):
                node_idx = idx // 2
                for j in range(2):
                    if idx + j < len(edges):
                        op_name, src = edges[idx + j]
                        src_name = node_names[src]
                        dst_name = f"node_{node_idx}"
                        g.edge(src_name, dst_name, label=op_name,
                               color="#1565C0" if "conv" in op_name else "#C62828")

            # Connect intermediate nodes to output
            concat = getattr(genotype, f"{cell_type}_concat")
            for c in concat:
                if c - 2 < num_nodes:
                    g.edge(f"node_{c - 2}", "output", style="dashed", color="#757575")

            out_path = f"{filename}_{cell_type}"
            g.render(out_path, cleanup=True)
            logger.info(f"Saved {cell_type} cell graph to {out_path}.{fmt}")

        return f"{filename}_normal.{fmt}"

    except ImportError:
        logger.warning("Graphviz not installed; returning Mermaid diagram only")
        return None


def genotype_to_mermaid(genotype: Any) -> str:
    """Convert a Genotype to a Mermaid flowchart string."""
    lines = ["```mermaid", "graph TD"]

    for cell_type in ["normal", "reduce"]:
        edges = getattr(genotype, cell_type)
        lines.append(f"  subgraph {cell_type.title()} Cell")
        lines.append(f"    {cell_type}_in0[c_k-2]")
        lines.append(f"    {cell_type}_in1[c_k-1]")

        num_nodes = len(edges) // 2
        for i in range(num_nodes):
            lines.append(f"    {cell_type}_n{i}((node {i}))")

        lines.append(f"    {cell_type}_out[output]")

        node_names = [f"{cell_type}_in0", f"{cell_type}_in1"] + \
                     [f"{cell_type}_n{i}" for i in range(num_nodes)]

        for idx in range(0, len(edges), 2):
            node_idx = idx // 2
            for j in range(2):
                if idx + j < len(edges):
                    op_name, src = edges[idx + j]
                    lines.append(
                        f"    {node_names[src]} -->|{op_name}| {cell_type}_n{node_idx}"
                    )

        concat = getattr(genotype, f"{cell_type}_concat")
        for c in concat:
            if c - 2 < num_nodes:
                lines.append(f"    {cell_type}_n{c-2} -.-> {cell_type}_out")

        lines.append("  end")

    lines.append("```")
    return "\n".join(lines)


def render_macro(genotype: Any, filename: str = "macro_arch",
                 fmt: str = "svg") -> str | None:
    """Render a MacroGenotype as a sequential architecture diagram."""
    from nas.spaces.macro import BLOCK_TYPES

    try:
        import graphviz

        g = graphviz.Digraph(
            format=fmt, engine="dot",
            graph_attr={"rankdir": "TB", "dpi": "150"},
            node_attr={"shape": "record", "style": "filled",
                       "fontname": "Helvetica", "fontsize": "10"},
        )

        colors = {"plain": "#BBDEFB", "residual": "#C8E6C9", "bottleneck": "#FFE0B2"}

        g.node("stem", label="Stem|3x3 Conv", fillcolor="#E0E0E0")
        prev = "stem"

        for i in range(genotype.num_layers):
            bt = BLOCK_TYPES[genotype.block_types[i]]
            ch = genotype.channels[i]
            ds = "stride=2" if genotype.downsample_positions[i] else "stride=1"
            label = f"Layer {i}|{bt}|C={ch}|{ds}"
            color = colors.get(bt, "#E0E0E0")
            g.node(f"layer_{i}", label=label, fillcolor=color)
            g.edge(prev, f"layer_{i}")
            prev = f"layer_{i}"

        g.node("head", label="GAP + FC", fillcolor="#E0E0E0")
        g.edge(prev, "head")

        g.render(filename, cleanup=True)
        return f"{filename}.{fmt}"

    except ImportError:
        logger.warning("Graphviz not installed")
        return None
