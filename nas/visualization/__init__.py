"""Visualization — architecture graphs, search charts, HTML reports."""

from nas.visualization.architecture import render_genotype, render_macro
from nas.visualization.charts import (
    plot_search_progress, plot_pareto_front, plot_comparison_table,
)
from nas.visualization.report import generate_report

__all__ = [
    "render_genotype", "render_macro",
    "plot_search_progress", "plot_pareto_front", "plot_comparison_table",
    "generate_report",
]
