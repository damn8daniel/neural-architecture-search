"""HTML report generator — combines all results into a single interactive page."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def generate_report(
    search_results: list[dict[str, Any]],
    benchmark_results: list[dict[str, Any]] | None = None,
    search_history: list[dict[str, Any]] | None = None,
    genotype_svg: str | None = None,
    output: str = "results/report.html",
    title: str = "Neural Architecture Search Report",
) -> str:
    """Generate a comprehensive HTML report with embedded charts and tables.

    Returns the output file path.
    """
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    template = _get_template()
    html = template.replace("{{TITLE}}", title)
    html = html.replace("{{SEARCH_RESULTS}}", _render_search_results(search_results))
    html = html.replace("{{BENCHMARK_TABLE}}", _render_benchmark_table(benchmark_results or []))
    html = html.replace("{{SEARCH_CHART_DATA}}", json.dumps(search_history or []))
    html = html.replace("{{ARCHITECTURE_SVG}}", genotype_svg or "")
    html = html.replace("{{PARETO_DATA}}", json.dumps(benchmark_results or []))

    with open(output, "w") as f:
        f.write(html)

    logger.info(f"Report saved to {output}")
    return output


def _render_search_results(results: list[dict[str, Any]]) -> str:
    rows = []
    for i, r in enumerate(results):
        strategy = r.get("metadata", {}).get("strategy", "unknown")
        acc = r.get("validation_accuracy", 0)
        time_s = r.get("search_time_seconds", 0)
        rows.append(f"""
        <tr>
            <td>{i+1}</td>
            <td><strong>{strategy.upper()}</strong></td>
            <td>{acc:.4f}</td>
            <td>{time_s:.1f}s</td>
        </tr>""")
    return "\n".join(rows)


def _render_benchmark_table(results: list[dict[str, Any]]) -> str:
    if not results:
        return "<tr><td colspan='7'>No benchmark results available</td></tr>"
    rows = []
    for r in results:
        rows.append(f"""
        <tr>
            <td>{r.get('name', 'N/A')}</td>
            <td>{r.get('params_M', 0):.2f}M</td>
            <td>{r.get('flops_M', 0):.1f}M</td>
            <td>{r.get('latency_mean_ms', 0):.2f}ms</td>
            <td>{r.get('throughput_sps', 0):.0f}</td>
            <td>{r.get('val_accuracy', 0):.4f}</td>
            <td>{r.get('test_accuracy', 0):.4f}</td>
        </tr>""")
    return "\n".join(rows)


def _get_template() -> str:
    """Return the built-in HTML template."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{TITLE}}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {
            --primary: #1565C0;
            --secondary: #2E7D32;
            --accent: #D32F2F;
            --bg: #FAFAFA;
            --card: #FFFFFF;
            --text: #212121;
            --text-secondary: #757575;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.6;
        }
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        header {
            background: linear-gradient(135deg, var(--primary), #0D47A1);
            color: white;
            padding: 3rem 2rem;
            text-align: center;
        }
        header h1 { font-size: 2.5rem; margin-bottom: 0.5rem; }
        header p { opacity: 0.9; font-size: 1.1rem; }
        .card {
            background: var(--card);
            border-radius: 12px;
            box-shadow: 0 2px 12px rgba(0,0,0,0.08);
            padding: 2rem;
            margin: 1.5rem 0;
        }
        .card h2 {
            color: var(--primary);
            border-bottom: 2px solid #E3F2FD;
            padding-bottom: 0.5rem;
            margin-bottom: 1rem;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }
        th {
            background: var(--primary);
            color: white;
            padding: 12px 16px;
            text-align: center;
            font-weight: 600;
        }
        td {
            padding: 10px 16px;
            text-align: center;
            border-bottom: 1px solid #E0E0E0;
        }
        tr:nth-child(even) { background: #F5F5F5; }
        tr:hover { background: #E3F2FD; }
        .chart-container { margin: 1rem 0; min-height: 400px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
        .badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-darts { background: #E3F2FD; color: var(--primary); }
        .badge-evolutionary { background: #E8F5E9; color: var(--secondary); }
        .badge-bayesian { background: #FFF3E0; color: #E65100; }
        .badge-random { background: #F3E5F5; color: #6A1B9A; }
        footer {
            text-align: center;
            padding: 2rem;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
    <header>
        <h1>{{TITLE}}</h1>
        <p>Automated architecture discovery with DARTS, Evolutionary, Bayesian, and Random search</p>
    </header>

    <div class="container">
        <div class="card">
            <h2>Search Results</h2>
            <table>
                <thead>
                    <tr><th>#</th><th>Strategy</th><th>Val Accuracy</th><th>Search Time</th></tr>
                </thead>
                <tbody>
                    {{SEARCH_RESULTS}}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h2>Architecture Benchmark</h2>
            <table>
                <thead>
                    <tr><th>Name</th><th>Params</th><th>FLOPs</th><th>Latency</th>
                        <th>Throughput</th><th>Val Acc</th><th>Test Acc</th></tr>
                </thead>
                <tbody>
                    {{BENCHMARK_TABLE}}
                </tbody>
            </table>
        </div>

        <div class="grid">
            <div class="card">
                <h2>Search Progress</h2>
                <div id="search-chart" class="chart-container"></div>
            </div>
            <div class="card">
                <h2>Pareto Front</h2>
                <div id="pareto-chart" class="chart-container"></div>
            </div>
        </div>

        <div class="card">
            <h2>Discovered Architecture</h2>
            <div style="text-align:center;">{{ARCHITECTURE_SVG}}</div>
        </div>
    </div>

    <footer>
        Generated by Neural Architecture Search Engine v0.1.0
    </footer>

    <script>
        // Search progress chart
        const historyData = {{SEARCH_CHART_DATA}};
        if (historyData.length > 0) {
            const epochs = historyData.map((h, i) => h.epoch !== undefined ? h.epoch : i);
            const traces = [];

            if (historyData[0].val_acc !== undefined) {
                traces.push({x: epochs, y: historyData.map(h => h.val_acc),
                    mode: 'lines', name: 'Val Accuracy', line: {color: '#1565C0'}});
            }
            if (historyData[0].best_fitness !== undefined) {
                traces.push({x: epochs, y: historyData.map(h => h.best_fitness),
                    mode: 'lines', name: 'Best Fitness', line: {color: '#2E7D32'}});
            }
            if (historyData[0].fitness !== undefined) {
                traces.push({x: epochs, y: historyData.map(h => h.fitness),
                    mode: 'markers', name: 'Fitness', marker: {color: '#FF7043', size: 3}});
            }

            Plotly.newPlot('search-chart', traces, {
                template: 'plotly_white', height: 350,
                xaxis: {title: 'Epoch / Iteration'},
                yaxis: {title: 'Metric'},
            });
        }

        // Pareto front chart
        const paretoData = {{PARETO_DATA}};
        if (paretoData.length > 0) {
            const trace = {
                x: paretoData.map(r => r.flops_M || 0),
                y: paretoData.map(r => r.val_accuracy || 0),
                text: paretoData.map(r => r.name || ''),
                mode: 'markers+text',
                textposition: 'top center',
                marker: {size: 12, color: '#1565C0'},
            };
            Plotly.newPlot('pareto-chart', [trace], {
                template: 'plotly_white', height: 350,
                xaxis: {title: 'FLOPs (M)'},
                yaxis: {title: 'Validation Accuracy'},
            });
        }
    </script>
</body>
</html>"""
