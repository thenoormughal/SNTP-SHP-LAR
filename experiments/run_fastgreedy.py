
from pathlib import Path
import sys
import time
import threading

import numpy as np
import pandas as pd
import psutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.classical import build_graph, run_fastgreedy
from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42

print("Loading Reddit dataset...")

edges = pd.read_csv(DATA / "signed_edges.csv")
nodes = pd.read_csv(DATA / "nodes.csv")

n_nodes = len(nodes)

print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")

graph = build_graph(edges, n_nodes)

print("\nRunning FastGreedy baseline...")

process = psutil.Process()
memory_before = process.memory_info().rss
peak_memory = [memory_before]
stop_event = threading.Event()


def monitor_memory():
    while not stop_event.wait(0.05):
        peak_memory[0] = max(
            peak_memory[0],
            process.memory_info().rss
        )


monitor = threading.Thread(
    target=monitor_memory,
    daemon=True
)

monitor.start()
start = time.perf_counter()

try:
    labels = run_fastgreedy(graph, seed=SEED)
    elapsed = time.perf_counter() - start

    peak_memory[0] = max(
        peak_memory[0],
        process.memory_info().rss
    )

finally:
    stop_event.set()
    monitor.join()

assert len(labels) == n_nodes
assert np.all(labels >= 0)

metrics = evaluate_partition(edges, labels)

metrics["algorithm"] = "FastGreedy"
metrics["seed"] = SEED
metrics["runtime_seconds"] = elapsed
metrics["peak_rss_mb"] = peak_memory[0] / 1024**2

metrics["additional_peak_memory_mb"] = (
    max(0, peak_memory[0] - memory_before) / 1024**2
)

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "fastgreedy_communities.csv",
    index=False
)

fastgreedy = pd.DataFrame([metrics])

fastgreedy.to_csv(
    RESULTS / "fastgreedy_results.csv",
    index=False
)

print("\nFASTGREEDY RESULTS")
print("=" * 60)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

# Preserve existing results and create a new comparison.

existing = pd.read_csv(
    RESULTS / "advanced_comparison.csv"
)

existing = existing[
    existing["algorithm"] != "FastGreedy"
]

comparison = pd.concat(
    [existing, fastgreedy],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "extended_final_comparison.csv",
    index=False
)

plot_metrics = {
    "signed_modularity": "Signed Modularity",
    "signed_edge_agreement": "Signed Edge Agreement",
    "modularity": "Unsigned Modularity",
    "runtime_seconds": "Execution Time (seconds)",
    "mean_conductance": "Mean Conductance"
}

for metric, title in plot_metrics.items():

    plot_data = comparison.dropna(
        subset=[metric]
    )

    colors = [
        "#16865C" if "SHP-LAR" in name
        else "#D69E36" if name == "FastGreedy"
        else "#355C7D"
        for name in plot_data["algorithm"]
    ]

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.barh(
        plot_data["algorithm"],
        plot_data[metric],
        color=colors
    )

    if metric == "runtime_seconds":
        ax.set_xscale("log")

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
        fontsize=8
    )

    ax.set_xlabel(title)
    ax.set_title(
        f"Extended Benchmark Comparison: {title}"
    )

    ax.margins(x=0.20)
    ax.invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"extended_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nFastGreedy experiment completed successfully!")
print("Existing experimental results preserved.")
print("Extended comparison and figures generated.")
