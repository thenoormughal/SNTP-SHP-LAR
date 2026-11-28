
from pathlib import Path
import sys
import time
import traceback
import json
import threading

import numpy as np
import pandas as pd
import psutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.classical import (
    build_graph,
    run_louvain,
    run_leiden,
    run_label_propagation,
    run_infomap
)

from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42

print("Loading processed Reddit dataset...")

edges = pd.read_csv(
    DATA / "signed_edges.csv"
)

nodes = pd.read_csv(
    DATA / "nodes.csv"
)

n_nodes = len(nodes)

print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")

graph = build_graph(edges, n_nodes)

algorithms = {
    "Louvain": run_louvain,
    "Leiden": run_leiden,
    "Label Propagation": run_label_propagation,
    "Infomap": run_infomap
}

process = psutil.Process()

results = []
errors = {}

for name, algorithm in algorithms.items():

    print("\n" + "=" * 55)
    print(f"Running {name}...")
    print("=" * 55)

    stop_event = threading.Event()

    memory_before = process.memory_info().rss
    peak_memory = [memory_before]

    def monitor_memory():

        while not stop_event.wait(0.05):

            current = process.memory_info().rss

            peak_memory[0] = max(
                peak_memory[0],
                current
            )

    monitor = threading.Thread(
        target=monitor_memory,
        daemon=True
    )

    monitor.start()
    start = time.perf_counter()

    try:

        labels = algorithm(
            graph,
            seed=SEED
        )

        elapsed = time.perf_counter() - start

        peak_memory[0] = max(
            peak_memory[0],
            process.memory_info().rss
        )

        stop_event.set()
        monitor.join()

        assert len(labels) == n_nodes
        assert np.all(labels >= 0)

        metrics = evaluate_partition(
            edges,
            labels
        )

        metrics["algorithm"] = name
        metrics["seed"] = SEED

        metrics["runtime_seconds"] = elapsed

        metrics["peak_rss_mb"] = (
            peak_memory[0] / 1024**2
        )

        metrics["additional_peak_memory_mb"] = (
            max(0, peak_memory[0] - memory_before)
            / 1024**2
        )

        results.append(metrics)

        safe_name = (
            name.lower().replace(" ", "_")
        )

        pd.DataFrame({
            "node_id": nodes["node_id"],
            "community": labels
        }).to_csv(
            RESULTS / f"{safe_name}_communities.csv",
            index=False
        )

        print(f"\n{name} completed!")

        for key, value in metrics.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

        pd.DataFrame(results).to_csv(
            RESULTS / "baseline_results.csv",
            index=False
        )

    except Exception as error:

        errors[name] = str(error)

        print(f"ERROR in {name}: {error}")

        traceback.print_exc()

    finally:

        stop_event.set()
        monitor.join()

with open(
    RESULTS / "baseline_errors.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(errors, file, indent=4)

if not results:

    raise RuntimeError(
        "All baseline algorithms failed."
    )

df = pd.DataFrame(results)

print("\n" + "=" * 80)
print("FINAL BASELINE COMPARISON")
print("=" * 80)

columns = [
    "algorithm",
    "communities",
    "modularity",
    "signed_modularity",
    "signed_edge_agreement",
    "mean_conductance",
    "runtime_seconds",
    "peak_rss_mb"
]

print(
    df[columns].round(6).to_string(index=False)
)

# Generate research figures

plot_metrics = {
    "modularity": "Unsigned Modularity",
    "signed_modularity": "Signed Modularity",
    "signed_edge_agreement": "Signed Edge Agreement",
    "mean_conductance": "Mean Conductance",
    "runtime_seconds": "Execution Time (seconds)",
    "peak_rss_mb": "Peak Process Memory (MB)",
    "boundary_ambiguity": "Boundary Ambiguity"
}

for metric, title in plot_metrics.items():

    plot_data = df.dropna(subset=[metric])

    if plot_data.empty:
        continue

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        plot_data["algorithm"],
        plot_data[metric],
        color=[
            "#355C7D",
            "#6C5B7B",
            "#C06C84",
            "#2A9D8F"
        ][:len(plot_data)]
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    plt.ylabel(title)
    plt.title(f"Baseline Comparison: {title}")
    plt.xticks(rotation=10)
    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"baseline_{metric}.png",
        dpi=300
    )

    plt.close()

print("\nBaseline experiments finished.")
print(f"Results saved in: {RESULTS}")
print(f"Figures saved in: {FIGURES}")

if errors:

    print("\nFailed algorithms:", errors)
    sys.exit(1)
