
from pathlib import Path
import sys
import time
import gc

import numpy as np
import pandas as pd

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
    run_infomap,
    run_fastgreedy
)

from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42

edges = pd.read_csv(DATA / "signed_edges.csv")
nodes = pd.read_csv(DATA / "nodes.csv")

n_nodes = len(nodes)

sizes = sorted(set(
    size for size in
    [1000, 5000, 10000, 25000, 50000, n_nodes]
    if size <= n_nodes
))

algorithms = {
    "Louvain": run_louvain,
    "Leiden": run_leiden,
    "Label Propagation": run_label_propagation,
    "Infomap": run_infomap,
    "FastGreedy": run_fastgreedy
}

rng = np.random.default_rng(SEED)
node_order = rng.permutation(n_nodes)

records = []

print("=" * 70)
print("NETWORK SIZE SCALABILITY BENCHMARK")
print("=" * 70)

for size in sizes:

    selected = np.sort(node_order[:size])

    mapping = np.full(
        n_nodes,
        -1,
        dtype=np.int64
    )

    mapping[selected] = np.arange(size)

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    mask = (
        (mapping[u] >= 0)
        & (mapping[v] >= 0)
    )

    subset = edges.loc[mask].copy()

    subset["u"] = mapping[
        subset["u"].to_numpy(dtype=int)
    ]

    subset["v"] = mapping[
        subset["v"].to_numpy(dtype=int)
    ]

    subset = subset.reset_index(drop=True)

    if subset.empty:
        print(f"Skipping empty graph: {size}")
        continue

    graph = build_graph(subset, size)

    print("\n" + "=" * 60)
    print(f"Network size: {size:,} nodes")
    print(f"Edges: {len(subset):,}")
    print("=" * 60)

    for name, algorithm in algorithms.items():

        gc.collect()

        print(f"Running {name}...", flush=True)

        start = time.perf_counter()

        labels = algorithm(
            graph,
            seed=SEED
        )

        elapsed = time.perf_counter() - start

        assert len(labels) == size
        assert np.all(labels >= 0)

        metrics = evaluate_partition(
            subset,
            labels
        )

        metrics.update({
            "algorithm": name,
            "network_size": size,
            "edge_count": len(subset),
            "runtime_seconds": elapsed,
            "seed": SEED
        })

        records.append(metrics)

        pd.DataFrame(records).to_csv(
            RESULTS / "scalability_results.csv",
            index=False
        )

        print(
            f"Runtime: {elapsed:.4f}s | "
            f"Signed modularity: "
            f"{metrics['signed_modularity']:.6f}"
        )

    del graph
    del subset
    gc.collect()

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No scalability results generated.")

df.to_csv(
    RESULTS / "scalability_results.csv",
    index=False
)

plot_metrics = {
    "runtime_seconds": "Execution Time (seconds)",
    "signed_modularity": "Signed Modularity",
    "signed_edge_agreement": "Signed Edge Agreement",
    "communities": "Detected Communities"
}

for metric, ylabel in plot_metrics.items():

    fig, ax = plt.subplots(figsize=(10, 6))

    for name in algorithms:

        part = df[
            df["algorithm"] == name
        ].sort_values("network_size")

        ax.plot(
            part["network_size"],
            part[metric],
            marker="o",
            linewidth=2,
            label=name
        )

    ax.set_xscale("log")

    if metric == "runtime_seconds":
        ax.set_yscale("log")

    ax.set_xlabel("Network Size (Nodes)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Network Scalability: {ylabel}")

    ax.grid(
        True,
        which="both",
        alpha=0.25
    )

    ax.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"scalability_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\n" + "=" * 70)
print("SCALABILITY EXPERIMENT COMPLETED")
print("=" * 70)

print(
    df[
        [
            "algorithm",
            "network_size",
            "edge_count",
            "runtime_seconds",
            "signed_modularity"
        ]
    ].round(6).to_string(index=False)
)

print(f"\nTotal experiments: {len(df)}")
print("Results and figures saved successfully.")
