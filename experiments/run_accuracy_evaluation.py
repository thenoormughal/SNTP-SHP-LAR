
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)
from sklearn.metrics.cluster import contingency_matrix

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

from baselines.signed_leiden import run_signed_leiden
from proposed.shp_lar import run_shp_lar
from proposed.shp_lar_advanced import run_advanced_shp_lar
from experiments.metrics import evaluate_partition

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def generate_signed_network(
    n_nodes,
    n_communities,
    noise,
    seed
):
    rng = np.random.default_rng(seed)

    truth = np.arange(n_nodes) % n_communities
    rng.shuffle(truth)

    groups = [
        np.flatnonzero(truth == c)
        for c in range(n_communities)
    ]

    pairs = set()

    for u in range(n_nodes):

        own = groups[truth[u]]
        own = own[own != u]

        other = np.flatnonzero(
            truth != truth[u]
        )

        inside = rng.choice(
            own,
            size=min(8, len(own)),
            replace=False
        )

        outside = rng.choice(
            other,
            size=min(4, len(other)),
            replace=False
        )

        for v in np.concatenate(
            [inside, outside]
        ):
            pairs.add(
                (min(u, int(v)), max(u, int(v)))
            )

    pairs = sorted(pairs)

    u = np.array([p[0] for p in pairs])
    v = np.array([p[1] for p in pairs])

    positive = truth[u] == truth[v]

    flips = rng.random(len(u)) < noise

    positive = np.logical_xor(
        positive, flips
    )

    edges = pd.DataFrame({
        "u": u,
        "v": v,
        "positive_weight": positive.astype(int),
        "negative_weight": (~positive).astype(int),
        "total_weight": np.ones(len(u), dtype=int)
    })

    return edges, truth


def clustering_accuracy(truth, predicted):

    matrix = contingency_matrix(
        truth, predicted
    )

    rows, cols = linear_sum_assignment(
        -matrix
    )

    return float(
        matrix[rows, cols].sum() / len(truth)
    )


def extract_labels(output, n_nodes):

    if isinstance(output, tuple):
        output = output[0]

    if isinstance(output, dict):
        output = [
            output[i] for i in range(n_nodes)
        ]

    if hasattr(output, "membership"):
        output = output.membership

    labels = np.asarray(output, dtype=int)

    if labels.shape != (n_nodes,):
        raise ValueError(
            f"Invalid labels shape: {labels.shape}"
        )

    return labels


def evaluate(
    name,
    edges,
    truth,
    labels,
    runtime,
    noise,
    seed,
    n_communities
):

    metrics = evaluate_partition(
        edges, labels
    )

    return {
        "algorithm": name,
        "nodes": len(truth),
        "edges": len(edges),
        "true_communities": n_communities,
        "predicted_communities":
            len(np.unique(labels)),
        "noise": noise,
        "seed": seed,
        "accuracy":
            clustering_accuracy(truth, labels),
        "NMI":
            normalized_mutual_info_score(
                truth, labels
            ),
        "ARI":
            adjusted_rand_score(
                truth, labels
            ),
        "signed_modularity":
            metrics["signed_modularity"],
        "signed_edge_agreement":
            metrics["signed_edge_agreement"],
        "runtime_seconds": runtime
    }


def main():

    rows = []

    # CPU-friendly initial benchmark
    configurations = [
        (1000, 5),
        (5000, 10),
        (10000, 20)
    ]

    noise_levels = [
        0.05, 0.10, 0.20, 0.30
    ]

    seeds = [42, 123, 2026]

    output_file = (
        RESULTS / "accuracy_evaluation.csv"
    )

    print("=" * 65)
    print("GROUND TRUTH ACCURACY EVALUATION")
    print("=" * 65)

    for n_nodes, n_communities in configurations:

        for noise in noise_levels:

            for seed in seeds:

                print(
                    f"\nNodes: {n_nodes:,} | "
                    f"Communities: {n_communities} | "
                    f"Noise: {noise:.0%} | "
                    f"Seed: {seed}",
                    flush=True
                )

                edges, truth = generate_signed_network(
                    n_nodes,
                    n_communities,
                    noise,
                    seed
                )

                graph = build_graph(
                    edges, n_nodes
                )

                algorithms = {
                    "Louvain": lambda:
                        run_louvain(graph, seed=seed),

                    "Leiden": lambda:
                        run_leiden(graph, seed=seed),

                    "Label Propagation": lambda:
                        run_label_propagation(
                            graph, seed=seed
                        ),

                    "Infomap": lambda:
                        run_infomap(graph, seed=seed)
                }

                for name, function in algorithms.items():

                    start = time.perf_counter()

                    labels = extract_labels(
                        function(), n_nodes
                    )

                    elapsed = (
                        time.perf_counter() - start
                    )

                    row = evaluate(
                        name, edges, truth,
                        labels, elapsed,
                        noise, seed, n_communities
                    )

                    rows.append(row)

                    print(
                        f"{name}: "
                        f"Accuracy={row['accuracy']:.4f} | "
                        f"NMI={row['NMI']:.4f} | "
                        f"ARI={row['ARI']:.4f}",
                        flush=True
                    )

                start = time.perf_counter()

                coarse = extract_labels(
                    run_signed_leiden(
                        edges, n_nodes, seed=seed
                    ),
                    n_nodes
                )

                coarse_time = (
                    time.perf_counter() - start
                )

                rows.append(
                    evaluate(
                        "Signed Leiden",
                        edges, truth, coarse,
                        coarse_time,
                        noise, seed, n_communities
                    )
                )

                proposed_algorithms = {
                    "Proposed SHP-LAR": run_shp_lar,
                    "Advanced SHP-LAR":
                        run_advanced_shp_lar
                }

                for name, function in (
                    proposed_algorithms.items()
                ):

                    start = time.perf_counter()

                    output = function(
                        edges,
                        coarse.copy(),
                        threshold=0.35,
                        epochs=30,
                        seed=seed
                    )

                    labels = extract_labels(
                        output, n_nodes
                    )

                    elapsed = (
                        coarse_time
                        + time.perf_counter()
                        - start
                    )

                    row = evaluate(
                        name, edges, truth,
                        labels, elapsed,
                        noise, seed, n_communities
                    )

                    rows.append(row)

                    print(
                        f"{name}: "
                        f"Accuracy={row['accuracy']:.4f} | "
                        f"NMI={row['NMI']:.4f} | "
                        f"ARI={row['ARI']:.4f}",
                        flush=True
                    )

                # Save after every configuration
                pd.DataFrame(rows).to_csv(
                    output_file, index=False
                )

    df = pd.DataFrame(rows)

    summary = df.groupby("algorithm").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        NMI_mean=("NMI", "mean"),
        ARI_mean=("ARI", "mean"),
        signed_modularity_mean=(
            "signed_modularity", "mean"
        ),
        runtime_mean=(
            "runtime_seconds", "mean"
        )
    ).reset_index()

    summary.to_csv(
        RESULTS / "accuracy_summary.csv",
        index=False
    )

    robustness = df.groupby(
        ["algorithm", "noise"]
    )[["accuracy", "NMI", "ARI"]].mean()

    robustness.reset_index().to_csv(
        RESULTS / "noise_robustness.csv",
        index=False
    )

    for metric in ["accuracy", "NMI", "ARI"]:

        values = df.groupby(
            "algorithm"
        )[metric].mean().sort_values()

        colors = [
            "#159b80" if "SHP-LAR" in name
            else "#64748b"
            for name in values.index
        ]

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        bars = ax.barh(
            values.index,
            values.values,
            color=colors
        )

        ax.bar_label(
            bars, fmt="%.4f", padding=4
        )

        ax.set_title(
            f"Ground Truth {metric.upper()} Comparison"
        )

        ax.set_xlabel(metric.upper())
        ax.set_xlim(
            min(0, values.min() - 0.05),
            1.12
        )

        ax.grid(axis="x", alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"{metric}_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    for name, group in df.groupby("algorithm"):

        curve = group.groupby(
            "noise"
        )["accuracy"].mean()

        ax.plot(
            curve.index * 100,
            curve.values * 100,
            marker="o",
            label=name
        )

    ax.set_xlabel("Sign Noise (%)")
    ax.set_ylabel("Clustering Accuracy (%)")
    ax.set_title("Robustness Against Sign Noise")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "noise_robustness.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFINAL ACCURACY COMPARISON")

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nTotal evaluations:", len(df))
    print("Accuracy evaluation completed!")


if __name__ == "__main__":
    main()
