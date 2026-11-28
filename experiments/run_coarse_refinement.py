
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import leidenalg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.signed_leiden import build_signed_layers
from proposed.shp_lar import run_shp_lar
from experiments.metrics import evaluate_partition

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42

edges = pd.read_csv(
    ROOT / "data/processed/signed_edges.csv"
)

nodes = pd.read_csv(
    ROOT / "data/processed/nodes.csv"
)

n = len(nodes)

print("=" * 65)
print("SHP-LAR COARSE INITIALIZATION EXPERIMENT")
print("=" * 65)

print(f"Nodes: {n:,}")
print(f"Edges: {len(edges):,}")


def coarse_signed_leiden(iterations):

    positive, negative = build_signed_layers(
        edges, n
    )

    mp = sum(positive.es["weight"])
    mn = sum(negative.es["weight"])

    partitions = []
    layer_weights = []

    if mp > 0:
        partitions.append(
            leidenalg.ModularityVertexPartition(
                positive,
                weights="weight"
            )
        )

        layer_weights.append(mp / (mp + mn))

    if mn > 0:
        partitions.append(
            leidenalg.ModularityVertexPartition(
                negative,
                weights="weight"
            )
        )

        layer_weights.append(-mn / (mp + mn))

    if not partitions:
        return np.arange(n)

    optimiser = leidenalg.Optimiser()
    optimiser.set_rng_seed(SEED)

    optimiser.optimise_partition_multiplex(
        partitions,
        layer_weights=layer_weights,
        n_iterations=iterations
    )

    return np.asarray(
        partitions[0].membership,
        dtype=int
    )


rows = []

# Use identical initialization for both refinements.
for iterations in [1, 2]:

    print("\n" + "=" * 65)
    print(f"INITIALIZATION ITERATIONS: {iterations}")
    print("=" * 65)

    start = time.perf_counter()

    initial = coarse_signed_leiden(iterations)

    initialization_time = (
        time.perf_counter() - start
    )

    initial_metrics = evaluate_partition(
        edges, initial
    )

    initial_q = initial_metrics["signed_modularity"]

    print("Initial signed modularity:", initial_q)

    rows.append({
        **initial_metrics,
        "algorithm": "Coarse Signed Leiden",
        "initialization_iterations": iterations,
        "initial_signed_modularity": initial_q,
        "absolute_improvement": 0.0,
        "moved_nodes": 0,
        "initialization_seconds": initialization_time,
        "refinement_seconds": 0.0,
        "runtime_seconds": initialization_time,
        "seed": SEED
    })

    for use_attention in [False, True]:

        name = (
            "SHP-LAR with Attention"
            if use_attention
            else "SHP-LAR without Attention"
        )

        print("\nRunning:", name)

        start = time.perf_counter()

        refined, details = run_shp_lar(
            edges,
            initial.copy(),
            threshold=0.35,
            epochs=30,
            seed=SEED,
            use_attention=use_attention
        )

        refinement_time = (
            time.perf_counter() - start
        )

        metrics = evaluate_partition(
            edges, refined
        )

        final_q = metrics["signed_modularity"]
        improvement = final_q - initial_q

        assert improvement >= -1e-9, (
            "Signed modularity unexpectedly decreased."
        )

        rows.append({
            **metrics,
            "algorithm": name,
            "initialization_iterations": iterations,
            "initial_signed_modularity": initial_q,
            "absolute_improvement": improvement,
            "moved_nodes": details["moved_nodes"],
            "initialization_seconds": initialization_time,
            "refinement_seconds": refinement_time,
            "runtime_seconds": (
                initialization_time + refinement_time
            ),
            "seed": SEED
        })

        suffix = (
            f"iter{iterations}_"
            f"attention{int(use_attention)}"
        )

        pd.DataFrame({
            "node_id": np.arange(n),
            "community": refined
        }).to_csv(
            RESULTS / f"coarse_{suffix}_communities.csv",
            index=False
        )

        with open(
            RESULTS / f"coarse_{suffix}_details.json",
            "w"
        ) as f:
            json.dump(details, f, indent=4)

        print("Final signed modularity:", final_q)
        print("Absolute improvement:", improvement)
        print("Moved nodes:", details["moved_nodes"])


# Fully converged reference
reference = pd.read_csv(
    RESULTS / "signed_leiden_communities.csv"
).sort_values("node_id")

assert np.array_equal(
    reference["node_id"].to_numpy(),
    np.arange(n)
)

reference_metrics = evaluate_partition(
    edges,
    reference["community"].to_numpy()
)

reference_q = reference_metrics["signed_modularity"]

summary = pd.DataFrame(rows)

summary["converged_reference_modularity"] = reference_q

summary["gap_to_converged_reference"] = (
    summary["signed_modularity"] - reference_q
)

summary.to_csv(
    RESULTS / "coarse_refinement_comparison.csv",
    index=False
)

print("\nFINAL COARSE REFINEMENT COMPARISON")

columns = [
    "algorithm",
    "initialization_iterations",
    "signed_modularity",
    "absolute_improvement",
    "moved_nodes",
    "runtime_seconds"
]

print(summary[columns].to_string(index=False))

print("\nConverged Signed Leiden reference:", reference_q)

# Visualization
plot_data = summary.pivot(
    index="initialization_iterations",
    columns="algorithm",
    values="signed_modularity"
)

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.axhline(
    reference_q,
    linestyle="--",
    label="Converged Signed Leiden"
)

ax.set_title(
    "Coarse Initialization and SHP-LAR Refinement"
)

ax.set_xlabel("Initialization Iterations")
ax.set_ylabel("Signed Modularity")
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURES / "coarse_refinement_comparison.png",
    dpi=300
)

plt.close()

print("\nExperiment completed successfully!")
