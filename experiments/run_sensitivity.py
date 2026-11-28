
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

# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

SEED = 42
THRESHOLDS = [0.15, 0.25, 0.35, 0.45, 0.55]
EPOCHS = 30
INITIALIZATION_ITERATIONS = 2

np.random.seed(SEED)

# ============================================================
# LOAD DATASET
# ============================================================

edges = pd.read_csv(
    ROOT / "data/processed/signed_edges.csv"
)

nodes = pd.read_csv(
    ROOT / "data/processed/nodes.csv"
)

n = len(nodes)

assert np.array_equal(
    nodes["node_id"].to_numpy(),
    np.arange(n)
), "Unexpected node ordering."

print("=" * 70)
print("SHP-LAR PARAMETER SENSITIVITY ANALYSIS")
print("=" * 70)

print(f"Nodes: {n:,}")
print(f"Edges: {len(edges):,}")
print(f"Seed: {SEED}")
print(f"Epochs: {EPOCHS}")
print(f"Thresholds: {THRESHOLDS}")
print(f"Total experiments: {len(THRESHOLDS) * 2}")

# ============================================================
# COARSE SIGNED LEIDEN INITIALIZATION
# ============================================================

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

        layer_weights.append(
            mp / (mp + mn)
        )

    if mn > 0:

        partitions.append(
            leidenalg.ModularityVertexPartition(
                negative,
                weights="weight"
            )
        )

        layer_weights.append(
            -mn / (mp + mn)
        )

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

# ============================================================
# INITIAL PARTITION
# ============================================================

print("\nGenerating coarse initialization...")

start = time.perf_counter()

initial = coarse_signed_leiden(
    INITIALIZATION_ITERATIONS
)

initialization_time = (
    time.perf_counter() - start
)

initial_metrics = evaluate_partition(
    edges,
    initial
)

initial_q = initial_metrics["signed_modularity"]

print("Initial signed modularity:", initial_q)
print("Initialization time:", initialization_time)

# ============================================================
# CONVERGED SIGNED LEIDEN REFERENCE
# ============================================================

reference = pd.read_csv(
    RESULTS / "signed_leiden_communities.csv"
).sort_values("node_id")

assert np.array_equal(
    reference["node_id"].to_numpy(),
    np.arange(n)
), "Reference partition does not match dataset."

reference_metrics = evaluate_partition(
    edges,
    reference["community"].to_numpy()
)

reference_q = reference_metrics["signed_modularity"]

print("Converged reference modularity:", reference_q)

# ============================================================
# SENSITIVITY EXPERIMENTS
# ============================================================

rows = []
experiment_number = 0
total_experiments = len(THRESHOLDS) * 2

for threshold in THRESHOLDS:

    for use_attention in [False, True]:

        experiment_number += 1

        name = (
            "SHP-LAR with Attention"
            if use_attention
            else "SHP-LAR without Attention"
        )

        print("\n" + "=" * 70)

        print(
            f"EXPERIMENT {experiment_number}"
            f"/{total_experiments}"
        )

        print("Algorithm:", name)
        print("Boundary threshold:", threshold)
        print("Attention enabled:", use_attention)
        print("=" * 70)

        start = time.perf_counter()

        refined, details = run_shp_lar(
            edges,
            initial.copy(),
            threshold=threshold,
            epochs=EPOCHS,
            seed=SEED,
            use_attention=use_attention
        )

        refinement_time = (
            time.perf_counter() - start
        )

        metrics = evaluate_partition(
            edges,
            refined
        )

        final_q = metrics["signed_modularity"]

        improvement = final_q - initial_q

        assert improvement >= -1e-9, (
            "Signed modularity unexpectedly decreased."
        )

        relative_improvement = (
            improvement / initial_q * 100
            if initial_q != 0
            else np.nan
        )

        retained_percentage = (
            final_q / reference_q * 100
            if reference_q != 0
            else np.nan
        )

        rows.append({

            **metrics,

            "algorithm": name,

            "threshold": threshold,

            "use_attention": use_attention,

            "epochs": EPOCHS,

            "seed": SEED,

            "initialization_iterations":
                INITIALIZATION_ITERATIONS,

            "initial_signed_modularity":
                initial_q,

            "absolute_improvement":
                improvement,

            "relative_improvement_percentage":
                relative_improvement,

            "reference_modularity":
                reference_q,

            "gap_to_converged_reference":
                final_q - reference_q,

            "modularity_retained_percentage":
                retained_percentage,

            "moved_nodes":
                details["moved_nodes"],

            "initial_boundary_nodes":
                details.get("boundary_nodes", np.nan),

            "initial_boundary_percentage":
                details.get(
                    "boundary_percentage", np.nan
                ),

            "initialization_seconds":
                initialization_time,

            "refinement_seconds":
                refinement_time,

            "runtime_seconds":
                initialization_time + refinement_time

        })

        # Save progress after every experiment.

        pd.DataFrame(rows).to_csv(
            RESULTS / "sensitivity_results.csv",
            index=False
        )

        print("\nEXPERIMENT RESULTS")

        print(
            "Signed modularity:",
            round(final_q, 8)
        )

        print(
            "Absolute improvement:",
            round(improvement, 8)
        )

        print(
            "Relative improvement (%):",
            round(relative_improvement, 6)
        )

        print(
            "Modularity retained (%):",
            round(retained_percentage, 6)
        )

        print(
            "Moved nodes:",
            details["moved_nodes"]
        )

        print(
            "Refinement time:",
            round(refinement_time, 4)
        )

        print("Progress saved successfully.")

# ============================================================
# FINAL RESULTS
# ============================================================

summary = pd.DataFrame(rows)

summary.to_csv(
    RESULTS / "sensitivity_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL SENSITIVITY COMPARISON")
print("=" * 70)

columns = [
    "algorithm",
    "threshold",
    "signed_modularity",
    "absolute_improvement",
    "moved_nodes",
    "runtime_seconds"
]

print(
    summary[columns].to_string(index=False)
)

# ============================================================
# BEST CONFIGURATION ANALYSIS
# ============================================================

best_modularity = summary.sort_values(
    ["signed_modularity", "runtime_seconds"],
    ascending=[False, True]
).iloc[0]

fastest_configuration = summary.loc[
    summary["runtime_seconds"].idxmin()
]

attention_results = summary[
    summary["use_attention"] == True
]

best_attention = attention_results.sort_values(
    ["signed_modularity", "runtime_seconds"],
    ascending=[False, True]
).iloc[0]

print("\nBEST MODULARITY CONFIGURATION")

print("Algorithm:", best_modularity["algorithm"])
print("Threshold:", best_modularity["threshold"])

print(
    "Signed modularity:",
    best_modularity["signed_modularity"]
)

print(
    "Runtime:",
    best_modularity["runtime_seconds"]
)

print("\nFASTEST CONFIGURATION")

print(
    "Algorithm:",
    fastest_configuration["algorithm"]
)

print(
    "Threshold:",
    fastest_configuration["threshold"]
)

print(
    "Runtime:",
    fastest_configuration["runtime_seconds"]
)

print("\nBEST ATTENTION CONFIGURATION")

print(
    "Threshold:",
    best_attention["threshold"]
)

print(
    "Signed modularity:",
    best_attention["signed_modularity"]
)

best_configurations = {
    "best_modularity": json.loads(
        best_modularity.to_json()
    ),
    "fastest_configuration": json.loads(
        fastest_configuration.to_json()
    ),
    "best_attention_configuration": json.loads(
        best_attention.to_json()
    )
}

with open(
    RESULTS / "sensitivity_best_configurations.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        best_configurations,
        f,
        indent=4
    )

# ============================================================
# ATTENTION ABLATION COMPARISON
# ============================================================

attention_comparison = summary.pivot(
    index="threshold",
    columns="use_attention",
    values=[
        "signed_modularity",
        "runtime_seconds",
        "moved_nodes"
    ]
)

attention_comparison.columns = [
    f"{metric}_{'attention' if enabled else 'no_attention'}"
    for metric, enabled in attention_comparison.columns
]

attention_comparison[
    "attention_modularity_difference"
] = (
    attention_comparison["signed_modularity_attention"]
    - attention_comparison["signed_modularity_no_attention"]
)

attention_comparison[
    "attention_runtime_overhead"
] = (
    attention_comparison["runtime_seconds_attention"]
    - attention_comparison["runtime_seconds_no_attention"]
)

attention_comparison.to_csv(
    RESULTS / "sensitivity_attention_comparison.csv"
)

# ============================================================
# INDIVIDUAL VISUALIZATIONS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

colors = {
    "SHP-LAR with Attention": "#2563EB",
    "SHP-LAR without Attention": "#F59E0B"
}

plot_metrics = {
    "signed_modularity":
        "Signed Modularity",

    "runtime_seconds":
        "Execution Time (Seconds)",

    "moved_nodes":
        "Node Movements",

    "boundary_percentage":
        "Final Boundary Nodes (%)",

    "signed_edge_agreement":
        "Signed Edge Agreement",

    "boundary_ambiguity":
        "Boundary Ambiguity",

    "absolute_improvement":
        "Signed Modularity Improvement",

    "modularity_retained_percentage":
        "Reference Modularity Retained (%)"
}

for metric, title in plot_metrics.items():

    if metric not in summary.columns:
        continue

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for name, group in summary.groupby("algorithm"):

        group = group.sort_values("threshold")

        ax.plot(
            group["threshold"],
            group[metric],
            marker="o",
            markersize=7,
            linewidth=2.5,
            color=colors[name],
            label=name
        )

    if metric == "signed_modularity":

        ax.axhline(
            reference_q,
            color="#16A34A",
            linestyle="--",
            linewidth=1.8,
            label="Converged Signed Leiden"
        )

        ax.axhline(
            initial_q,
            color="#64748B",
            linestyle=":",
            linewidth=1.8,
            label="Coarse Initialization"
        )

    ax.set_title(
        f"Threshold Sensitivity: {title}",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Boundary Threshold",
        fontsize=12
    )

    ax.set_ylabel(
        title,
        fontsize=12
    )

    ax.set_xticks(THRESHOLDS)

    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"sensitivity_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ============================================================
# COMBINED SENSITIVITY DASHBOARD
# ============================================================

dashboard_metrics = [
    ("signed_modularity", "Signed Modularity"),
    ("runtime_seconds", "Execution Time (Seconds)"),
    ("moved_nodes", "Node Movements"),
    ("boundary_percentage", "Final Boundary Nodes (%)"),
    ("signed_edge_agreement", "Signed Edge Agreement"),
    ("boundary_ambiguity", "Boundary Ambiguity")
]

fig, axes = plt.subplots(
    2,
    3,
    figsize=(20, 11)
)

for ax, (metric, title) in zip(
    axes.flat,
    dashboard_metrics
):

    if metric not in summary.columns:

        ax.set_visible(False)
        continue

    for name, group in summary.groupby("algorithm"):

        group = group.sort_values("threshold")

        ax.plot(
            group["threshold"],
            group[metric],
            marker="o",
            linewidth=2.2,
            color=colors[name],
            label=name
        )

    if metric == "signed_modularity":

        ax.axhline(
            reference_q,
            color="#16A34A",
            linestyle="--",
            label="Converged Reference"
        )

        ax.axhline(
            initial_q,
            color="#64748B",
            linestyle=":",
            label="Coarse Initialization"
        )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Boundary Threshold")
    ax.set_xticks(THRESHOLDS)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

fig.suptitle(
    "SHP-LAR | Parameter Sensitivity Analysis",
    fontsize=23,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig.savefig(
    FIGURES / "sensitivity_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("SENSITIVITY ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("Total experiments:", len(summary))
print("Results saved in:", RESULTS)
print("Figures saved in:", FIGURES)

print("\nGenerated result files:")

print("1. sensitivity_results.csv")
print("2. sensitivity_best_configurations.json")
print("3. sensitivity_attention_comparison.csv")

print("\nCombined dashboard:")
print("sensitivity_dashboard.png")

print("\nAll sensitivity experiments completed!")
