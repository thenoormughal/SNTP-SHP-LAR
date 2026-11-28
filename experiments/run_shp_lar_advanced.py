
from pathlib import Path

import sys
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from proposed.shp_lar_advanced import (
    run_advanced_shp_lar
)

from experiments.metrics import (
    evaluate_partition
)

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

edges = pd.read_csv(
    DATA / "signed_edges.csv"
)

nodes = pd.read_csv(
    DATA / "nodes.csv"
)

initial = pd.read_csv(
    RESULTS / "signed_leiden_communities.csv"
)

initial_labels = (
    initial.set_index("node_id")
    .loc[nodes["node_id"], "community"]
    .to_numpy(dtype=int)
)

before = evaluate_partition(
    edges, initial_labels
)

print("=" * 65)
print("ADVANCED SHP-LAR OPTIMIZATION")
print("=" * 65)

print(f"Nodes: {len(nodes):,}")
print(f"Edges: {len(edges):,}")

print(
    "Initial signed modularity:",
    before["signed_modularity"]
)

start = time.perf_counter()

labels, details = run_advanced_shp_lar(
    edges,
    initial_labels,
    threshold=0.35,
    epochs=30,
    seed=42
)

elapsed = time.perf_counter() - start

metrics = evaluate_partition(
    edges, labels
)

with open(
    RESULTS / "signed_leiden_results.json",
    encoding="utf-8"
) as f:

    coarse = json.load(f)

improvement = (
    metrics["signed_modularity"]
    - before["signed_modularity"]
)

relative = (
    100 * improvement
    / before["signed_modularity"]
    if before["signed_modularity"] != 0
    else None
)

metrics.update({
    "algorithm": "Advanced SHP-LAR",
    "seed": 42,
    "threshold": 0.35,
    "epochs": 30,
    "runtime_seconds":
        coarse["runtime_seconds"] + elapsed,
    "optimization_seconds": elapsed,
    "initial_signed_modularity":
        before["signed_modularity"],
    "absolute_improvement": improvement,
    "relative_improvement_percentage": relative,
    "accepted_merges": details["accepted_merges"],
    "optimization_details": details
})

assert len(labels) == len(nodes)

assert (
    metrics["signed_modularity"]
    >= before["signed_modularity"] - 1e-9
)

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "advanced_shp_lar_communities.csv",
    index=False
)

with open(
    RESULTS / "advanced_shp_lar_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4,
        default=lambda x: x.item()
        if isinstance(x, np.generic)
        else str(x)
    )

pd.DataFrame(
    details["merge_history"],
    columns=[
        "round",
        "candidate_merges",
        "before",
        "after",
        "accepted"
    ]
).to_csv(
    RESULTS / "community_merge_history.csv",
    index=False
)

loss = details["refinement_details"].get(
    "loss_history", []
)

pd.DataFrame({
    "epoch": range(1, len(loss) + 1),
    "loss": loss
}).to_csv(
    RESULTS / "advanced_shp_lar_training_loss.csv",
    index=False
)

previous = pd.read_csv(
    RESULTS / "final_comparison.csv"
)

row = {
    key: value
    for key, value in metrics.items()
    if not isinstance(value, (dict, list))
}

comparison = pd.concat(
    [previous, pd.DataFrame([row])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "advanced_comparison.csv",
    index=False
)

# Publication-quality comparison graph

plt.figure(figsize=(12, 7))

names = comparison["algorithm"]
values = comparison["signed_modularity"]

colors = [
    "#159b80" if name == "Advanced SHP-LAR"
    else "#64748b"
    for name in names
]

bars = plt.barh(
    names,
    values,
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.4f",
    padding=4,
    fontsize=9
)

plt.xlabel("Signed Modularity")
plt.title("Signed Community Detection Performance")
plt.xlim(
    min(0, float(values.min()) - 0.05),
    max(0.55, float(values.max()) + 0.08)
)

plt.grid(axis="x", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "advanced_modularity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

if loss:

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(loss) + 1),
        loss,
        marker="o",
        markersize=3,
        color="#159b80"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Signed Reconstruction Loss")
    plt.title("Advanced SHP-LAR Training")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "advanced_shp_lar_training.png",
        dpi=300
    )

    plt.close()

print("\nADVANCED SHP-LAR RESULTS")

for key, value in metrics.items():

    if not isinstance(value, dict):
        print(f"{key}: {value}")

print("\nFINAL COMPARISON")

columns = [
    "algorithm",
    "communities",
    "signed_modularity",
    "signed_edge_agreement",
    "runtime_seconds"
]

print(
    comparison[columns]
    .round(6)
    .to_string(index=False)
)

print("\nAccepted community merges:",
      details["accepted_merges"])

print(
    "Relative modularity improvement:",
    relative
)

print("\nAdvanced experiment completed!")
