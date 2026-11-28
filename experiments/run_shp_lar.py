
from pathlib import Path
import sys
import time
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from proposed.shp_lar import run_shp_lar
from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

edges = pd.read_csv(
    DATA / "signed_edges.csv"
)

nodes = pd.read_csv(
    DATA / "nodes.csv"
)

initial = pd.read_csv(
    RESULTS / "signed_leiden_communities.csv"
)

initial = initial.set_index(
    "node_id"
).loc[nodes["node_id"]]

initial_labels = initial[
    "community"
].to_numpy(dtype=int)

print("=" * 60)
print("PROPOSED SHP-LAR ALGORITHM")
print("=" * 60)

before = evaluate_partition(
    edges, initial_labels
)

start = time.perf_counter()

labels, details = run_shp_lar(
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

assert (
    metrics["signed_modularity"]
    >= before["signed_modularity"] - 1e-9
), "Signed modularity decreased"

with open(
    RESULTS / "signed_leiden_results.json",
    encoding="utf-8"
) as f:
    coarse_results = json.load(f)

total_runtime = (
    coarse_results["runtime_seconds"]
    + elapsed
)

loss_history = details.pop("loss_history")

metrics.update({
    "algorithm": "Proposed SHP-LAR",
    "seed": 42,
    "epochs": 30,
    "runtime_seconds": total_runtime,
    "refinement_seconds": elapsed,
    "initial_signed_modularity":
        before["signed_modularity"],
    "absolute_improvement":
        metrics["signed_modularity"]
        - before["signed_modularity"],
    "relative_improvement_percentage":
        100 * (
            metrics["signed_modularity"]
            - before["signed_modularity"]
        ) / before["signed_modularity"],
    "refinement_details": details
})

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "shp_lar_communities.csv",
    index=False
)

with open(
    RESULTS / "shp_lar_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(metrics, f, indent=4)

pd.DataFrame({
    "epoch": range(1, len(loss_history) + 1),
    "loss": loss_history
}).to_csv(
    RESULTS / "shp_lar_training_loss.csv",
    index=False
)

previous = pd.read_csv(
    RESULTS / "gat_comparison.csv"
)

row = {
    key: value
    for key, value in metrics.items()
    if not isinstance(value, dict)
}

comparison = pd.concat(
    [previous, pd.DataFrame([row])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "final_comparison.csv",
    index=False
)

if loss_history:

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(loss_history) + 1),
        loss_history,
        marker="o",
        markersize=3
    )

    plt.xlabel("Epoch")
    plt.ylabel("Signed Reconstruction Loss")
    plt.title("SHP-LAR Localized GAT Training")
    plt.tight_layout()

    plt.savefig(
        FIGURES / "shp_lar_training_loss.png",
        dpi=300
    )

    plt.close()

print("\nPROPOSED SHP-LAR RESULTS")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nFINAL ALGORITHM COMPARISON")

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

print("\nSHP-LAR completed successfully!")
