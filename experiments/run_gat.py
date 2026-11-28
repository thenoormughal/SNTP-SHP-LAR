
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

from baselines.gat_baseline import run_gat
from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 42
N_CLUSTERS = 32
EPOCHS = 20

edges = pd.read_csv(
    DATA / "signed_edges.csv"
)

nodes = pd.read_csv(
    DATA / "nodes.csv"
)

n_nodes = len(nodes)

print("=" * 60)
print("FULL-GRAPH GAT BASELINE")
print("=" * 60)

print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")
print(f"Training epochs: {EPOCHS}")
print("Device: CPU")

start = time.perf_counter()

labels, loss_history = run_gat(
    edges,
    n_nodes,
    n_clusters=N_CLUSTERS,
    epochs=EPOCHS,
    seed=SEED
)

elapsed = time.perf_counter() - start

assert len(labels) == n_nodes
assert np.all(labels >= 0)

metrics = evaluate_partition(
    edges, labels
)

metrics.update({
    "algorithm": "Full-Graph GAT",
    "seed": SEED,
    "requested_clusters": N_CLUSTERS,
    "epochs": EPOCHS,
    "embedding_dimensions": 32,
    "runtime_seconds": elapsed,
    "initial_loss": loss_history[0],
    "final_loss": loss_history[-1],
    "device": "CPU"
})

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "gat_communities.csv",
    index=False
)

with open(
    RESULTS / "gat_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

pd.DataFrame({
    "epoch": range(1, EPOCHS + 1),
    "loss": loss_history
}).to_csv(
    RESULTS / "gat_training_loss.csv",
    index=False
)

previous = pd.read_csv(
    RESULTS / "node2vec_comparison.csv"
)

comparison = pd.concat(
    [previous, pd.DataFrame([metrics])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "gat_comparison.csv",
    index=False
)

# Training loss visualization

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    loss_history,
    marker="o",
    markersize=4
)

plt.xlabel("Training Epoch")
plt.ylabel("Reconstruction Loss")
plt.title("Full-Graph GAT Training Convergence")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURES / "gat_training_loss.png",
    dpi=300
)

plt.close()

print("\nFULL-GRAPH GAT RESULTS")

for key, value in metrics.items():
    print(f"{key}: {value}")

columns = [
    "algorithm",
    "communities",
    "signed_modularity",
    "signed_edge_agreement",
    "runtime_seconds"
]

print("\nUPDATED ALGORITHM COMPARISON")

print(
    comparison[columns]
    .round(6)
    .to_string(index=False)
)

print("\nExperiment completed successfully!")
