
from pathlib import Path
import sys
import time
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.signed_spectral import (
    run_signed_spectral
)

from experiments.metrics import (
    evaluate_partition
)

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SEED = 42
N_CLUSTERS = 32

edges = pd.read_csv(
    DATA / "signed_edges.csv"
)

nodes = pd.read_csv(
    DATA / "nodes.csv"
)

n_nodes = len(nodes)

print("=" * 60)
print("SIGNED SPECTRAL CLUSTERING")
print("=" * 60)

print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")
print(f"Requested clusters: {N_CLUSTERS}")

start = time.perf_counter()

labels = run_signed_spectral(
    edges,
    n_nodes,
    n_clusters=N_CLUSTERS,
    seed=SEED
)

elapsed = time.perf_counter() - start

assert len(labels) == n_nodes
assert np.all(labels >= 0)

metrics = evaluate_partition(
    edges,
    labels
)

metrics["algorithm"] = (
    "Signed Spectral Clustering"
)

metrics["seed"] = SEED
metrics["requested_clusters"] = N_CLUSTERS
metrics["runtime_seconds"] = elapsed

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "signed_spectral_communities.csv",
    index=False
)

with open(
    RESULTS / "signed_spectral_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

previous = pd.read_csv(
    RESULTS / "signed_comparison.csv"
)

comparison = pd.concat(
    [previous, pd.DataFrame([metrics])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "spectral_comparison.csv",
    index=False
)

print("\nSIGNED SPECTRAL RESULTS")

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
