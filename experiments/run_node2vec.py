
from pathlib import Path
import sys
import time
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.node2vec_baseline import run_node2vec
from experiments.metrics import evaluate_partition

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
print("NODE2VEC + K-MEANS")
print("=" * 60)

print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")

start = time.perf_counter()

labels = run_node2vec(
    edges,
    n_nodes,
    n_clusters=N_CLUSTERS,
    dimensions=64,
    walk_length=20,
    num_walks=5,
    p=1.0,
    q=2.0,
    seed=SEED
)

elapsed = time.perf_counter() - start

assert len(labels) == n_nodes
assert np.all(labels >= 0)

metrics = evaluate_partition(
    edges, labels
)

metrics.update({
    "algorithm": "Node2Vec + MiniBatch K-Means",
    "seed": SEED,
    "requested_clusters": N_CLUSTERS,
    "embedding_dimensions": 64,
    "walk_length": 20,
    "num_walks": 5,
    "p": 1.0,
    "q": 2.0,
    "runtime_seconds": elapsed
})

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "node2vec_communities.csv",
    index=False
)

with open(
    RESULTS / "node2vec_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

previous = pd.read_csv(
    RESULTS / "spectral_comparison.csv"
)

comparison = pd.concat(
    [previous, pd.DataFrame([metrics])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "node2vec_comparison.csv",
    index=False
)

print("\nNODE2VEC RESULTS")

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
