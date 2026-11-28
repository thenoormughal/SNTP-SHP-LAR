from pathlib import Path
import sys
import time
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.signed_leiden import run_signed_leiden
from experiments.metrics import evaluate_partition

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

edges = pd.read_csv(DATA / "signed_edges.csv")
nodes = pd.read_csv(DATA / "nodes.csv")

n_nodes = len(nodes)

print("Running Signed Leiden...")
print(f"Nodes: {n_nodes:,}")
print(f"Edges: {len(edges):,}")

start = time.perf_counter()

labels = run_signed_leiden(
    edges,
    n_nodes,
    seed=42
)

elapsed = time.perf_counter() - start

assert len(labels) == n_nodes
assert np.all(labels >= 0)

metrics = evaluate_partition(edges, labels)

metrics["algorithm"] = "Signed Leiden"
metrics["seed"] = 42
metrics["runtime_seconds"] = elapsed

pd.DataFrame({
    "node_id": nodes["node_id"],
    "community": labels
}).to_csv(
    RESULTS / "signed_leiden_communities.csv",
    index=False
)

with open(
    RESULTS / "signed_leiden_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

baseline = pd.read_csv(
    RESULTS / "baseline_results.csv"
)

comparison = pd.concat(
    [baseline, pd.DataFrame([metrics])],
    ignore_index=True
)

comparison.to_csv(
    RESULTS / "signed_comparison.csv",
    index=False
)

print("\nSIGNED LEIDEN RESULTS")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nCOMPARISON")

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

best_baseline = baseline[
    "signed_modularity"
].max()

improvement = (
    metrics["signed_modularity"]
    - best_baseline
)

print(
    f"\nSigned modularity difference: "
    f"{improvement:.6f}"
)

if best_baseline > 0:

    print(
        f"Relative improvement: "
        f"{100 * improvement / best_baseline:.2f}%"
    )

print("\nExperiment completed successfully!")