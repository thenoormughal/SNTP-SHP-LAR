
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import evaluate_partition

edges = pd.read_csv(
    ROOT / "data/processed/signed_edges.csv"
)

partition = pd.read_csv(
    ROOT / "results/signed_leiden_communities.csv"
)

print("Partition columns:", partition.columns.tolist())

label_column = next(
    (
        c for c in [
            "community",
            "community_id",
            "label",
            "cluster",
            "community_label"
        ]
        if c in partition.columns
    ),
    None
)

if label_column is None:
    raise ValueError("Community column not found.")

if "node_id" not in partition.columns:
    raise ValueError("node_id column not found.")

partition = partition.sort_values("node_id")

assert np.array_equal(
    partition["node_id"].to_numpy(),
    np.arange(len(partition))
)

_, labels = np.unique(
    partition[label_column].to_numpy(),
    return_inverse=True
)

n = len(labels)
k = len(np.unique(labels))

u = edges["u"].to_numpy(dtype=int)
v = edges["v"].to_numpy(dtype=int)

wp = edges["positive_weight"].to_numpy(dtype=float)
wn = edges["negative_weight"].to_numpy(dtype=float)

w = wp + wn

def adjacency(weights):
    matrix = coo_matrix(
        (
            np.concatenate([weights, weights]),
            (
                np.concatenate([u, v]),
                np.concatenate([v, u])
            )
        ),
        shape=(n, n)
    ).tocsr()

    matrix.eliminate_zeros()
    return matrix

positive = adjacency(wp)
negative = adjacency(wn)

dp = np.asarray(positive.sum(axis=1)).ravel()
dn = np.asarray(negative.sum(axis=1)).ravel()

degree = dp + dn

mp = wp.sum()
mn = wn.sum()

vp = np.bincount(labels, weights=dp, minlength=k)
vn = np.bincount(labels, weights=dn, minlength=k)

def node_totals(weights):
    return (
        np.bincount(u, weights=weights, minlength=n)
        + np.bincount(v, weights=weights, minlength=n)
    )

same = labels[u] == labels[v]

external = node_totals(w * (~same))

conflict = node_totals(
    wp * (~same) + wn * same
)

beta = np.divide(
    external,
    degree,
    out=np.zeros(n),
    where=degree > 0
)

signed_conflict = np.divide(
    conflict,
    degree,
    out=np.zeros(n),
    where=degree > 0
)

def community_weights(matrix, node):
    start = matrix.indptr[node]
    end = matrix.indptr[node + 1]

    result = {}

    for j, weight in zip(
        matrix.indices[start:end],
        matrix.data[start:end]
    ):
        c = int(labels[j])
        result[c] = result.get(c, 0.0) + weight

    return result

def layer_gain(weights, volumes, d, m, old, new):
    if m == 0:
        return 0.0

    return (
        weights.get(new, 0.0)
        - weights.get(old, 0.0)
        - d * (
            volumes[new] - volumes[old] + d
        ) / (2 * m)
    )

print("=" * 65)
print("SHP-LAR REFINEMENT DIAGNOSTIC")
print("=" * 65)

print(f"Nodes: {n:,}")
print(f"Communities: {k:,}")

initial = evaluate_partition(edges, labels)

print(
    "Initial signed modularity:",
    initial["signed_modularity"]
)

print("Evaluating candidate node movements...")

best_gains = np.zeros(n)

for node in range(n):

    old = int(labels[node])

    p = community_weights(positive, node)
    q = community_weights(negative, node)

    candidates = (set(p) | set(q)) - {old}

    for new in candidates:

        gain = (
            layer_gain(p, vp, dp[node], mp, old, new)
            - layer_gain(q, vn, dn[node], mn, old, new)
        )

        best_gains[node] = max(
            best_gains[node],
            gain
        )

rows = []

for threshold in [0.15, 0.25, 0.35, 0.45, 0.55]:

    for method, scores in [
        ("External Degree", beta),
        ("Signed Conflict", signed_conflict)
    ]:

        selected = scores > threshold

        beneficial = selected & (best_gains > 1e-10)

        rows.append({
            "method": method,
            "threshold": threshold,
            "boundary_nodes": int(selected.sum()),
            "boundary_percentage": float(
                selected.mean() * 100
            ),
            "beneficial_nodes": int(beneficial.sum()),
            "maximum_gain": float(
                best_gains[selected].max()
            ) if selected.any() else 0.0
        })

summary = pd.DataFrame(rows)

print("\nBOUNDARY DETECTION COMPARISON")
print(summary.to_string(index=False))

print(
    "\nTotal nodes with beneficial moves:",
    int((best_gains > 1e-10).sum())
)

print("Maximum available gain:", best_gains.max())

summary.to_csv(
    ROOT / "results/refinement_diagnostic.csv",
    index=False
)

pd.DataFrame({
    "node_id": np.arange(n),
    "community": labels,
    "external_ratio": beta,
    "signed_conflict": signed_conflict,
    "best_available_gain": best_gains
}).to_csv(
    ROOT / "results/node_refinement_diagnostic.csv",
    index=False
)

print("\nDiagnostic completed successfully!")
