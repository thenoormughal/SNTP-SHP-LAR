
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from torch_geometric.nn import GATConv
from scipy.sparse import coo_matrix


class LocalSignedGAT(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.gat1 = GATConv(
            input_dim, 16,
            heads=2,
            edge_dim=2,
            dropout=0.1
        )

        self.gat2 = GATConv(
            32, 32,
            heads=1,
            concat=False,
            edge_dim=2
        )

    def forward(self, x, edge_index, edge_attr):
        x = F.elu(
            self.gat1(x, edge_index, edge_attr)
        )

        return self.gat2(
            x, edge_index, edge_attr
        )


def run_shp_lar(
    edges,
    initial_labels,
    threshold=0.35,
    epochs=30,
    seed=42,
    use_attention=True
):

    torch.manual_seed(seed)
    torch.set_num_threads(4)

    rng = np.random.default_rng(seed)

    _, labels = np.unique(
        initial_labels,
        return_inverse=True
    )

    labels = labels.copy()
    original = labels.copy()

    n = len(labels)
    k = int(labels.max()) + 1

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    wp = edges["positive_weight"].to_numpy(
        dtype=float
    )

    wn = edges["negative_weight"].to_numpy(
        dtype=float
    )

    w = wp + wn

    def adjacency(weights):
        return coo_matrix(
            (
                np.concatenate([weights, weights]),
                (
                    np.concatenate([u, v]),
                    np.concatenate([v, u])
                )
            ),
            shape=(n, n)
        ).tocsr()

    positive = adjacency(wp)
    negative = adjacency(wn)

    dp = np.asarray(
        positive.sum(axis=1)
    ).ravel()

    dn = np.asarray(
        negative.sum(axis=1)
    ).ravel()

    degree = dp + dn

    mp = wp.sum()
    mn = wn.sum()

    external = labels[u] != labels[v]

    external_degree = (
        np.bincount(
            u[external],
            weights=w[external],
            minlength=n
        )
        + np.bincount(
            v[external],
            weights=w[external],
            minlength=n
        )
    )

    beta = np.divide(
        external_degree,
        degree,
        out=np.zeros(n),
        where=degree > 0
    )

    boundary = np.flatnonzero(
        beta > threshold
    )

    core = np.flatnonzero(
        beta <= threshold
    )

    print(f"Boundary nodes: {len(boundary):,}")
    print(f"Locked core nodes: {len(core):,}")

    if len(boundary) == 0:
        return labels, {
            "boundary_nodes": 0,
            "moved_nodes": 0,
            "loss_history": []
        }

    local_ids = np.full(n, -1, dtype=int)

    local_ids[boundary] = np.arange(
        len(boundary)
    )

    mask = (
        (local_ids[u] >= 0)
        & (local_ids[v] >= 0)
    )

    bu = local_ids[u[mask]]
    bv = local_ids[v[mask]]

    print(
        f"Boundary subgraph edges: {mask.sum():,}"
    )

    loss_history = []
    embeddings = None

    if use_attention and mask.any():

        edge_index = torch.tensor(
            np.stack([
                np.concatenate([bu, bv]),
                np.concatenate([bv, bu])
            ]),
            dtype=torch.long
        )

        local_weights = np.column_stack([
            np.log1p(wp[mask]),
            np.log1p(wn[mask])
        ])

        edge_attr = torch.tensor(
            np.vstack([
                local_weights,
                local_weights
            ]),
            dtype=torch.float32
        )

        features = np.column_stack([
            np.log1p(dp[boundary]),
            np.log1p(dn[boundary]),
            np.log1p(degree[boundary]),
            beta[boundary]
        ])

        features = (
            features - features.mean(axis=0)
        ) / (
            features.std(axis=0) + 1e-8
        )

        features = np.column_stack([
            features,
            rng.normal(
                size=(len(boundary), 12)
            )
        ])

        x = torch.tensor(
            features,
            dtype=torch.float32
        )

        model = LocalSignedGAT(x.shape[1])

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.005,
            weight_decay=1e-4
        )

        a = torch.tensor(bu, dtype=torch.long)
        b = torch.tensor(bv, dtype=torch.long)

        target = torch.tensor(
            wp[mask] / w[mask],
            dtype=torch.float32
        )

        weights = torch.tensor(
            np.log1p(w[mask]),
            dtype=torch.float32
        )

        print("Training localized signed GAT...")

        for epoch in range(1, epochs + 1):

            model.train()
            optimizer.zero_grad()

            z = F.normalize(
                model(x, edge_index, edge_attr),
                dim=1
            )

            logits = (
                z[a] * z[b]
            ).sum(dim=1) * 5.0

            loss = F.binary_cross_entropy_with_logits(
                logits,
                target,
                weight=weights
            )

            loss.backward()
            optimizer.step()

            loss_history.append(
                float(loss.item())
            )

            print(
                f"Epoch {epoch:02d}/{epochs}"
                f" | Loss: {loss.item():.6f}",
                flush=True
            )

        model.eval()

        with torch.no_grad():

            embeddings = F.normalize(
                model(x, edge_index, edge_attr),
                dim=1
            ).numpy()

    # Community volumes for exact modularity gains

    vp = np.bincount(
        labels, weights=dp, minlength=k
    )

    vn = np.bincount(
        labels, weights=dn, minlength=k
    )

    def community_weights(matrix, node):

        start = matrix.indptr[node]
        end = matrix.indptr[node + 1]

        ids = matrix.indices[start:end]
        weights = matrix.data[start:end]

        result = {}

        for j, weight in zip(ids, weights):

            c = int(labels[j])

            result[c] = (
                result.get(c, 0.0) + weight
            )

        return result

    def layer_gain(
        weights, volumes, d, m, old, new
    ):

        if m == 0:
            return 0.0

        internal_gain = (
            weights.get(new, 0.0)
            - weights.get(old, 0.0)
        )

        expected_gain = (
            d * (
                volumes[new]
                - volumes[old]
                + d
            )
        ) / (2 * m)

        return internal_gain - expected_gain

    # Attention-guided ordering and guarded moves

    order = boundary.copy()

    if embeddings is not None:

        centres = np.zeros(
            (k, embeddings.shape[1])
        )

        np.add.at(
            centres,
            labels[boundary],
            embeddings
        )

        centres /= np.maximum(
            np.linalg.norm(
                centres, axis=1,
                keepdims=True
            ),
            1e-8
        )

        confidence = np.sum(
            embeddings
            * centres[labels[boundary]],
            axis=1
        )

        order = boundary[
            np.argsort(confidence)
        ]

    else:
        rng.shuffle(order)

    print("Refining boundary assignments...")

    for sweep in range(5):

        moves = 0

        for node in order:

            old = int(labels[node])

            p = community_weights(
                positive, node
            )

            q = community_weights(
                negative, node
            )

            candidates = set(p) | set(q)
            candidates.discard(old)

            best = old
            best_score = 0.0

            for new in sorted(candidates):

                gain_p = layer_gain(
                    p, vp, dp[node],
                    mp, old, new
                )

                gain_n = layer_gain(
                    q, vn, dn[node],
                    mn, old, new
                )

                gain = gain_p - gain_n

                if gain <= 1e-10:
                    continue

                score = gain

                if embeddings is not None:

                    similarity = float(
                        embeddings[local_ids[node]]
                        @ centres[new]
                    )

                    score *= (
                        1.0 + 0.25 * similarity
                    )

                if score > best_score:
                    best_score = score
                    best = new

            if best != old:

                vp[old] -= dp[node]
                vp[best] += dp[node]

                vn[old] -= dn[node]
                vn[best] += dn[node]

                labels[node] = best
                moves += 1

        print(
            f"Refinement sweep {sweep + 1}"
            f" | Moves: {moves}"
        )

        if moves == 0:
            break

    assert np.array_equal(
        labels[core],
        original[core]
    )

    return labels, {
        "boundary_nodes": int(len(boundary)),
        "core_nodes": int(len(core)),
        "boundary_edges": int(mask.sum()),
        "boundary_percentage": float(
            100 * len(boundary) / n
        ),
        "moved_nodes": int(
            (labels != original).sum()
        ),
        "threshold": threshold,
        "loss_history": loss_history
    }
