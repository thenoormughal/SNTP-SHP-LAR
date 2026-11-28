
import random
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from torch_geometric.nn import GATConv
from torch_geometric.utils import negative_sampling

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize


class GraphAttentionEncoder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.gat1 = GATConv(
            input_dim,
            16,
            heads=2,
            concat=True,
            dropout=0.1,
            edge_dim=1
        )

        self.gat2 = GATConv(
            32,
            32,
            heads=1,
            concat=False,
            dropout=0.1,
            edge_dim=1
        )

    def forward(self, x, edge_index, edge_attr):

        x = self.gat1(
            x, edge_index, edge_attr
        )

        x = F.elu(x)

        x = self.gat2(
            x, edge_index, edge_attr
        )

        return x


def run_gat(
    edges,
    n_nodes,
    n_clusters=32,
    epochs=20,
    seed=42
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(4)

    device = torch.device("cpu")

    u = edges["u"].to_numpy(dtype=np.int64)
    v = edges["v"].to_numpy(dtype=np.int64)

    wp = edges["positive_weight"].to_numpy(
        dtype=np.float32
    )

    wn = edges["negative_weight"].to_numpy(
        dtype=np.float32
    )

    w = wp + wn

    # Sparse bidirectional graph

    edge_index = torch.tensor(
        np.stack([
            np.concatenate([u, v]),
            np.concatenate([v, u])
        ]),
        dtype=torch.long
    ).to(device)

    edge_attr = torch.tensor(
        np.log1p(
            np.concatenate([w, w])
        ),
        dtype=torch.float32
    ).reshape(-1, 1).to(device)

    # Structural node features

    degree = (
        np.bincount(u, minlength=n_nodes)
        + np.bincount(v, minlength=n_nodes)
    )

    weighted_degree = (
        np.bincount(
            u, weights=w, minlength=n_nodes
        )
        + np.bincount(
            v, weights=w, minlength=n_nodes
        )
    )

    mean_weight = np.divide(
        weighted_degree,
        degree,
        out=np.zeros(n_nodes),
        where=degree > 0
    )

    features = np.column_stack([
        np.log1p(degree),
        np.log1p(weighted_degree),
        np.log1p(mean_weight)
    ])

    features = (
        features - features.mean(axis=0)
    ) / (
        features.std(axis=0) + 1e-8
    )

    rng = np.random.default_rng(seed)

    random_features = rng.normal(
        size=(n_nodes, 13)
    )

    features = np.column_stack([
        features,
        random_features
    ])

    x = torch.tensor(
        features,
        dtype=torch.float32
    ).to(device)

    model = GraphAttentionEncoder(
        input_dim=x.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005,
        weight_decay=1e-4
    )

    loss_history = []

    print(
        "Training full-graph GAT on CPU...",
        flush=True
    )

    for epoch in range(1, epochs + 1):

        model.train()
        optimizer.zero_grad()

        z = model(
            x,
            edge_index,
            edge_attr
        )

        z = F.normalize(z, dim=1)

        # Sample existing graph edges

        sample_size = min(
            30000,
            edge_index.shape[1]
        )

        selected = torch.randperm(
            edge_index.shape[1]
        )[:sample_size]

        positive_edges = edge_index[:, selected]

        # Sample non-edges for reconstruction

        negative_edges = negative_sampling(
            edge_index,
            num_nodes=n_nodes,
            num_neg_samples=sample_size,
            method="sparse"
        )

        positive_logits = (
            z[positive_edges[0]]
            * z[positive_edges[1]]
        ).sum(dim=1) * 5.0

        negative_logits = (
            z[negative_edges[0]]
            * z[negative_edges[1]]
        ).sum(dim=1) * 5.0

        loss = (
            F.softplus(-positive_logits).mean()
            + F.softplus(negative_logits).mean()
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        optimizer.step()

        loss_history.append(float(loss.item()))

        print(
            f"Epoch {epoch:02d}/{epochs} "
            f"| Loss: {loss.item():.6f}",
            flush=True
        )

    print(
        "Extracting graph embeddings...",
        flush=True
    )

    model.eval()

    with torch.no_grad():

        embeddings = model(
            x,
            edge_index,
            edge_attr
        ).cpu().numpy()

    embeddings = normalize(embeddings)

    print(
        "Running MiniBatch K-Means...",
        flush=True
    )

    clustering = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=2048,
        n_init=10,
        max_iter=100
    )

    labels = clustering.fit_predict(
        embeddings
    )

    return (
        labels.astype(int),
        loss_history
    )
