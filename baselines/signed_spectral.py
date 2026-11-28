
import numpy as np

from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


def run_signed_spectral(
    edges,
    n_nodes,
    n_clusters=32,
    seed=42
):

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    wp = edges["positive_weight"].to_numpy(
        dtype=float
    )

    wn = edges["negative_weight"].to_numpy(
        dtype=float
    )

    signed_weights = wp - wn
    total_weights = wp + wn

    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])

    values = np.concatenate([
        signed_weights,
        signed_weights
    ])

    adjacency = coo_matrix(
        (values, (rows, cols)),
        shape=(n_nodes, n_nodes)
    ).tocsr()

    adjacency.eliminate_zeros()

    # Signed degree preserves both interaction types

    degree = (
        np.bincount(
            u,
            weights=total_weights,
            minlength=n_nodes
        )
        +
        np.bincount(
            v,
            weights=total_weights,
            minlength=n_nodes
        )
    )

    inverse_degree = np.zeros(n_nodes)

    valid = degree > 0

    inverse_degree[valid] = (
        1.0 / np.sqrt(degree[valid])
    )

    D = diags(inverse_degree)

    # Normalized signed Laplacian

    laplacian = (
        eye(n_nodes, format="csr")
        - D @ adjacency @ D
    )

    print(
        "Computing signed spectral embeddings...",
        flush=True
    )

    rng = np.random.default_rng(seed)

    _, embedding = eigsh(
        laplacian,
        k=n_clusters,
        which="SA",
        tol=1e-3,
        maxiter=3000,
        v0=rng.normal(size=n_nodes)
    )

    embedding = normalize(embedding)

    print(
        "Running K-Means clustering...",
        flush=True
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=10,
        max_iter=300
    )

    labels = model.fit_predict(embedding)

    return labels.astype(int)
