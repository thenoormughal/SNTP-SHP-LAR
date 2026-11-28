
import numpy as np
from scipy.sparse import coo_matrix
from gensim.models import Word2Vec
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from tqdm import tqdm


def run_node2vec(
    edges,
    n_nodes,
    n_clusters=32,
    dimensions=64,
    walk_length=20,
    num_walks=5,
    p=1.0,
    q=2.0,
    seed=42
):

    rng = np.random.default_rng(seed)

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    weights = (
        edges["positive_weight"]
        + edges["negative_weight"]
    ).to_numpy(dtype=float)

    adjacency = coo_matrix(
        (
            np.concatenate([weights, weights]),
            (
                np.concatenate([u, v]),
                np.concatenate([v, u])
            )
        ),
        shape=(n_nodes, n_nodes)
    ).tocsr()

    adjacency.sort_indices()

    neighbours = []
    probabilities = []

    for node in range(n_nodes):

        start = adjacency.indptr[node]
        end = adjacency.indptr[node + 1]

        ids = adjacency.indices[start:end]
        w = adjacency.data[start:end]

        neighbours.append(ids)

        probabilities.append(
            w / w.sum() if len(w) else w
        )

    def random_walk(start_node):

        walk = [int(start_node)]

        while len(walk) < walk_length:

            current = walk[-1]
            candidates = neighbours[current]

            if len(candidates) == 0:
                break

            probs = probabilities[current]

            if len(walk) > 1:

                previous = walk[-2]

                previous_neighbours = (
                    neighbours[previous]
                )

                connected = np.isin(
                    candidates,
                    previous_neighbours,
                    assume_unique=True
                )

                bias = np.where(
                    connected, 1.0, 1.0 / q
                )

                bias[candidates == previous] = (
                    1.0 / p
                )

                probs = probs * bias
                probs = probs / probs.sum()

            next_node = rng.choice(
                candidates,
                p=probs
            )

            walk.append(int(next_node))

        return [str(node) for node in walk]

    print("Generating biased random walks...")

    walks = []

    for _ in tqdm(
        range(num_walks),
        desc="Walk rounds"
    ):

        for node in rng.permutation(n_nodes):

            walks.append(
                random_walk(node)
            )

    print(f"Total walks: {len(walks):,}")

    print("Training Node2Vec embeddings...")

    model = Word2Vec(
        sentences=walks,
        vector_size=dimensions,
        window=5,
        min_count=1,
        sg=1,
        negative=5,
        workers=1,
        epochs=5,
        seed=seed
    )

    embeddings = np.vstack([
        model.wv[str(node)]
        for node in range(n_nodes)
    ])

    embeddings = normalize(embeddings)

    print("Running MiniBatch K-Means...")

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

    return labels.astype(int)
