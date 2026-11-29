
import numpy as np
import igraph as ig
import leidenalg
from infomap import Infomap


def build_graph(edges, n_nodes):

    graph = ig.Graph(
        n=n_nodes,
        edges=list(zip(
            edges["u"].astype(int),
            edges["v"].astype(int)
        )),
        directed=False
    )

    graph.es["weight"] = (
        edges["positive_weight"]
        + edges["negative_weight"]
    ).astype(float).tolist()

    return graph


def run_louvain(graph, seed=42):

    import random

    ig.set_random_number_generator(
        random.Random(seed)
    )

    partition = graph.community_multilevel(
        weights="weight"
    )

    return np.asarray(
        partition.membership,
        dtype=int
    )


def run_leiden(graph, seed=42):

    partition = leidenalg.find_partition(
        graph,
        leidenalg.ModularityVertexPartition,
        weights="weight",
        n_iterations=-1,
        seed=seed
    )

    return np.asarray(
        partition.membership,
        dtype=int
    )


def run_label_propagation(graph, seed=42):

    import random

    ig.set_random_number_generator(
        random.Random(seed)
    )

    partition = graph.community_label_propagation(
        weights="weight"
    )

    return np.asarray(
        partition.membership,
        dtype=int
    )


def run_infomap(graph, seed=42):

    model = Infomap(
        f"--two-level --silent "
        f"--seed {seed} --num-trials 1"
    )

    weights = graph.es["weight"]

    for edge, weight in zip(
        graph.es, weights
    ):

        u, v = edge.tuple

        model.add_link(
            int(u),
            int(v),
            float(weight)
        )

    model.run()

    labels = np.full(
        graph.vcount(),
        -1,
        dtype=int
    )

    for node in model.nodes:

        labels[node.node_id] = node.module_id

    # Assign isolated nodes to separate communities
    next_label = int(labels.max()) + 1

    for i in np.flatnonzero(labels == -1):

        labels[i] = next_label
        next_label += 1

    return labels
def run_fastgreedy(graph, seed=42):

    import random

    ig.set_random_number_generator(
        random.Random(seed)
    )

    dendrogram = graph.community_fastgreedy(
        weights="weight"
    )

    partition = dendrogram.as_clustering()

    return np.asarray(
        partition.membership,
        dtype=int
    )