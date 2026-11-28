import numpy as np
import igraph as ig
import leidenalg


def build_signed_layers(edges, n_nodes):

    graphs = []

    for column in [
        "positive_weight",
        "negative_weight"
    ]:

        selected = edges[edges[column] > 0]

        graph = ig.Graph(
            n=n_nodes,
            edges=list(zip(
                selected["u"].astype(int),
                selected["v"].astype(int)
            )),
            directed=False
        )

        graph.es["weight"] = (
            selected[column].astype(float).tolist()
        )

        graphs.append(graph)

    return graphs


def run_signed_leiden(edges, n_nodes, seed=42):

    positive, negative = build_signed_layers(
        edges, n_nodes
    )

    mp = sum(positive.es["weight"])
    mn = sum(negative.es["weight"])

    partitions = []
    layer_weights = []

    if mp > 0:

        partitions.append(
            leidenalg.ModularityVertexPartition(
                positive,
                weights="weight"
            )
        )

        layer_weights.append(mp / (mp + mn))

    if mn > 0:

        partitions.append(
            leidenalg.ModularityVertexPartition(
                negative,
                weights="weight"
            )
        )

        layer_weights.append(-mn / (mp + mn))

    if not partitions:
        return np.arange(n_nodes)

    optimiser = leidenalg.Optimiser()
    optimiser.set_rng_seed(seed)

    optimiser.optimise_partition_multiplex(
        partitions,
        layer_weights=layer_weights,
        n_iterations=-1
    )

    return np.asarray(
        partitions[0].membership,
        dtype=int
    )