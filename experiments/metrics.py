
import numpy as np

from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score
)


def evaluate_partition(edges, labels, ground_truth=None):

    labels = np.asarray(labels, dtype=int)

    # Convert community labels into consecutive IDs
    _, labels = np.unique(
        labels, return_inverse=True
    )

    n = len(labels)
    k = len(np.unique(labels))

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    wp = edges["positive_weight"].to_numpy(dtype=float)
    wn = edges["negative_weight"].to_numpy(dtype=float)

    w = wp + wn

    same = labels[u] == labels[v]

    def modularity(weights):

        m = weights.sum()

        if m == 0:
            return 0.0

        degree = (
            np.bincount(u, weights=weights, minlength=n)
            + np.bincount(v, weights=weights, minlength=n)
        )

        volume = np.bincount(
            labels, weights=degree, minlength=k
        )

        internal = weights[same].sum()

        return float(
            internal / m
            - np.sum((volume / (2 * m)) ** 2)
        )

    # Unsigned and signed modularity
    q_unsigned = modularity(w)

    q_positive = modularity(wp)
    q_negative = modularity(wn)

    m_positive = wp.sum()
    m_negative = wn.sum()

    total = m_positive + m_negative

    q_signed = (
        m_positive * q_positive
        - m_negative * q_negative
    ) / total if total else 0.0

    # Signed edge agreement
    agreements = (
        wp[same].sum()
        + wn[~same].sum()
    )

    agreement = agreements / total if total else 0.0

    # Weighted node degrees
    degree = (
        np.bincount(u, weights=w, minlength=n)
        + np.bincount(v, weights=w, minlength=n)
    )

    # Boundary ambiguity
    external = (
        np.bincount(
            u[~same], weights=w[~same], minlength=n
        )
        + np.bincount(
            v[~same], weights=w[~same], minlength=n
        )
    )

    beta = np.divide(
        external,
        degree,
        out=np.zeros(n),
        where=degree > 0
    )

    # Community conductance
    volume = np.bincount(
        labels, weights=degree, minlength=k
    )

    cut = np.bincount(
        labels, weights=external, minlength=k
    )

    denominator = np.minimum(
        volume,
        degree.sum() - volume
    )

    valid = denominator > 0

    conductance = np.divide(
        cut,
        denominator,
        out=np.zeros(k),
        where=valid
    )

    results = {
        "communities": int(k),
        "modularity": q_unsigned,
        "signed_modularity": float(q_signed),
        "signed_edge_agreement": float(agreement),
        "signed_disagreement": float(1 - agreement),
        "mean_conductance": (
            float(conductance[valid].mean())
            if valid.any() else None
        ),
        "boundary_ambiguity": float(beta.mean()),
        "boundary_nodes": int((beta > 0.35).sum()),
        "boundary_percentage": float(
            100 * (beta > 0.35).mean()
        )
    }

    # Ground-truth evaluation, only when available
    if ground_truth is not None:

        results["NMI"] = float(
            normalized_mutual_info_score(
                ground_truth, labels
            )
        )

        results["ARI"] = float(
            adjusted_rand_score(
                ground_truth, labels
            )
        )

    return results


if __name__ == "__main__":

    import pandas as pd
    from pprint import pprint

    # Small graph with known communities
    test_edges = pd.DataFrame({
        "u": [0, 2, 1],
        "v": [1, 3, 2],
        "positive_weight": [1, 1, 0],
        "negative_weight": [0, 0, 1]
    })

    labels = np.array([0, 0, 1, 1])

    result = evaluate_partition(
        test_edges,
        labels,
        ground_truth=labels
    )

    pprint(result)

    assert np.isclose(
        result["signed_edge_agreement"], 1.0
    )

    assert np.isclose(result["NMI"], 1.0)
    assert np.isclose(result["ARI"], 1.0)

    assert np.isclose(
        result["signed_modularity"], 0.5
    )

    print("\nMetric validation tests passed!")
