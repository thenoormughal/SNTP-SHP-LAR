
import numpy as np

from collections import defaultdict

from proposed.shp_lar import run_shp_lar
from experiments.metrics import evaluate_partition


def compact_labels(labels):

    return np.unique(
        labels,
        return_inverse=True
    )[1].astype(int)


def optimize_communities(
    edges,
    labels,
    max_rounds=10
):

    labels = compact_labels(labels)

    u = edges["u"].to_numpy(dtype=int)
    v = edges["v"].to_numpy(dtype=int)

    wp = edges["positive_weight"].to_numpy(
        dtype=float
    )

    wn = edges["negative_weight"].to_numpy(
        dtype=float
    )

    n = len(labels)

    dp = (
        np.bincount(u, weights=wp, minlength=n)
        + np.bincount(v, weights=wp, minlength=n)
    )

    dn = (
        np.bincount(u, weights=wn, minlength=n)
        + np.bincount(v, weights=wn, minlength=n)
    )

    mp = float(wp.sum())
    mn = float(wn.sum())

    history = []

    current = evaluate_partition(edges, labels)

    for iteration in range(1, max_rounds + 1):

        k = int(labels.max()) + 1

        vp = np.bincount(
            labels, weights=dp, minlength=k
        )

        vn = np.bincount(
            labels, weights=dn, minlength=k
        )

        cu = labels[u]
        cv = labels[v]

        external = cu != cv

        pair_weights = defaultdict(
            lambda: [0.0, 0.0]
        )

        for a, b, p, q in zip(
            cu[external],
            cv[external],
            wp[external],
            wn[external]
        ):

            key = (
                min(int(a), int(b)),
                max(int(a), int(b))
            )

            pair_weights[key][0] += p
            pair_weights[key][1] += q

        candidates = []

        for (a, b), (p, q) in pair_weights.items():

            gain_p = (
                p - vp[a] * vp[b] / (2 * mp)
                if mp > 0 else 0.0
            )

            gain_n = (
                q - vn[a] * vn[b] / (2 * mn)
                if mn > 0 else 0.0
            )

            gain = gain_p - gain_n

            if gain > 1e-10:

                candidates.append(
                    (gain, a, b)
                )

        candidates.sort(reverse=True)

        mapping = np.arange(k)

        used = set()
        merges = 0

        for gain, a, b in candidates:

            if a in used or b in used:
                continue

            mapping[b] = a

            used.add(a)
            used.add(b)

            merges += 1

        if merges == 0:

            print(
                f"Merge round {iteration}: "
                "No beneficial candidates"
            )

            break

        proposed = compact_labels(
            mapping[labels]
        )

        trial = evaluate_partition(
            edges, proposed
        )

        before = current["signed_modularity"]
        after = trial["signed_modularity"]

        accepted = after > before + 1e-10

        history.append({
            "round": iteration,
            "candidate_merges": merges,
            "before": float(before),
            "after": float(after),
            "accepted": bool(accepted)
        })

        print(
            f"Merge round {iteration} | "
            f"Merges: {merges} | "
            f"Before: {before:.8f} | "
            f"After: {after:.8f} | "
            f"Accepted: {accepted}",
            flush=True
        )

        if not accepted:
            break

        labels = proposed
        current = trial

    return labels, history


def run_advanced_shp_lar(
    edges,
    initial_labels,
    threshold=0.35,
    epochs=30,
    seed=42
):

    initial_labels = compact_labels(
        initial_labels
    )

    initial_metrics = evaluate_partition(
        edges, initial_labels
    )

    print("\nSTAGE 1: Community optimization")

    merged_labels, merge_history = (
        optimize_communities(
            edges,
            initial_labels,
            max_rounds=10
        )
    )

    merged_metrics = evaluate_partition(
        edges, merged_labels
    )

    print("\nSTAGE 2: Localized attention refinement")

    refined_labels, details = run_shp_lar(
        edges,
        merged_labels,
        threshold=threshold,
        epochs=epochs,
        seed=seed,
        use_attention=True
    )

    refined_labels = compact_labels(
        refined_labels
    )

    refined_metrics = evaluate_partition(
        edges, refined_labels
    )

    if (
        refined_metrics["signed_modularity"]
        >= merged_metrics["signed_modularity"]
    ):

        final_labels = refined_labels
        final_metrics = refined_metrics
        refinement_accepted = True

    else:

        final_labels = merged_labels
        final_metrics = merged_metrics
        refinement_accepted = False

    if (
        final_metrics["signed_modularity"]
        < initial_metrics["signed_modularity"]
    ):

        final_labels = initial_labels.copy()

    return final_labels, {
        "merge_history": merge_history,
        "accepted_merges": sum(
            item["candidate_merges"]
            for item in merge_history
            if item["accepted"]
        ),
        "initial_communities": int(
            len(np.unique(initial_labels))
        ),
        "merged_communities": int(
            len(np.unique(merged_labels))
        ),
        "final_communities": int(
            len(np.unique(final_labels))
        ),
        "refinement_accepted": refinement_accepted,
        "refinement_details": details
    }
