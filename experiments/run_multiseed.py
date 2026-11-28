import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import leidenalg
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.signed_leiden import build_signed_layers, run_signed_leiden
from proposed.shp_lar import run_shp_lar
from experiments.metrics import evaluate_partition

SEEDS = [42, 123, 2024, 7, 99]
THRESHOLD = 0.25
EPOCHS = 30
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def coarse(edges, n, seed):
    positive, negative = build_signed_layers(edges, n)
    masses = [sum(g.es['weight']) for g in (positive, negative)]
    total = sum(masses)
    if not total:
        return np.arange(n)
    parts, weights = [], []
    for g, mass, sign in zip((positive, negative), masses, (1, -1)):
        if mass > 0:
            parts.append(leidenalg.ModularityVertexPartition(g, weights='weight'))
            weights.append(sign * mass / total)
    opt = leidenalg.Optimiser()
    opt.set_rng_seed(seed)
    opt.optimise_partition_multiplex(parts, layer_weights=weights, n_iterations=2)
    return np.asarray(parts[0].membership, dtype=int)


def main():
    edges = pd.read_csv(ROOT / 'data/processed/signed_edges.csv')
    nodes = pd.read_csv(ROOT / 'data/processed/nodes.csv')
    n = len(nodes)
    assert np.array_equal(np.sort(nodes.node_id.to_numpy()), np.arange(n))
    rows = []
    for seed in SEEDS:
        print(f'\n========== SEED {seed} ==========', flush=True)
        start = time.perf_counter()
        initial = coarse(edges, n, seed)
        init_time = time.perf_counter() - start
        initial_metrics = evaluate_partition(edges, initial)
        initial_q = initial_metrics['signed_modularity']
        start = time.perf_counter()
        reference = run_signed_leiden(edges, n, seed=seed)
        ref_time = time.perf_counter() - start
        ref_metrics = evaluate_partition(edges, reference)
        ref_q = ref_metrics['signed_modularity']

        def record(name, metrics, runtime, refinement=0.0, moved=None):
            q = metrics['signed_modularity']
            rows.append({**metrics, 'algorithm': name, 'seed': seed,
                         'initial_signed_modularity': initial_q,
                         'absolute_improvement': q - initial_q,
                         'reference_modularity': ref_q,
                         'reference_retained_pct': 100*q/ref_q if ref_q > 0 else np.nan,
                         'runtime_seconds': runtime, 'refinement_seconds': refinement,
                         'moved_nodes': moved})
            print(f'{name}: Q={q:.9f}, runtime={runtime:.2f}s', flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / 'multiseed_results.csv', index=False)

        record('Coarse Signed Leiden', initial_metrics, init_time, moved=0)
        record('Converged Signed Leiden', ref_metrics, ref_time)
        for attention in (False, True):
            name = 'SHP-LAR with Attention' if attention else 'SHP-LAR without Attention'
            start = time.perf_counter()
            refined, details = run_shp_lar(edges, initial.copy(), threshold=THRESHOLD,
                                            epochs=EPOCHS, seed=seed, use_attention=attention)
            elapsed = time.perf_counter() - start
            metrics = evaluate_partition(edges, refined)
            assert metrics['signed_modularity'] >= initial_q - 1e-9, 'Modularity decreased'
            record(name, metrics, init_time + elapsed, elapsed, details['moved_nodes'])

    df = pd.DataFrame(rows)
    cols = ['signed_modularity', 'signed_edge_agreement', 'absolute_improvement',
            'reference_retained_pct', 'runtime_seconds', 'refinement_seconds', 'moved_nodes']
    summary = df.groupby('algorithm')[cols].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(RESULTS / 'multiseed_summary.csv')
    tests = []
    for metric in ['signed_modularity', 'runtime_seconds']:
        p = df.pivot(index='seed', columns='algorithm', values=metric)
        delta = p['SHP-LAR with Attention'] - p['SHP-LAR without Attention']
        result = wilcoxon(delta, alternative='two-sided', method='auto') if np.any(delta != 0) else None
        tests.append({'metric': metric, 'comparison': 'attention minus no attention',
                      'n_pairs': len(delta), 'mean_difference': delta.mean(),
                      'median_difference': delta.median(),
                      'wilcoxon_statistic': result.statistic if result else 0,
                      'p_value': result.pvalue if result else 1.0})
    pd.DataFrame(tests).to_csv(RESULTS / 'multiseed_statistical_tests.csv', index=False)
    for metric in ['signed_modularity', 'runtime_seconds', 'signed_edge_agreement',
                   'absolute_improvement', 'reference_retained_pct']:
        p = df.pivot(index='seed', columns='algorithm', values=metric)
        fig, ax = plt.subplots(figsize=(12, 6))
        p.plot(marker='o', ax=ax)
        ax.set_title(metric.replace('_', ' ').title() + ' across random seeds')
        ax.set_xlabel('Random seed')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_xticks(sorted(SEEDS))
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(FIGURES / f'multiseed_{metric}.png', dpi=300)
        plt.close(fig)
    print('\nFINAL MULTI-SEED SUMMARY')
    print(summary[['signed_modularity_mean', 'signed_modularity_std', 'runtime_seconds_mean', 'reference_retained_pct_mean']].to_string())
    print('\nPAIRED STATISTICAL TESTS')
    print(pd.DataFrame(tests).to_string(index=False))
    print('\nMulti-seed validation completed successfully!')


if __name__ == '__main__':
    main()
