
# Base Paper Reproduction and Research Extension

## 1. Base Paper Information

- Title: NetMine-Bench: Benchmarking Complex Network Analysis and Community Discovery
- Authors: Amelia Silva, Amelia Jensen, Amelia Marino, Sarah Thompson
- Publication: Global Media and Social Sciences Research Journal
- Year: 2026
- Volume: 7
- Issue: 2
- Pages: 70–81
- DOI: https://doi.org/10.71465/gmssrj187

## 2. Reproduction Scope

This project implements an adapted reproduction of the
NetMine-Bench benchmarking framework using the Stanford
SNAP Reddit Hyperlink Network.

The implementation extends the benchmarking methodology
to signed community detection and localized graph
attention refinement.

This is not an exact reproduction of all original
experiments.

## 3. Framework Component Mapping

| Original Component | Project Implementation |
|---|---|
| Data Curation Layer | data/ |
| Algorithmic Execution Layer | baselines/ and proposed/ |
| Metric Computation Layer | experiments/metrics.py |
| Reporting Dashboard | app.py |
| Synthetic Evaluation | experiments/run_accuracy_evaluation.py |
| Scalability Evaluation | experiments/run_scalability.py |
| Statistical Evaluation | experiments/run_multiseed.py |

## 4. Dataset

- Dataset: Stanford SNAP Reddit Hyperlink Network
- Nodes: 67,180
- Unique undirected edges: 309,667
- Processed interactions: 858,488
- Positive interactions: 776,278
- Negative interactions: 82,210
- Connected components: 712

Dataset source:
https://snap.stanford.edu/data/soc-RedditHyperlinks.html

## 5. Implemented Baselines

1. Louvain
2. Leiden
3. Label Propagation
4. Infomap
5. FastGreedy
6. Signed Leiden
7. Signed Spectral Clustering
8. Node2Vec with MiniBatch K-Means
9. Full-Graph Graph Attention Network

## 6. Proposed Approaches

### SHP-LAR

Signed-Heuristic Partitioning with Localized Attention
Refinement combines signed community initialization,
boundary identification, localized graph attention,
and signed modularity-guided refinement.

### Advanced SHP-LAR

The advanced approach introduces community-level
merge optimization before localized refinement.

Candidate operations are accepted according to
signed modularity improvement criteria.

## 7. Evaluation Metrics

- Unsigned modularity
- Signed modularity
- Signed edge agreement
- Signed disagreement
- Mean conductance
- Boundary ambiguity
- Boundary node percentage
- Execution time
- Peak process memory, where measured
- Clustering accuracy on synthetic graphs
- Normalized Mutual Information
- Adjusted Rand Index

## 8. Extended Benchmark Results

| Algorithm | Signed Modularity | Runtime (s) |
|---|---:|---:|
| Louvain | 0.466074 | 2.4088 |
| Leiden | 0.468490 | 62.0759 |
| Label Propagation | 0.271243 | 3.5060 |
| Infomap | 0.422947 | 9.8960 |
| Signed Leiden | 0.476665 | 92.5038 |
| Signed Spectral Clustering | 0.291618 | 19.1192 |
| Node2Vec | 0.428330 | 2865.6306 |
| Full-Graph GAT | 0.048025 | 59.4300 |
| FastGreedy | 0.461592 | 256.2391 |
| Proposed SHP-LAR | 0.476665 | 113.1972 |
| Advanced SHP-LAR | 0.476665 | 113.6720 |

Source: results/extended_final_comparison.csv

The proposed approaches match converged Signed Leiden
in signed modularity but require additional runtime.

Compared with FastGreedy, Proposed SHP-LAR achieves
approximately 3.27% higher signed modularity and
55.82% lower recorded runtime.

FastGreedy achieves higher signed edge agreement.

## 9. Scalability Evaluation

Five classical algorithms were evaluated across six
nested induced subgraphs using random seed 42.

| Nodes | Edges |
|---:|---:|
| 1,000 | 81 |
| 5,000 | 1,688 |
| 10,000 | 7,266 |
| 25,000 | 39,809 |
| 50,000 | 163,622 |
| 67,180 | 309,667 |

Total completed experiments: 30.

Algorithms:

- Louvain
- Leiden
- Label Propagation
- Infomap
- FastGreedy

The experiment demonstrates empirical runtime behavior
across different graph sizes.

Graph density also changes across sampled subgraphs.
The experiment does not independently establish the
scalability of SHP-LAR.

Results:
results/scalability_results.csv

Figures:

![Runtime](../figures/scalability_runtime_seconds.png)

![Signed Modularity](../figures/scalability_signed_modularity.png)

![Signed Edge Agreement](../figures/scalability_signed_edge_agreement.png)

![Communities](../figures/scalability_communities.png)

## 10. Research Extension Evaluation

The proposed framework was evaluated using:

- Coarse partition refinement
- Attention versus non-attention ablation
- Boundary threshold sensitivity
- Multi-seed experiments
- Statistical significance testing
- Synthetic ground-truth evaluation
- Noise robustness experiments

Coarse initialization experiments demonstrate positive
signed modularity improvements through refinement.

However, refinement of the converged Signed Leiden
partition produces no additional signed modularity gain.

The available multi-seed experiments do not establish
a statistically significant attention advantage at
the 5% significance level.

## 11. Reproduction Limitations

- The original paper reports 24 evaluated algorithms,
  but does not provide complete individual experimental
  configurations.
- Detailed numerical results required for exact
  reproduction are not provided.
- This project focuses on Reddit and synthetic networks
  rather than all original dataset domains.
- Experiments use a local CPU-based environment.
- A Python virtual environment is used instead of
  the original containerized architecture.
- Memory profiling is not available for every approach.
- The scalability benchmark uses a single random seed.
- Real-world Reddit ground-truth community labels
  are unavailable.
- Synthetic clustering accuracy does not represent
  verified real-world Reddit classification accuracy.
- Universal superiority of SHP-LAR is not established.

## 12. Reproduction Commands

Run from the project root after installing dependencies
and preparing the dataset.

```bash
python experiments/run_baselines.py
python experiments/run_fastgreedy.py
python experiments/run_scalability.py
python experiments/run_coarse_refinement.py
python experiments/run_sensitivity.py
python experiments/run_multiseed.py
python experiments/run_accuracy_evaluation.py
```

Launch the reporting dashboard:

```bash
python -m streamlit run app.py
```

## 13. Conclusion

The project provides an adapted implementation of
the NetMine-Bench benchmarking methodology and extends
it through signed community detection, localized
attention refinement, and community-level optimization.

The experimental results identify both advantages
and limitations of the proposed hybrid framework.
