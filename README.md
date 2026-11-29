# SHP-LAR | Signed Network Community Detection

**Social Network Theory and Practice — Semester Research Project**

Localized attention refinement and efficient community detection on large signed social networks.

![Python](https://img.shields.io/badge/Python-3.11.9-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU-orange) ![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)

## Research overview

This project investigates whether coarse signed community detection followed by localized boundary refinement can preserve partition quality while reducing computation relative to fully converged Signed Leiden. SHP-LAR also investigates whether learned attention contributes additional refinement quality.

## Objectives

- Construct a large signed graph from Reddit hyperlink interactions.
- Benchmark classical, signed, embedding-based and neural community detection methods.
- Evaluate localized refinement, attention ablation and initialization effects.
- Assess sensitivity, synthetic ground-truth recovery and multi-seed stability.
- Provide interactive visualization and reproducible research outputs.

## Dataset

Source: [Stanford SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html). Positive and negative hyperlink sentiments are aggregated into weighted signed edges.

| Property | Value |
|---|---:|
| Subreddits | 67,180 |
| Unique undirected edges | 309,667 |
| Interactions | 858,488 |
| Positive interactions | 776,278 |
| Negative interactions | 82,210 |
| Connected components | 712 |
| Largest component | 65,648 nodes |
| Average degree | 9.219 |
| Observation period | December 2013 – April 2017 |

![Sentiment distribution](figures/sentiment_distribution.png)
![Degree distribution](figures/degree_distribution.png)
![Temporal interactions](figures/temporal_interactions.png)

## Research architecture

```mermaid
flowchart TD
 A[Reddit hyperlink data] --> B[Preprocessing and signed graph construction]
 B --> C[Baseline benchmarking]
 B --> D[Coarse Signed Leiden]
 D --> E[Boundary detection and core locking]
 E --> F[Localized refinement without attention]
 E --> G[Localized refinement with attention]
 F --> H[Partition evaluation]
 G --> H
 C --> H
 H --> I[Sensitivity and multi-seed analysis]
 H --> J[Research dashboard and network visualization]
```

## Mathematical concepts

For an undirected signed graph, let A+ and A− denote nonnegative positive and negative adjacency weights. The signed adjacency is A = A+ − A−. A partition assigns each node i a community c(i).

Signed edge agreement rewards positive weight within communities and negative weight between communities, normalized by total signed edge weight. Signed modularity assesses within-community signed connectivity relative to a null model. Exact metric definitions and normalization are implemented in `experiments/metrics.py`; signed optimization is implemented in `baselines/signed_leiden.py`.

The refinement stage targets boundary nodes while preserving a locked core. Attention and non-attention configurations are evaluated separately. The diagram describes the experimental workflow rather than a formal proof of the implementation.

## Baseline comparison

Single-run full Reddit graph results (seed 42; rounded):

| Algorithm | Communities | Signed modularity | Signed agreement | Runtime (s) |
|---|---:|---:|---:|---:|
| Louvain | 777 | 0.466074 | 0.636166 | 2.41 |
| Leiden | 797 | 0.468490 | 0.629746 | 62.08 |
| Label Propagation | 1,369 | 0.271243 | 0.822934 | 3.51 |
| Infomap | 2,725 | 0.422947 | 0.569470 | 9.90 |
| Signed Leiden | 2,364 | 0.476665 | 0.646306 | 92.50 |
| Signed Spectral Clustering | 32 | 0.291618 | 0.609934 | 19.12 |
| Node2Vec + MiniBatch K-Means | 32 | 0.428330 | 0.576121 | 2865.63 |
| Full-Graph GAT | 32 | 0.048025 | 0.351921 | 59.43 |

Cluster counts differ substantially; these comparisons are descriptive rather than controlled for cluster count.

![Baseline modularity](figures/baseline_signed_modularity.png)
![Baseline runtime](figures/baseline_runtime_seconds.png)

## Proposed SHP-LAR and initialization

The converged Signed Leiden initialization produced no accepted refinement moves in the reported experiment. Both proposed and advanced SHP-LAR retained signed modularity of approximately 0.476665. Coarse initialization created opportunities for beneficial refinement.

| Initialization | Configuration | Signed modularity | Accepted moves | Runtime (s) |
|---|---|---:|---:|---:|
| 1 iteration | Coarse | 0.472955 | — | 6.75 |
| 1 iteration | Without attention | 0.474392 | 1,634 | 14.14 |
| 1 iteration | With attention | 0.474373 | 1,625 | 34.41 |
| 2 iterations | Coarse | 0.475480 | — | 8.08 |
| 2 iterations | Without attention | 0.475579 | 85 | 11.96 |
| 2 iterations | With attention | 0.475580 | 84 | 31.53 |

![Coarse refinement](figures/coarse_refinement_comparison.png)
![Training loss](figures/shp_lar_training_loss.png)

## Ground-truth evaluation

Ground-truth recovery is evaluated separately on synthetic networks, not against known labels for the full Reddit graph. Across 252 evaluations, the reported mean accuracy, NMI and ARI for Proposed SHP-LAR, Advanced SHP-LAR and Signed Leiden were 0.969739, 0.938738 and 0.940096 respectively. Louvain and Infomap achieved 1.0 on these three mean metrics in the tested setting; the proposed method does not outperform every baseline.

![Accuracy](figures/accuracy_comparison.png)
![NMI](figures/NMI_comparison.png)
![ARI](figures/ARI_comparison.png)
![Noise robustness](figures/noise_robustness.png)

## Sensitivity analysis

Ten configurations compare attention and non-attention refinement at thresholds 0.15, 0.25, 0.35, 0.45 and 0.55. The best observed attention modularity was approximately 0.475586 at threshold 0.25. The fastest observed non-attention configuration was approximately 10.34 seconds at threshold 0.55.

![Sensitivity dashboard](figures/sensitivity_dashboard.png)

## Multi-seed validation

Five seeds and four configurations yield 20 evaluations.

| Configuration | Mean signed modularity | Mean runtime (s) | Mean reference retained (%) |
|---|---:|---:|---:|
| Coarse Signed Leiden | 0.474771 | 8.50 | 99.708829 |
| Converged Signed Leiden | 0.476158 | 83.27 | 100.000000 |
| SHP-LAR with attention | 0.474894 | 47.21 | 99.734640 |
| SHP-LAR without attention | 0.474893 | 14.80 | 99.734427 |

The non-attention configuration retained approximately 99.73% of reference modularity and achieved a 5.63× ratio of mean runtimes relative to converged Signed Leiden. This is an observed benchmark result, not a general complexity guarantee.

Paired Wilcoxon tests comparing attention against non-attention gave p = 0.3125 for modularity and p = 0.0625 for runtime. Neither reaches significance at the 0.05 level. Five seeds provide limited statistical power.

![Multi-seed modularity](figures/multiseed_signed_modularity.png)
![Multi-seed runtime](figures/multiseed_runtime_seconds.png)

## Research dashboard

Run `python -m streamlit run app.py` and open the local URL printed in the terminal (normally http://localhost:8501).

The dashboard provides eleven modules: Overview, Dataset Analytics, Algorithm Comparison, Proposed SHP-LAR, Accuracy Evaluation, Sensitivity Analysis, Statistical Validation, Network Visualization, Community Explorer, Research Gallery and Export Results.

The interactive network is a sampled visualization for browser responsiveness, not a rendering of every node and edge. Open `figures/interactive_network.html` in a browser or use the dashboard.

## Repository structure

```text
SNTP-SHP-LAR/
├── app.py
├── README.md
├── requirements.txt
├── baselines/       # Classical, signed, embedding and GAT methods
├── proposed/        # SHP-LAR and advanced refinement
├── data/            # Download and preprocessing scripts
├── experiments/     # Metrics and experimental runners
├── results/         # CSV and JSON outputs
└── figures/         # Research plots and interactive HTML
```

## Installation and reproduction

The development environment uses Windows, Python 3.11.9, Streamlit 1.67.0, Plotly 7.2.0, PyTorch 2.15.0+cpu and PyTorch Geometric 2.8.1.

```powershell
git clone https://github.com/thenoormughal/SNTP-SHP-LAR.git
cd SNTP-SHP-LAR
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The requirements file records the development environment, including Windows-specific and CPU-specific packages. A clean installation has not yet been independently verified; platform-specific adjustments may be necessary. See [PyTorch installation guidance](https://pytorch.org/get-started/locally/) if the CPU wheel cannot be resolved.

Saved results and figures are included in the repository. To regenerate the processed data, run the following from the repository root:

```powershell
python data/download_dataset.py
python data/preprocess_dataset.py
```

The processed node mapping is needed for subreddit names in Community Explorer. Raw and processed data are not included in the audited tracked-file listing.

### Experiment runners

Run in the following suggested dependency order; scripts may overwrite existing outputs. Back up results before reproducing experiments. Runtime depends on hardware.

```powershell
python experiments/run_baselines.py
python experiments/run_signed.py
python experiments/run_spectral.py
python experiments/run_node2vec.py
python experiments/run_gat.py
python experiments/run_shp_lar.py
python experiments/run_shp_lar_advanced.py
python experiments/run_accuracy_evaluation.py
python experiments/diagnose_refinement.py
python experiments/run_coarse_refinement.py
python experiments/run_sensitivity.py
python experiments/run_multiseed.py
python experiments/run_network_visualization.py
python -m streamlit run app.py
```

This order is a suggested reproduction sequence based on the project inventory, not a verified clean end-to-end run.

## Key findings and limitations

- Coarse initialization permits beneficial local refinement; converged initialization may leave no beneficial moves.
- Local refinement without attention offers a promising quality/runtime trade-off relative to converged Signed Leiden.
- Attention did not demonstrate a statistically significant modularity advantage in the tested seeds.
- Synthetic recovery metrics do not establish real-world Reddit community accuracy.
- Results are dataset-, configuration- and hardware-dependent; generalization to other signed networks requires further evaluation.
- A limited seed count and unequal community counts constrain comparative conclusions.

## References and resources

- [SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)
- [Louvain community detection](https://doi.org/10.1088/1742-5468/2008/10/P10008)
- [Leiden algorithm](https://doi.org/10.1038/s41598-019-41695-z)
- [Node2Vec](https://doi.org/10.1145/2939672.2939754)
- [Graph Attention Networks](https://arxiv.org/abs/1710.10903)
- [Infomap](https://doi.org/10.1073/pnas.0706851105)

Project proposal documents and detailed experimental outputs are available in the repository. This README reports observed findings without claiming universal superiority or independently verified reproducibility.
