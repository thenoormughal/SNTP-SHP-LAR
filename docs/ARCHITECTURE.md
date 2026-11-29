# Research architecture diagrams

These diagrams summarize the implemented workflow; they are not experimental plots. The sequential layouts are conceptual summaries, not exhaustive control-flow graphs.

## Overall system architecture

![Overall system architecture](../figures/architecture/01_system.svg)

## Proposed SHP-LAR framework

![Proposed SHP-LAR framework](../figures/architecture/02_framework.svg)

## Localized signed GAT

![Localized signed GAT](../figures/architecture/03_gat.svg)

## Guarded boundary refinement

![Guarded boundary refinement](../figures/architecture/04_refinement.svg)

## Advanced SHP-LAR

![Advanced SHP-LAR](../figures/architecture/05_advanced.svg)

## Experimental evaluation pipeline

![Experimental evaluation pipeline](../figures/architecture/06_experiments.svg)

## Implementation notes

- Boundary membership and embedding centres remain fixed during a refinement run. Core locking applies to localized refinement, not the preceding advanced merge stage.
- Attention guides ordering and candidate ranking; it does not directly predict community labels.
- Coarse experiment uses identical initial labels for both attention settings.
- Source basis: `data/preprocess_dataset.py`, `proposed/shp_lar.py`, `proposed/shp_lar_advanced.py`, `experiments/run_coarse_refinement.py`, `experiments/metrics.py`. The overall experimental pipeline additionally summarizes previously reported project modules.
- DOT sources are included for editing; SVG for scalable display and PNG for slides.
