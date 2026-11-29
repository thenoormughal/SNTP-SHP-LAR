# SHP-LAR — Algorithm Specification

Social Network Theory and Practice | Phase 20

This specification describes the supplied Python implementation, not a proposed future modification.

## Notation

- n: nodes; m: unique undirected edges; r: raw interactions.
- w+ and w−: nonnegative positive and negative interaction counts.
- C[i]: community label; B: boundary nodes; K: locked core nodes.
- M_s: total edge weight of sign layer s; d_i^s: weighted degree; V_c^s: community volume.
- b = |B|; m_B: boundary-induced edges; k: communities; d: embedding dimension.

## Algorithm 1 — Signed graph construction
Source: `data/preprocess_dataset.py`.

```text
INPUT: Reddit body and title TSV files
OUTPUT: nodes, directed interactions, weighted signed edges, statistics
Load source, target, timestamp and sentiment columns from both files
Attach link type and concatenate records
Parse timestamps and numeric sentiments
Drop missing records, retain signs in {-1,+1}, remove self-loops
Sort unique subreddit names and assign consecutive IDs
Export node mapping and directed temporal interactions
FOR each interaction (i,j,s):
    (u,v) = (min(i,j), max(i,j))
    Increment the corresponding positive or negative count for (u,v)
END FOR
Set total weight = positive count + negative count
Export signed edges, network statistics and sentiment/degree/time figures
```
Repeated interactions are preserved as weights; direction is retained separately but not in the community detection graph. Label +1 denotes neutral/positive in the preprocessing figures.

## Algorithm 2 — SHP-LAR
Source: `proposed/shp_lar.py`.

```text
INPUT: edges, initial labels, threshold=.35, epochs=30, seed=42, attention=True
OUTPUT: refined labels and diagnostics
Seed Torch and NumPy; set Torch threads to 4
Compact labels; preserve original labels
Build symmetric sparse positive and negative adjacency matrices
Compute weighted degrees and external weighted degrees
beta[i] = external_degree[i] / degree[i], or zero if degree is zero
B = nodes with beta > threshold; K = remaining nodes
IF B is empty: return labels and empty refinement diagnostics
Extract edges with both endpoints in B
IF attention enabled AND boundary edges exist:
    Train localized GAT using Algorithm 3
    Construct normalized community centres from boundary embeddings
    Sort B by ascending cosine confidence in initial community
ELSE: shuffle B using seeded RNG
Compute positive and negative community volumes
FOR at most 5 sweeps:
    moves = 0
    FOR node i in fixed boundary order:
        Aggregate incident weights by current neighboring community
        Consider sorted neighboring community IDs except current label
        Compute signed gain g for each candidate
        Reject g <= 1e-10
        Score = g, or g * (1 + .25 * cosine(z_i, centre_candidate))
        Choose highest positive score, if any
        Update label and both layers' community volumes immediately
        Count accepted move
    END FOR
    IF moves == 0: break
END FOR
Assert original core labels are unchanged
Return labels, boundary/core counts, boundary edge count, threshold,
       final changed-node count and training loss history
```
The boundary set, order and embedding centres remain fixed during sweeps. The reported moved-node count is the number of final labels differing from the initial compact labels, not the sum of accepted moves.

## Algorithm 3 — Localized signed attention
Source: `proposed/shp_lar.py`, LocalSignedGAT and training block.

```text
INPUT: boundary nodes, induced edges, full-graph degrees, beta, seed, epochs
OUTPUT: normalized 32-dimensional embeddings
Create bidirectional local edge index
Edge features = [log(1+w+), log(1+w-)]
Node features = [log(1+d+), log(1+d-), log(1+d_total), beta]
Standardize four features using std + 1e-8
Append 12 seeded standard normal features
GATConv(16,16,heads=2,edge_dim=2,dropout=.1), then ELU
GATConv(32,32,heads=1,concat=False,edge_dim=2)
Initialize Adam(lr=.005, weight_decay=.0001)
FOR epoch = 1 to epochs:
    Normalize output embeddings along feature dimension
    For each original boundary edge:
        target = w+ / (w+ + w-)
        logit = 5 * dot(z_i,z_j)
        loss weight = log(1+w+ + w-)
    Compute mean weighted BCE-with-logits loss
    Backpropagate and update parameters
    Record loss
END FOR
Return normalized embeddings in evaluation mode
```
Attention is edge-feature-aware, not a separate positive/negative attention architecture. It learns edge sentiment proportions, not ground-truth community labels. Centres are normalized sums of boundary embeddings; communities without boundary embeddings have zero centres.

## Mathematical objective and acceptance
Source: `experiments/metrics.py` and `proposed/shp_lar.py`.

For sign layer s, Q_s_layer = I_s/M_s − sum_c (V_c^s/(2M_s))², with zero for an empty layer. I_s is internal edge weight counted once.

Signed modularity Q = (M_+ Q_+ − M_- Q_-)/(M_+ + M_-), or zero for an empty graph.

For a move from a to c, the layer gain is

`g_s = w(i,c,s) - w(i,a,s) - d_i^s * (V_c^s - V_a^s + d_i^s)/(2*M_s)`.

An empty layer contributes zero. Combined gain g = g_+ − g_−; the exact signed modularity change is g/(M_+ + M_−) for the loop-free graph. Only g > 1e-10 is eligible. Attention changes ranking, not eligibility.

Signed agreement = (positive internal weight + negative external weight)/total weight, or zero if empty. Conductance uses total weights and averages communities with positive denominators. Evaluation boundary statistics always use threshold .35, even when refinement uses another threshold. NMI and ARI are calculated only if ground truth is supplied.

## Algorithm 4 — Advanced SHP-LAR
Source: `proposed/shp_lar_advanced.py`.

```text
INPUT: edges, initial labels, threshold=.35, epochs=30, seed=42
OUTPUT: final labels and merge/refinement diagnostics
Compact initial labels and evaluate initial modularity
FOR at most 10 merge rounds:
    Compute sign-specific community volumes
    Aggregate weights between distinct communities
    Compute pair gain for each sign:
        g_s = intercommunity_weight_s - V_a^s * V_c^s/(2*M_s)
        (zero if M_s = 0)
    Keep pairs with g_+ - g_- > 1e-10
    Sort descending by gain (tuple ordering breaks ties)
    Greedily select disjoint pairs and map second label to first
    IF no pairs selected: break
    Compact trial labels and evaluate signed modularity
    Record candidate count, before/after modularity, acceptance
    IF trial modularity <= current modularity + 1e-10: break
    Accept trial labels
END FOR
Run Algorithm 2 on merged labels with attention enabled
Compact refined labels and evaluate
Accept refinement only if modularity >= merged modularity
Otherwise retain merged labels
If final modularity < initial modularity: restore initial labels
Return final labels and diagnostics
```
Core locking applies within localized refinement, not across the preceding merge stage. Merge batches are checked against the actual metric.

## Algorithm 5 — Coarse initialization and attention ablation
Source: `experiments/run_coarse_refinement.py`.

```text
INPUT: processed graph, converged Signed Leiden reference
OUTPUT: comparison CSV, partitions, diagnostics and plot
Set seed = 42
FOR iteration budget in {1,2}:
    Construct positive and negative graph layers
    For nonempty layers create modularity partitions
    Use multiplex weights M_+/M_total and -M_-/M_total
    Optimize with specified iteration budget and seeded Leiden optimizer
    If both layers empty, use singleton labels
    Record initialization runtime and metrics
    FOR attention in {False,True}:
        Run Algorithm 2 on a copy of the identical initial partition
        Use threshold=.35, epochs=30, seed=42
        Measure refinement runtime and evaluate metrics
        Assert final minus initial modularity >= -1e-9
        Save labels, diagnostics and combined runtime
    END FOR
END FOR
Load converged reference sorted by node ID; validate IDs
Evaluate reference modularity and compute signed gaps
Export comparison CSV and figure
```
Timing excludes the post-refinement metric evaluation. Attention ablation compares the full attention-enabled policy against the shuffled-order non-attention policy, not individual attention components in isolation.

## Complexity and termination

Analytical estimates, not measured bounds. Sparse construction and boundary extraction require O(n+m) storage and scanning work, excluding sorting and sparse index construction. Preprocessing additionally requires O(r) record storage and sorting/grouping work (typically O(r log r) as a conservative estimate). With fixed head counts and feature widths of order d, local GAT training costs approximately O(T(b d² + m_B d)); activation storage is approximately O((b+m_B)d), excluding framework overhead. Community centres require O(kd) storage; confidence ordering O(b log b) time. Refinement sweeps cost at most O(S m (1+log k+d)) with attention, S <= 5, excluding initialization. Without attention the candidate embedding dot product is omitted. Merge rounds scan edges, sort P adjacent community pairs in O(P log P), and evaluate trial partitions; at most 10 rounds. Metric evaluation includes label compaction, approximately O(n log n + m) excluding optional ground-truth metrics. Leiden optimizer complexity is not established here.

## Scientific interpretation and limitations

- Positive gain guards prevent objective-decreasing moves in exact arithmetic on the loop-free graph; numerical tolerances apply.
- A finite sweep budget does not establish global optimality or even full local convergence.
- Neural processing is localized, but full-graph sparse matrices and metrics are still required.
- Attention training loss is not community accuracy. No statistically significant modularity advantage of attention was established in the reported five-seed study.
- This document is a static source-code specification; no experiments were rerun for its preparation.
