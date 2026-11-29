# SHP-LAR — Mathematical Formulation

Technical research documentation | Phase 22

## 1. Signed graph representation

Let $G=(V,E)$ be an undirected weighted signed graph with $n=|V|$ nodes and $m=|E|$ unique unordered pairs. Each pair stores separate nonnegative weights $w_{ij}^{+}$ and $w_{ij}^{-}$, counting positive/nonnegative-label and negative-label interactions respectively. Repeated interactions are retained through aggregation; self-loops and invalid records are removed. Direction and time are retained separately in the directed interaction export.

$$w_{ij}=w_{ij}^{+}+w_{ij}^{-},\quad d_i^s=\sum_j w_{ij}^s,\quad M^s=\sum_{i<j}w_{ij}^s,\quad s\in\{+,-\}.$$

Let $M=M^++M^-$ and $d_i=d_i^++d_i^-$. A partition assigns each node a community $c_i$.

## 2. Signed modularity objective

For community $a$, define volume $V_a^s=\sum_{i:c_i=a}d_i^s$ and total internal layer weight $I^s=\sum_{i<j:c_i=c_j}w_{ij}^s$.

$$Q^s=\frac{I^s}{M^s}-\sum_a\left(\frac{V_a^s}{2M^s}\right)^2.$$

$$Q_s=\frac{M^+Q^+-M^-Q^-}{M}.$$

An empty layer contributes zero; if $M=0$, signed modularity is zero. Unsigned modularity uses total weights in the same single-layer expression. This is the objective implemented in `experiments/metrics.py`.

## 3. Boundary detection and core locking

$$e_i=\sum_j w_{ij}\mathbf{1}[c_i\ne c_j],\qquad \beta_i=\begin{cases}e_i/d_i&d_i>0\\0&d_i=0.\end{cases}$$

$$B=\{i:\beta_i>\tau\},\qquad K=\{i:\beta_i\le\tau\}.$$

Default threshold $\tau=0.35$. Boundary membership is computed once from the input partition. The induced subgraph contains only edges with both endpoints in $B$. Core labels remain unchanged during the basic refinement stage; advanced merging before this stage may change the initial community structure. If $B$ is empty, return immediately.

## 4. Localized graph attention

The structural feature vector is

$$x_i^{(0)}=[\log(1+d_i^+),\log(1+d_i^-),\log(1+d_i),\beta_i].$$

Each structural column is standardized over boundary nodes using population standard deviation plus $10^{-8}$. Twelve seeded standard-normal features are appended, producing 16 input dimensions. Edge attributes are $[\log(1+w_{ij}^+),\log(1+w_{ij}^-)]$. Each undirected local edge is supplied in both directions.

The implementation uses PyTorch Geometric `GATConv`: first layer has two heads of 16 channels each, concatenated, followed by ELU; attention dropout is 0.1. The second layer has one head and 32 output channels. Both layers accept two-dimensional edge attributes. Library-default self-loop behavior applies. A conceptual edge-aware attention expression for one head is

$$\alpha_{ij}=\operatorname{softmax}_{j\in\mathcal N(i)}\left(\operatorname{LeakyReLU}(a_l^TW_lx_i+a_r^TW_rx_j+a_e^TW_ee_{ij})\right).$$

This describes the library operator, not a separately implemented custom signed attention kernel. Positive and negative weights enter as edge features, not independent message-passing channels.

The final output is L2-normalized: $z_i=\operatorname{normalize}(h_i)$.

## 5. Training objective

For each original unordered boundary edge,

$$y_{ij}=\frac{w_{ij}^+}{w_{ij}},\quad \ell_{ij}=5z_i^Tz_j,\quad \omega_{ij}=\log(1+w_{ij}).$$

$$\mathcal L=\frac{1}{m_B}\sum_{(i,j)\in E_B}\omega_{ij}[\operatorname{softplus}(\ell_{ij})-y_{ij}\ell_{ij}].$$

Here $m_B$ counts original boundary edges, not duplicated message-passing arcs. The loss is weighted BCE with logits, averaged by edge count rather than sum of weights. Adam uses learning rate 0.005, weight decay 0.0001, default 30 epochs, seed 42 and four CPU threads. Training is skipped if attention is disabled or no local edges exist. This is edge-sign proportion reconstruction, not supervised community classification.

## 6. Attention-guided ordering and exact node gain

Compute fixed community centres from boundary embeddings only:

$$r_a=\sum_{i\in B:c_i=a}z_i,\quad \mu_a=r_a/\max(\|r_a\|_2,10^{-8}).$$

Process nodes in ascending confidence $z_i^T\mu_{c_i}$. Without embeddings, use a seeded random permutation. Centres and order remain fixed throughout the sweeps.

For moving node $i$ from $a$ to neighboring community $b$, define $w_{i,a}^s=\sum_{j:c_j=a}w_{ij}^s$. The implemented layer gain is

$$g^s=w_{i,b}^s-w_{i,a}^s-\frac{d_i^s(V_b^s-V_a^s+d_i^s)}{2M^s}.$$

For empty layers set $g^s=0$. This follows by expanding the two affected squared community volumes after subtracting $d_i^s$ from $a$ and adding it to $b$.

$$g=g^+-g^-,\qquad \Delta Q_s=g/M\quad(M>0).$$

Reject candidates with $g\le10^{-10}$. Among remaining candidates maximize

$$S(i,b)=g(1+0.25z_i^T\mu_b)$$

or $S=g$ without embeddings. The similarity multiplier is nonnegative (approximately 0.75 to 1.25), so it cannot override the positive-gain guard. Update community volumes immediately after each accepted move. At most five sweeps are performed, stopping earlier when no moves occur. The finite sweep cap does not guarantee a global or local optimum. The reported moved-node count measures final labels differing from original labels, not cumulative moves.

## 7. Advanced community merging

For distinct communities $a,b$, let $W_{ab}^s$ be their total connecting layer weight. The merge gain is

$$h^s=W_{ab}^s-\frac{V_a^sV_b^s}{2M^s},\quad h=h^+-h^-.$$

Empty layers contribute zero. For $M>0$, a single merge changes signed modularity by $h/M$. Sort candidates with $h>10^{-10}$ in descending order and greedily select disjoint pairs. Evaluate the entire trial partition; accept only if $Q_s^{trial}>Q_s^{current}+10^{-10}$. Stop on rejection, no candidates, or ten rounds. Then run localized attention refinement and accept it only if its modularity is at least the merged partition's modularity. Restore the initial labels if final modularity is below the initial value. These safeguards concern signed modularity, not every evaluation metric.

## 8. Coarse initialization and ablation

Multiplex Signed Leiden uses positive and negative layer coefficients $M^+/M$ and $-M^-/M$ respectively, omitting empty layers. Coarse experiments use one or two optimizer iterations and seed 42. Both attention configurations receive copies of the same initial partition. The script checks $Q_s^{final}-Q_s^{initial}\ge-10^{-9}$.

Absolute improvement is $Q_s^{final}-Q_s^{initial}$; reference gap is $Q_s^{final}-Q_s^{reference}$. The converged reference is an empirical baseline, not a proven global optimum.

## 9. Evaluation metrics

Signed edge agreement:

$$A_s=\frac{\sum_{i<j:c_i=c_j}w_{ij}^++\sum_{i<j:c_i\ne c_j}w_{ij}^-}{M}.$$

Agreement is zero if $M=0$; disagreement is $1-A_s$ in the implementation.

Mean boundary ambiguity is $\bar\beta=\sum_i\beta_i/n$. The metric function reports boundary count and percentage using a fixed threshold of 0.35, independently of the refinement threshold.

For community $a$, let $v_a=\sum_{i:c_i=a}d_i$ and $cut_a=\sum_{i:c_i=a}e_i$. Conductance is

$$\phi_a=\frac{cut_a}{\min(v_a,2M-v_a)}.$$

Mean conductance averages only communities with positive denominator; otherwise it is undefined (`None`).

When ground-truth labels are supplied, the metric function calls scikit-learn NMI (arithmetic normalization) and adjusted Rand score. For partitions $U,V$, $\mathrm{NMI}=2I(U;V)/(H(U)+H(V))$ when the denominator is nonzero. With contingency counts $n_{ab}$ and marginal counts $r_a,t_b$, define $X=\sum_{ab}\binom{n_{ab}}2$, $R=\sum_a\binom{r_a}2$, $T_c=\sum_b\binom{t_b}2$, and $N=\binom n2$.

$$\mathrm{ARI}=\frac{X-RT_c/N}{(R+T_c)/2-RT_c/N}.$$

Degenerate cases follow library conventions. The uploaded metric function does not implement classification accuracy; its exact computation requires inspecting `experiments/run_accuracy_evaluation.py`. Do not interpret Reddit modularity as ground-truth accuracy.

## 10. Complexity estimates and limitations

Let $b=|B|$, $m_B=|E_B|$, $k$ be the initial number of communities, $d$ the representative neural width, $T$ training epochs, $S\le5$ sweeps, and $P$ the number of adjacent community pairs. Boundary detection and extraction require linear scans in $n+m$. Sparse construction additionally incurs indexing/sorting costs. Label compaction by NumPy sorting costs up to $O(n\log n)$. Approximate localized neural training cost is $O(T(bd^2+(m_B+b)d))$ for fixed head count and edge-feature width, including self-loops. Centre construction costs $O((b+k)d)$ and ordering $O(b\log b)$. A conservative sweep bound is $O(Sm(1+\log k+d))$; only boundary adjacency lists are visited. Each merge round includes graph scans, candidate sorting $O(P\log P)$ and metric evaluation. Sparse graph storage is $O(n+m)$; local neural activations and centres add approximately $O((b+m_B+k)d)$ for fixed layer count. These are analytical estimates, not measured memory/runtime guarantees, and exclude external Leiden optimizer complexity and preprocessing dataframe overhead.

## 11. Implementation traceability

| Source | Formulation |
|---|---|
| `data/preprocess_dataset.py` | Graph construction |
| `proposed/shp_lar.py` | Boundary detection, GAT, loss, node gain |
| `proposed/shp_lar_advanced.py` | Merge gain and acceptance safeguards |
| `experiments/run_coarse_refinement.py` | Coarse initialization and ablation |
| `experiments/metrics.py` | Modularity and evaluation metrics |

The mathematical descriptions are derived from the five supplied source files. No code changes or new experiments are required for this documentation phase. Attention is a heuristic for ordering and ranking beneficial moves, not a guarantee of superior modularity or runtime. Empirical claims must be supported by the saved experiment outputs.
