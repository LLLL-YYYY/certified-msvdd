# Phase 05 — rigorous minimum-cardinality completion certificates

Research objective selected by the user: a mathematical global-optimization contribution for the 2026 PR MSVDD problem, not a claim of improved anomaly-classification accuracy. Existing Phase04 identity audit remains separate and unchanged.

## 1. Dual and partition equivalence

Let (D_{ih}=\|\phi_i-\phi_h\|^2), (C>0), and let (F(S)) denote the optimal single soft-ball value on a fixed assigned subset (S). Write
$$
F(S)=\min_{c\in\mathcal H, R\ge0,\xi\ge0}\{R+C\sum_{i\in S}\xi_i:\|\phi_i-c\|^2\le R+\xi_i\}.
$$
For any vector (0\le a_i\le C) on (S), (m=\sum_i a_i\le1), the weak-duality lower bound is
$$
V(a)=\frac{1}{m}\sum_{i<h}a_i a_h D_{ih},\quad V(0)=0.
$$
Proof: multiply each distance inequality by (a_i), sum, use (R\ge0) and (\xi_i\ge0); then minimize the weighted sum of squared distances at its weighted mean. Convex Slater strong duality gives equality in the maximum for nonempty S. The pair form is homogeneous in the total mass, so an optimal dual may be scaled to (\min(1,C|S|)). For the published K-MSVDD feasible partitions, (k=\lceil1/C\rceil) is required for every group, hence unit mass can be attained. The normalized weights then satisfy the paper's kernel restrictions. In unrestricted geometry a small group may require mass <1; a zero squared radius and its mean are optimal when (C|S|<1). These are different models, not interchangeable scores.

The paper's Sec. 3.4 (9) explicitly imposes the count restriction; the paper's Theorem 3.1 is equivalence within the restricted feature-space formulation. See MODEL_IDENTITY_AUDIT_CN.md (eight independent feasible upper replays and stronger same-model comparator).

## 2. Cardinality-completion projection

For a partial disjoint allocation (I_1,\dots,I_p), let (U) contain every unassigned original observation (including those outside a selected core), and (r_j=(k-|I_j|)_+). Every completion with the same full feasible constraints contains a disjoint selection (J_j\subseteq U), (|J_j|=r_j), for each deficient group. If (r_j>0), the set (I_j\cup J_j) has exactly k points, and (a_i=1/k\le C) defines a feasible unit-mass dual. If (r_j=0), keep any valid lower bound on (F(I_j)).

Define (P_i(r)=\sum\) of the r smallest distances from i to U including its own zero. For (i\in J_j), the sum of distances to J_j is at least (P_i(r_j)). Thus
$$
F(S_j)\ge \frac{\sum_{u<v\in I_j}D_{uv}}{k^2}
+\sum_{i\in J_j}\frac{\sum_{h\in I_j}D_{ih}+P_i(r_j)/2}{k^2}
$$
for each deficient group. Minimize the sum of these costs subject to disjoint J_j of exact required size, leaving surplus U unassigned. The minimum is a lower bound on every full completion. For p=2 it is a three-class cardinality allocation problem; the third class has zero cost and exactly |U|-r_1-r_2 items. We use the exact capacity routine previously verified against independent exhaustive and integer implementations. If (sum_jr_j>|U|), the projected node is infeasible. If both groups already have k points the completion contribution reduces to the sum of subset bounds; no extra positive term is asserted.

When just one group needs exactly two points, the missing two-point variance term is minimized jointly:
$$
\frac{1}{k^2}\min_{i<h\in U}
(D_{ih}+\sum_{v\in I_j}(D_{iv}+D_{hv})+\sum_{u<v\in I_j}D_{uv}).
$$
This strengthens independently optimistic nearest rows at the same objective. With one missing point the row calculation is exact. Each expression uses the lower distance grid; floors in integer objective units are componentwise lower, and subsequent capacity minimization preserves validity. Final output is outward rounded. No assertion that the chosen heuristic weights or projected lower equals the optimum absent the certified interval.

### Projected search and accumulation

Branch on a chosen core's binary group allocations. An anchor fixes exchange symmetry. Stop branching at the core boundary, not at an arbitrary complete full partition; the lower bound charges required outside members as above. Each full feasible partition maps to one core leaf up to label exchange. The minimum of all open-node, closed and pruned-node lower bounds is a valid global lower bound. When a node is pruned by a tested feasible full upper U and tolerance eps, its actual lower value remains in the global accounting. Available full compatible upper witnesses are replayed with exact cap, unit mass and assignment support. Taking maximum over certified lower bounds from separately chosen cores and minimum over feasible upper bounds is valid; timings of such cumulative refinements must not be reported as a fresh equal-budget solve. Projected adaptive refinement chooses actual omitted training violations of a weakest leaf; all selection uses only training points, and validity does not depend on how the cores are chosen.

## 3. Overlap-separator budget (exploratory ablation)

Take two cores A,B, radius weight 1/2 each; per-observation slack coefficients are C on A∩B and 2C on private points. Restrict any full primal feasible solution to both cores. Their weighted objective sum charges each radius exactly once and each observed slack at most C. Therefore the weighted sum of the two soft-ball values is a valid lower bound. Optimize these core values over one common binary allocation of A∪B, preserving partial masks and feasible total occupancy interval. Shared separator labels must agree. This bounds at least the independent minima (modulo outward rounding). The implemented method enumerates each small core's feasible dual lower witnesses and combines tables over common allocation; independent 26,244 exact conditional checks, 19,593 strict improvements over independent unconditioned minima, zero contradictions. However the 24s equal-budget three-instance comparison did not improve the search globally; retain it as an exploratory method and do not select it as a demonstrated main runtime contributor.

## 4. Multi-group extension

The same unit-mass kernel partition decomposition works for (p=3). Enumerate all sorted feasible size profiles with each size≥k and all distinct assignments of the anchor-cluster size. Empty, equal-size group labels can be canonically ordered. Each state admits a joint capacity minimum over remaining membership labels. This uses the existing native ternary integer capacity implementation and conditional dual-mass witness family; no unrestricted-size leaves enter the full constrained kernel. Fraction enumeration tested 16 rational Hilbert cases, 9,128 feasible labelled partitions, zero contradictions; all intervals completed. See `kernel_multi_oracle.json`.

## 5. Prior-art scope and comparison (primary-source verification 2026-12-26)

| Work | Verified scope | Relation, what cannot be claimed |
|---|---|---|
| Blanco et al., Pattern Recognition 180 (2026), 114292, DOI 10.1016/j.patcog.2026.114292 ([published PDF](https://www.sciencedirect.com/science/article/pii/S0031320326012574/pdf#page=5)) | Joint multisphere soft-radius/slack MISOCO and kernel model, with minimum cardinality in kernel. | Direct same-problem target. Neither generic exact optimization nor the ordinary SVDD dual/kernelization is new. Compare certified intervals, not a smaller true optimum of the same feasible family. |
| Görnitz et al., IEEE TNNLS 29(9), 3994–4006 (2018), [publisher indexed abstract](https://pubmed.ncbi.nlm.nih.gov/28961127/) | ClusterSVDD connects multiple SVDD descriptions with k-means; heuristic alternating assignment/fit. | Relevant detection/heuristic baseline; no claim that all classification accuracy is improved. |
| Cavaleiro & Alizadeh, Operations Research Letters 50(3), 274–280 (2022), DOI 10.1016/j.orl.2022.02.007 ([publisher](https://www.sciencedirect.com/science/article/abs/pii/S0167637722000323)) | Exact subset branch-and-bound for minimum one-ball hard k-coverage. | Prior art for subset branching and geometry; different objective, one sphere, hard coverage; not a numerical same-model baseline. |
| Piccialli & Sudoso, Mathematical Programming (published DOI 10.1007/s10107-023-02021-8), [author manuscript](https://arxiv.org/abs/2209.08901) | Fixed-size sum-of-squares clustering, SDP branch-and-cut, pairwise branching and certified lower bounds. | Generic size profiles/certification not novel. Ordinary SSE differs from globally optimized capped soft-ball variances; uniform witnesses have SSE relation, nonuniform cap/completion generalized here. |
| Piccialli et al., SOS-SDP, [author manuscript](https://arxiv.org/abs/2104.11542) | Exact MSSC with SDP lower bounds and must/cannot-link B&B, real instances up to 4000. | Do not compare speed on different objective or imply generic exact clustering is new. |
| Banerjee, Bartal, Gottlieb, Hovav, AAAI 2025, DOI 10.1609/aaai.v39i15.33699, [author manuscript](https://arxiv.org/abs/2501.17708) | Fixed-parameter exact/approximate hard-radius and diameter, includes hard outliers/fairness and radius exponent >1. | Different objective and assumptions; does not establish our exact soft-ball solver's universal superiority. |
| Friggstad & Jamshidian, Algorithmica 88, 34 (2026), DOI 10.1007/s00453-026-01382-8; [author preprint](https://arxiv.org/abs/2412.16327) (earlier ESA 2022) | Hard-radius coverage and approximation ratios for sum of squared radii. | Distinguish continuous soft slacks and full global interval. Do not frame approximation ratios as directly comparable AUC or objective. |

The latest-source pass supports a **narrow** contribution: jointly conditional capped-dual mass extensions and exact projected cardinality completion, integrated with a verifiable anytime certificate. Prior art could still contain overlapping individual bounds; a full equation-level final audit of closest works and reference metadata is required before submission. No blanket "first exact solver" claim. 
