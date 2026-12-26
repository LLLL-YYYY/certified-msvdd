"""Build the reviewer stress subsection from complete, audited JSON only."""
from pathlib import Path
import json
s=json.load(open('reviewer_stress_summary.json'));replay=json.load(open('reviewer_stress_upper_replay.json'))
assert s['intended']==24 and s['all']['n']+len(s['unavailable_reference'])==24 and replay['count']==24 and replay['contradictions']==0
a=s['all']
f=lambda x:f"{100*x:.2f}"
tex=r'''\subsection{Strengthened conic solver under a larger search allowance}
We further evaluate whether the lower-bound advantage persists when the reference receives additional structural inequalities and more search time. The panel consists of eight original real-data sources for each of $p=2,3,4$ at five percent contamination and $C=0.1$. For two spheres we use the second training repetition, and for three and four spheres the first repetition, matching the corresponding earlier configurations. These are fresh searches on 24 previously examined configurations, not a new independent dataset sample. In addition to the shared epigraph, the numerical reference explicitly enforces $\sum_i z_{ji}\geq k$ and, for a fixed sparse graph of farthest pairs, the valid inequalities
\[
4 R_j+2\xi_i+2\xi_h\geq
D^-_{ih}G^{-1}(z_{ji}+z_{jh}-1).
\]
If both points belong to group $j$, the inequality follows from
$\|\phi_i-\phi_h\|^2\leq 2\|\phi_i-c_j\|^2+2\|\phi_h-c_j\|^2$; otherwise the right-hand side is nonpositive. The pairs are the union of the eight farthest neighbors selected per row. We provide the reference with the candidate's feasible incumbent in addition to its original warm start, and allow 24 search seconds, compared with eight for the proposed method. The numerical reference therefore receives a deliberately larger allowance. All comparisons use the same data and kernel scale.
'''
tex+=r'''\begin{table}[htbp]\centering
\caption{Stress comparison with unequal search allowances: proposed 8 s, strengthened reference 24 s. Gaps use the same proposed certified feasible upper bound.}
\label{tab:stress}\begin{tabular}{rrrrrr}
\toprule
$p$ & $N$ & \multicolumn{2}{c}{Mean gap (\%)} & \multicolumn{2}{c}{Mean total time (s)}\\
 & & Proposed & Ref. & Proposed & Ref.\\\midrule
'''
for p in ['2','3','4','all']:
 r=s[p];tex+=f"{p if p!='all' else 'All'} & {r['n']} & {f(r['candidate_gap_mean'])} & {f(r['reference_common_gap_mean'])} & {r['candidate_total_mean']:.2f} & {r['reference_total_mean']:.2f} "+r'\\'+'\n'
tex+=r'\bottomrule\end{tabular}\end{table}'+'\n'
if s['unavailable_reference']:
 tex+=f"The reference process did not return a numerical interval in {len(s['unavailable_reference'])} BCWO configurations (three and four spheres). The native numerical process failures and outer timeouts are retained in the reproducibility records. They are excluded from paired gap and timing averages, not counted as wins. All 24 candidate upper witnesses are retained. "
tex+=f"Among the {a['n']} matched numerical intervals, the proposed common-incumbent gap is smaller in {a['wins']} configurations, tied in {a['ties']}, and larger in {a['losses']}. The means are {f(a['candidate_gap_mean'])}\\% and {f(a['reference_common_gap_mean'])}\\%; the reference's mean gap using its own incumbent is {f(a['reference_native_gap_mean'])}\\%. The proposed method reaches the strict relative interval target in {a['strict']} configurations, while the reference reports {a['ref_optimal']} numerical optima. Of the {a['n']} additional incumbent transfers, {a['transfer_admitted']} were accepted by the solver; the remaining {a['nonadmitted_already_equal']} rejected transfers have the same objective value as their admitted original warm starts. "
tex+=f"Independent rational replay verifies all {replay['count']} proposed feasible upper witnesses. "
if a['interval_discrepancies']==0:tex+=r"No reference numerical interval contradicts a certified interval by more than $10^{-6}$ in absolute objective units. "
else:tex+=f"The retained records contain {a['interval_discrepancies']} numerical interval disagreements above the stated absolute tolerance; these require separate inspection. "
tex+="The experiment tests bound quality under a deliberately stronger numerical reference and does not establish a universal runtime ratio.\n"
Path('manuscript_draft06/reviewer_stress_results.tex').write_text(tex)
