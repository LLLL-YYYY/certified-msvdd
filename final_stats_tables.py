"""Post-run tables and vector figures from validated logs only."""
import json,csv,statistics,math
from pathlib import Path
import numpy as np
p=Path('manuscript_draft05');summary=json.load(open('panel_summary.json'));S=summary['panel']
expected={'A':32,'B':8,'C':18,'D':16,'E':8,'F':8,'G':8}
assert all(S[k]['n']==v for k,v in expected.items()) and not summary['incomplete']
assert S['A']['padded']['n']==8 and all(S[k]['projection']['n']==8 for k in 'EFG')
def fmt(x):return f'{100*x:.2f}'
unique='ABCDEF';total=sum(S[k]['n']for k in unique);closed=sum(S[k]['candidate_relative_complete']for k in unique);refclosed=sum(S[k]['reference_numerical_complete']for k in unique);wins=sum(S[k]['gap_win']for k in unique);ties=sum(S[k]['gap_tie']for k in unique);loss=sum(S[k]['gap_loss']for k in unique)
avg=sum(S[k]['n']*S[k]['candidate_gap_mean']for k in unique)/total;refavg=sum(S[k]['n']*S[k]['reference_gap_mean']for k in unique)/total
tex=r'''
\subsection{Sensitivity to the penalty and number of spheres}
Panel D tests the endpoints of each original real-data regularization grid, keeping the first training repetition and two spheres fixed. For Glass and Ionosphere, the lower endpoint is the smallest grid value for which the full kernel cardinality condition is feasible. In Panel E the first repetitions of the original synthetic data are used with four spheres, both $C=0.1$ and $0.2$, and the published bandwidth-grid value $0.25$. Panel F uses the original complete real-data first repetitions with four spheres and $C=0.1$. These are fixed optimization settings rather than validation-selected operating points. All comparisons use the same eight-second search allowance.

\begin{table}[htbp]
\centering
\caption{Parameter sensitivity and four-sphere extension. Each row is a separate same-model matched experiment.}
\label{tab:extension}
\begin{tabular}{lrrrrr}\toprule
Panel & $N$ & \multicolumn{2}{c}{Closed} & \multicolumn{2}{c}{Mean gap (\%)}\\
 & & Proposed & Ref. & Proposed & Ref.\\\midrule
'''
for k in 'DEF':
 x=S[k];tex+=f"{k} & {x['n']} & {x['candidate_relative_complete']} & {x['reference_numerical_complete']} & {fmt(x['candidate_gap_mean'])} & {fmt(x['reference_gap_mean'])} "+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}\end{table}

'''
tex+=f"Across Panels A--F, the {total} distinct matched configurations yield {wins} smaller gaps, {ties} ties and {loss} larger gaps relative to the generic conic formulation. The mean gaps are {fmt(avg)}\\% and {fmt(refavg)}\\%, with {closed} strict proposed closures and {refclosed} reference solver-reported optimal solutions. "
if sum(S[k]['candidate_relative_complete']for k in 'EF')==0:
 tex+="The four-sphere cases remain unresolved at this budget, even though the bound improvements reduce their optimality gaps. "
else:tex+=f"The four-sphere panels reach the interval target on {sum(S[k]['candidate_relative_complete']for k in 'EF')} of 16 cases. "
tex+=r"The profile representation becomes more expensive as the number of spheres and feasible cardinality vectors increase. Figure~\ref{fig:cdfgaps} separates the two-group configurations from the higher-group configurations; unresolved cases remain part of the empirical distribution."
tex+=r'''
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{gap_cdf.pdf}
\caption{Empirical distribution of normalized optimality gaps on the 90 distinct matched configurations. The vertical line is the $10^{-6}$ strict relative target. Reference bounds are numerical solver bounds.}
\label{fig:cdfgaps}
\end{figure}

\subsection{Component comparisons}
The eight-second Phase03 comparison isolates joint mass choices from uniform-profile bounds on the original first repetitions. The 24-second conditional core comparison uses the three designated Iris, BCWO and Segment training sets; projected minimum-cardinality completion is evaluated separately as a fresh 24-second run on the two large designated instances. The repeated three-sphere Panel G is a development ablation of the generalized projected solver on the same model and data as Panel B, not an independent additional data panel.

\begin{table}[htbp]\centering
\caption{Conditional core and projection ablations, mean normalized gap (\%). Lower is better. All rows preserve their original matched budget.}
\begin{tabular}{lrrr}\toprule
Comparison & $N$ & Earlier & New\\\midrule
'''
u=list(map(json.loads,open('profile_mass_results.jsonl')));u=list(zip(u[::2],u[1::2]));v=list(map(json.loads,open('conditional_core_table_results.jsonl')));v=list(zip(v[::2],v[1::2]))
tex+=f"Uniform to joint mass (8 s) & 8 & {fmt(statistics.mean(x['gap']for x,y in u))} & {fmt(statistics.mean(y['gap']for x,y in u))} "+r'\\'+'\n'
tex+=f"Joint mass to core (24 s) & 3 & {fmt(statistics.mean(x['gap']for x,y in v))} & {fmt(statistics.mean(y['gap']for x,y in v))} "+r'\\'+'\n'
for k in 'EFG':
 x=S[k];y=x['projection'];tex+=f"Profile to projection ({k}, 8 s) & 8 & {fmt(x['candidate_gap_mean'])} & {fmt(y['candidate_gap_mean'])} "+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}\end{table}
'''
for k in 'EFG':
 x=S[k]['projection']['against_primary'];tex+=f"In Panel {k}, the generalized projection yields {x['wins']} smaller gaps, {x['ties']} ties and {x['losses']} larger gaps than the fresh profile control. "
tex+="The choice of search traversal is therefore kept explicit rather than selected retrospectively for every reported row."
p.joinpath('extension_results.tex').write_text(tex)
# Vector step CDF, same fixed datasets (G omitted).
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
font=Path('../font13/fonts/Times.TTF').resolve()
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Times New Roman'
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'legend.fontsize':7})
rows=[r for r in csv.DictReader(open('panel_summary_rows.csv'))if r['method']=='ours'and r['panel']in unique]
fig,ax=plt.subplots(1,2,figsize=(4.44,2.42),sharey=True)
for a,panel,title in [(ax[0],'ACD','Two spheres'),(ax[1],'BEF','Three or four spheres')]:
 rr=[r for r in rows if r['panel']in panel]
 for field,label,color,ls in [('candidate_gap','Certified method','#166f73','-'),('reference_gap','Conic reference','#828282','--')]:
  v=np.sort(np.clip([float(r[field])for r in rr],1e-8,1));a.step(np.r_[1e-8,v,1],np.r_[0,np.arange(1,len(v)+1)/len(v),1],where='post',label=label,color=color,ls=ls,lw=1.5)
 a.axvline(1e-6,color='#9d5435',ls=':',lw=.85);a.set_xscale('log');a.set_xlim(1e-7,1);a.set_ylim(0,1.02);a.set_title(f'{title} ($n={len(rr)}$ cases)');a.set_xlabel('Relative objective gap');a.grid(axis='y',alpha=.2)
ax[0].set_ylabel('Fraction of configurations');ax[0].legend(loc='lower right',frameon=False)
fig.tight_layout(pad=.5);fig.savefig(p/'gap_cdf.pdf',bbox_inches='tight');plt.close(fig)
print('unique',total,'wins',wins,'closed',closed,'refclosed',refclosed,'mean',avg,refavg)
