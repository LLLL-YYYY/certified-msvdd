"""Vector journal plots. All empirical marks derive from archived results.
The worked example is defined here analytically; it is not an experiment.
Run in the manuscript directory: python journal_figures.py.
"""
from pathlib import Path
import csv, json, itertools
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, PercentFormatter
from matplotlib import colors
from matplotlib.patches import Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'], 'mathtext.fontset':'stix',
 'font.size':9, 'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,'lines.linewidth':1.15,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'savefig.facecolor':'white','figure.facecolor':'white'})
BLUE='#236B8E'; ORANGE='#B85B35'; DARK='#27323B'; GRAY='#777D82'
def tag(ax,t): ax.text(-.08,1.06,t,transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')
def save(fig,n):
 fig.savefig(OUT/(n+'.pdf'),bbox_inches='tight',pad_inches=.05)
 fig.savefig(OUT/(n+'.png'),dpi=400,bbox_inches='tight',pad_inches=.05)
 plt.close(fig)

# Analytic example: k=3, I1 has 1 point, I2 has 2 points, so d=(2,1).
P=np.array([[0,0],[4,1],[4,2],[1,0],[1,1],[3,1],[3,2],[6,0]],dtype=int)
I=[[0],[1,2]]; U=list(range(3,8)); k=3; d=[2,1]
D=((P[:,None,:]-P[None,:,:])**2).sum(2)
a=[sum(Fraction(int(D[u,v]),k*k) for u,v in itertools.combinations(S,2)) for S in I]
B=[[Fraction(2*sum(int(D[u,v]) for u in S)+sum(sorted(int(D[v,w]) for w in U)[:di]),2*k*k) for v in U] for S,di in zip(I,d)]
B.append([Fraction(0) for v in U])
best=None
for t in itertools.product(range(3),repeat=len(U)):
 if [t.count(j) for j in range(3)]!=[2,1,2]: continue
 val=sum(B[j][i] for i,j in enumerate(t))
 if best is None or (val,t)<best: best=(val,t)
val,alloc=best; lower=sum(a)+val
fig,axs=plt.subplots(1,2,figsize=(6.4,2.7),gridspec_kw={'width_ratios':[1.15,1]},layout='constrained')
ax=axs[0];tag(ax,'(a)')
ax.scatter(*P[I[0]].T,marker='s',s=36,c=BLUE,label=r'Fixed $I_1$')
ax.scatter(*P[I[1]].T,marker='^',s=42,c=ORANGE,label=r'Fixed $I_2$')
for i,v in enumerate(U):
 ax.scatter(*P[v],s=40,marker='o',facecolor='white',edgecolor=DARK,lw=1)
 ax.annotate(f'$u_{i+1}$',P[v],xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
ax.scatter([],[],s=40,facecolor='white',edgecolor=DARK,label='Unassigned')
ax.set(xlabel='$x_1$',ylabel='$x_2$',xlim=(-.8,6.8),ylim=(-.55,2.75),xticks=range(7),yticks=[0,1,2])
ax.set_aspect('equal');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.39),ncol=3,frameon=False,fontsize=7.5,handletextpad=.3,columnspacing=.65)
ax=axs[1];tag(ax,'(b)')
arr=np.array(B,dtype=float)
im=ax.imshow(arr,aspect='auto',cmap='Greys',vmin=0,vmax=max(arr.max(),1))
for j in range(3):
 for i in range(len(U)):
  ax.text(i,j,str(B[j][i]),ha='center',va='center',fontsize=8,color='white' if arr[j,i]>.68*arr.max() else DARK)
  if alloc[i]==j:ax.add_patch(Rectangle((i-.48,j-.48),.96,.96,fill=False,edgecolor=BLUE,lw=2))
ax.set(xticks=range(len(U)),xticklabels=[f'$u_{j+1}$' for j in range(len(U))],
 yticks=[0,1,2],yticklabels=['$I_1$ (2)','$I_2$ (1)','Unused (2)'])
ax.set_xlabel('Unassigned observations')
ax.set_title(r'$L_{\mathrm{pad}}='+str(lower)+r'$',pad=5)
for spine in ax.spines.values():spine.set_visible(False)
save(fig,'fig_cardinality_example')

# Matched 90 configuration ordinary gap: primary specified rows only.
rows=[r for r in csv.DictReader((ROOT/'panel_summary_rows.csv').open()) if r['panel'] in 'ABCDEF' and r['method']=='ours']
assert len(rows)==90 and len({(r['panel'],r['dataset'],r['rep'],r['level'],r['C'],r['p']) for r in rows})==90
x=np.array([float(r['reference_gap']) for r in rows]);y=np.array([float(r['candidate_gap']) for r in rows])
assert np.all(x>y) and np.sum(y<=1e-6)==40
assert abs(x.mean()-.9376786)<1e-6 and abs(y.mean()-.1272408)<1e-6
assert np.all(x>0) and np.all(y>0)
fig,axs=plt.subplots(1,2,figsize=(6.4,2.9),layout='constrained')
ax=axs[0];tag(ax,'(a)')
for arr,col,ls,lbl in [(y,BLUE,'-','Proposed'),(x,ORANGE,'--','Conic reference')]:
 order=np.sort(arr);ax.step(np.r_[1e-8,order,1.1],np.r_[0,np.arange(1,len(arr)+1)/len(arr),1],where='post',color=col,ls=ls,label=lbl)
ax.axvline(1e-6,color=GRAY,ls=':',lw=1,label=r'$10^{-6}$ target')
ax.set(xscale='log',xlim=(1e-8,1.1),ylim=(0,1.04),xlabel='Relative optimality gap',ylabel='Empirical cumulative fraction')
ax.set_xticks([1e-8,1e-6,1e-4,1e-2,1]);ax.xaxis.set_major_formatter(LogFormatterMathtext());ax.legend(frameon=False,loc='upper left',fontsize=7.5)
ax=axs[1];tag(ax,'(b)')
for p,mark,col in [(2,'o',BLUE),(3,'^',ORANGE),(4,'s',DARK)]:
 m=np.array([int(r['p'])==p for r in rows]);ax.scatter(x[m],y[m],s=19,alpha=.78,marker=mark,facecolor='none',edgecolor=col,lw=.85,label=f'$p={p}$')
ax.plot([.60,1.02],[.60,1.02],color=GRAY,ls='--',lw=.8)
ax.axhline(1e-6,color=GRAY,ls=':',lw=.8)
ax.set(yscale='log',xlim=(.60,1.02),xticks=[.6,.7,.8,.9,1.0],ylim=(1e-8,1.2),xlabel='Conic reference gap',ylabel='Proposed gap')
ax.set_yticks([1e-8,1e-6,1e-4,1e-2,1]);ax.yaxis.set_major_formatter(LogFormatterMathtext());ax.legend(frameon=False,loc='lower left',fontsize=7.5)
save(fig,'gap_cdf')

# Eight full-size linear master controls, and eight independently verified cumulative target widths.
data=json.load((ROOT/'reviewer_benders_summary.json').open())
ledger=json.load((ROOT/'proof_ledger_release_summary.json').open())
assert data['n']==8 and data['wins']==8 and data['candidate_complete']==6 and data['upper_replay_count']==16
assert ledger['complete_prefix_covers']==8 and ledger['total_closed']==48065
ds=[r['dataset'] for r in data['rows']]
by={r['dataset']:r for r in ledger['rows']}
names={d:d.title() for d in ds};names['BCWO']='BCWO'
lab=[names[d] for d in ds];inds=np.arange(8)
fig,axs=plt.subplots(1,2,figsize=(6.4,3.05),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
ax=axs[0];tag(ax,'(a)')
for i,r in enumerate(data['rows']):
 a0=r['candidate_gap'];b0=r['reference_gap'];assert 0<a0<b0
 ax.plot([a0,b0],[i,i],color='#C0C3C5',lw=1,zorder=1)
 ax.scatter(a0,i,marker='o',color=BLUE,s=24,zorder=2)
 ax.scatter(b0,i,marker='s',facecolor='white',edgecolor=ORANGE,s=27,zorder=2)
ax.scatter([],[],marker='o',c=BLUE,label='Proposed')
ax.scatter([],[],marker='s',facecolor='white',edgecolor=ORANGE,label='Linear reference')
ax.axvline(1e-6,color=GRAY,ls=':',lw=.9)
ax.set(xscale='log',xlim=(1e-7,1.2),yticks=inds,yticklabels=lab,xlabel='Common-upper gap')
ax.set_xticks([1e-7,1e-5,1e-3,1e-1,1]);ax.xaxis.set_major_formatter(LogFormatterMathtext());ax.invert_yaxis();ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.31),ncol=2,fontsize=7.5)
ax=axs[1];tag(ax,'(b)')
w=np.array([by[d]['relative_width']*1e7 for d in ds]);assert np.all(w<10)
ax.barh(inds,w,color=BLUE,height=.47)
ax.axvline(10,color=GRAY,ls=':',lw=1)
ax.set(xlim=(0,10.6),yticks=inds,yticklabels=lab,xlabel=r'Verified width ($10^{-7}$)')
ax.invert_yaxis();ax.set_xticks([0,2,4,6,8,10])
save(fig,'fig_full_certificates')

# Optional data-only graphical abstract, rendered entirely from archived numerical records.
fig,axs=plt.subplots(1,3,figsize=(10.4,4.1),layout='constrained')
ax=axs[0];ax.bar([0,1],[100*x.mean(),100*y.mean()],color=[ORANGE,BLUE],width=.65)
ax.set(xticks=[0,1],xticklabels=['Conic\nreference','Proposed'],ylim=(0,107),ylabel='Mean relative gap (%)')
ax.set_title('90 matched configurations',fontweight='bold')
for i,v in enumerate([100*x.mean(),100*y.mean()]):ax.text(i,v+3,f'{v:.2f}%',ha='center',fontsize=10)
ax=axs[1];ax.bar([0,1],[100*data['reference_mean_gap'],100*data['candidate_mean_gap']],color=[ORANGE,BLUE],width=.65)
ax.set(xticks=[0,1],xticklabels=['Linear\nreference','Proposed'],ylim=(0,107),ylabel='Mean common-upper gap (%)')
ax.set_title('8 full-data configurations',fontweight='bold')
for i,v in enumerate([100*data['reference_mean_gap'],100*data['candidate_mean_gap']]):ax.text(i,v+3,f'{v:.2f}%',ha='center',fontsize=10)
ax=axs[2];ax.barh(inds,w,color=BLUE,height=.5);ax.axvline(10,color=GRAY,ls=':',lw=1);ax.set(yticks=inds,yticklabels=lab,xlim=(0,10.6),xlabel=r'Verified width ($10^{-7}$)');ax.invert_yaxis()
ax.set_title('8 cumulative certificates',fontweight='bold')
save(fig,'graphical_abstract')
print('90 matched cases; 40 strict closures; 8 open-MILP pairs; 8 proof ledgers; worked example lower =',lower)
