"""Print-ready figures from handoff 006 logged evidence (no recomputation)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'results/rag/analysis'
OUT = ROOT/'report/latex_template/figures'
COLORS = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#000000']
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'legend.fontsize':7,
                     'xtick.labelsize':7,'ytick.labelsize':7,'figure.facecolor':'white',
                     'axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    fig.tight_layout(pad=.5)
    fig.savefig(OUT/f'{name}.pdf')
    # PNG is QA evidence, kept under analysis, not an additional report figure.
    fig.savefig(BASE/f'{name}.png',dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d = json.loads((BASE/'score_scale/distributions.json').read_text())
    fig,ax = plt.subplots(figsize=(2.6,2.1))
    groups = ['all_docs','top_100','top_10','top_1','relevant']
    for j,enc in enumerate(('enc_a','enc_b')):
        x=np.arange(5)+(.12 if j else -.12)
        center=np.array([d[enc][g]['q50'] for g in groups])
        lo=np.array([d[enc][g]['q5'] for g in groups]); hi=np.array([d[enc][g]['q95'] for g in groups])
        ax.errorbar(x,center,yerr=[center-lo,hi-center],fmt='o' if j==0 else 's',ms=3,lw=1,color=COLORS[j],label=enc.replace('_',' '))
    ax.set_xticks(range(5),['All','Top\n100','Top\n10','Top\n1','Rel.'])
    ax.set_ylabel('Query-document cosine'); ax.set_ylim(0,1)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=2); ax.grid(axis='y',alpha=.15)
    save(fig,'mech_scores')
    rows=json.loads((BASE/'order/aggregate.json').read_text())
    fig,axs=plt.subplots(2,1,figsize=(2.6,3.7),sharex=True,sharey=True)
    for ax,order in zip(axs,('length','cluster')):
        for j,(strategy,label) in enumerate([('old_only','Old'),('new_only','New'),('naive_mix','Raw'),('calibrated_mix','Top-500 z'),('tailz_mix','Tail z'),('rrf_dual','RRF')]):
            r=sorted([x for x in rows if x['order']==order and x['strategy']==strategy],key=lambda x:x['f'])
            x=[v['f'] for v in r]; y=[v['metrics']['NDCG@10']['mean'] for v in r]
            ax.plot(x,y,color=COLORS[j],label=label,ls=['--',':','-.','--','-',':'][j],lw=1.1,marker='o' if strategy=='tailz_mix' else None,ms=2)
            ax.fill_between(x,[v['metrics']['NDCG@10']['seed_min'] for v in r],[v['metrics']['NDCG@10']['seed_max'] for v in r],color=COLORS[j],alpha=.10)
        ax.set_title(order.capitalize(),fontsize=8); ax.set_ylabel('NDCG@10'); ax.grid(alpha=.15); ax.set_ylim(0,.6)
    axs[0].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.52),columnspacing=.6,handlelength=1.3)
    axs[-1].set_xlabel('Requested migrated fraction'); axs[-1].set_xticks([0,.25,.5,.75,1])
    save(fig,'order_robustness')
    rows=json.loads((BASE/'sensitivity/aggregate.json').read_text())
    fig,ax=plt.subplots(figsize=(2.6,2.1))
    for j,frac in enumerate((.005,.01,.02,.05,.1)):
        r=sorted([x for x in rows if x['tail_frac']==frac],key=lambda x:x['f'])
        ax.plot([v['f'] for v in r],[v['metrics']['NDCG@10']['mean'] for v in r],label=f'{frac:g}'+(' (frozen)' if frac==.05 else ''),
                color=COLORS[j],ls=['--',':','-.','-','--'][j],lw=1.3 if frac==.05 else .8,marker='o' if frac==.05 else None,ms=2)
    ax.set_xlabel('Migrated fraction'); ax.set_ylabel('NDCG@10'); ax.set_ylim(.35,.52); ax.grid(alpha=.15)
    ax.legend(frameon=False,ncol=2,columnspacing=.6,handlelength=1.4,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,'tailfrac_sensitivity')

if __name__=='__main__':main()
