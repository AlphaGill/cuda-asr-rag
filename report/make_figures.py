"""Report figures from logged results (light theme for print). Run from the repository root."""
import json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = pathlib.Path('report/latex_template/figures'); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .6, 'legend.frameon': False})
# Okabe-Ito colour-blind-safe palette
C = {'old_only': '#000000', 'tailz_mix': '#0072B2', 'calibrated_mix': '#009E73', 'rrf_dual': '#E69F00',
     'naive_mix': '#D55E00', 'mapped_query': '#CC79A7', 'dual_full': '#56B4E9'}
LABEL = {'old_only': 'enc_a only (baseline)', 'tailz_mix': 'tail-z mix (ours)', 'calibrated_mix': 'top-500 z mix',
         'rrf_dual': 'RRF of partitions', 'naive_mix': 'raw-cosine mix', 'mapped_query': 'mapped query (Procrustes)',
         'dual_full': 'two full indexes + RRF (2x memory)'}
r = json.load(open('results/rag/migration/dev_final/aggregate.json'))
def series(strategy, metric):
    g = sorted((x for x in r['groups'] if x['strategy'] == strategy), key=lambda x: x['f'])
    return [x['f'] for x in g], [x['metrics'][metric]['mean'] for x in g], g
new = next(x for x in r['groups'] if x['strategy'] == 'new_only')
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85), gridspec_kw={'width_ratios': [1, 1.15]})
metric = 'NDCG@10'
base = series('old_only', metric)[1][0]
for ax, strategies, zoom in [(axes[0], ['naive_mix', 'rrf_dual', 'mapped_query', 'calibrated_mix', 'old_only', 'tailz_mix'], False),
                             (axes[1], ['rrf_dual', 'calibrated_mix', 'old_only', 'tailz_mix'], True)]:
    for s_ in strategies:
        f, y, g = series(s_, metric)
        ax.plot(f, y, marker='o', ms=2.5, lw=1.6 if s_ == 'tailz_mix' else 1, color=C[s_], label=LABEL[s_],
                zorder=3 if s_ == 'tailz_mix' else 2, ls='--' if s_ == 'old_only' else '-')
        if s_ == 'tailz_mix' and zoom:
            lo = [base + x['metrics'][metric]['difference_vs_old_only']['ci95'][0] for x in g]
            hi = [base + x['metrics'][metric]['difference_vs_old_only']['ci95'][1] for x in g]
            ax.fill_between(f, lo, hi, color=C[s_], alpha=.15, lw=0, label='tail-z 95% CI (paired bootstrap)')
    ax.scatter([1.0], [new['metrics'][metric]['mean']], marker='*', s=45, color='#0072B2', zorder=4,
               label='enc_b only (target)' if zoom else None)
    ax.set_xticks([0, .1, .25, .5, .75, .9, 1]); ax.set_xticklabels(['0', '.1', '.25', '.5', '.75', '.9', '1'])
    ax.grid(axis='y', lw=.3, color='#cccccc')
    ax.set_xlabel('migration progress $f$')
axes[0].set_ylabel('dev NDCG@10'); axes[0].set_title('all strategies', fontsize=8)
axes[1].set_title('zoom near the baseline', fontsize=8); axes[1].set_ylim(.30, .45)
h0, l0 = axes[0].get_legend_handles_labels(); h1, l1 = axes[1].get_legend_handles_labels()
extra = [(h, l) for h, l in zip(h1, l1) if l not in l0]
fig.legend(h0 + [h for h, _ in extra], l0 + [l for _, l in extra], loc='upper center', ncol=3,
           bbox_to_anchor=(.5, 1.17), fontsize=6.5)
fig.tight_layout()
fig.savefig(OUT / 'migration_dev.pdf', bbox_inches='tight')
print('wrote', OUT / 'migration_dev.pdf')

# ---- Figure 2: mechanism (share of top-10 from the enc_b half) and non-random migration orders ----
share = json.load(open('results/rag/analysis/score_scale/partition_summary.json'))
order = json.load(open('results/rag/analysis/order/aggregate.json'))
fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.7), gridspec_kw={'width_ratios': [1, 1, 1]})
ax = axes[0]
fs = [0, .1, .25, .5, .75, .9, 1]
ax.plot(fs, fs, color='#999999', lw=.8, ls=':', label='size share $f$')
for s_ in ['naive_mix', 'rrf_dual', 'tailz_mix']:
    pts = sorted((x['f'], x['new_top10_share']) for x in share if x['strategy'] == s_)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=2.5, color=C[s_], lw=1.6 if s_ == 'tailz_mix' else 1)
ax.set_title('(a) share of top-10 from \\texttt{enc\\_b} half' if False else '(a) top-10 share from enc_b half', fontsize=7.5)
ax.set_xlabel('migration progress $f$'); ax.set_ylabel('fraction of top-10 slots')
ax.set_ylim(-.03, 1.03)
for ax, name, title in [(axes[1], 'length', '(b) shortest records first'), (axes[2], 'cluster', '(c) whole topic clusters')]:
    for s_ in ['naive_mix', 'rrf_dual', 'calibrated_mix', 'old_only', 'tailz_mix']:
        pts = sorted((x['f'], x['metrics']['NDCG@10']['mean']) for x in order if x['order'] == name and x['strategy'] == s_)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=2.5, color=C[s_],
                lw=1.6 if s_ == 'tailz_mix' else 1, ls='--' if s_ == 'old_only' else '-')
    ax.set_title(title, fontsize=7.5); ax.set_xlabel('migration progress $f$'); ax.set_ylim(.05, .45)
axes[1].set_ylabel('dev NDCG@10')
for ax in axes:
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '.25', '.5', '.75', '1']); ax.grid(axis='y', lw=.3, color='#cccccc')
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=C[s_], lw=1.6 if s_ == 'tailz_mix' else 1, ls='--' if s_ == 'old_only' else '-', marker='o', ms=2.5)
           for s_ in ['tailz_mix', 'old_only', 'calibrated_mix', 'rrf_dual', 'naive_mix']] + [Line2D([], [], color='#999999', ls=':', lw=.8)]
labels = [LABEL[s_] for s_ in ['tailz_mix', 'old_only', 'calibrated_mix', 'rrf_dual', 'naive_mix']] + ['size share $f$']
fig.legend(handles, labels, loc='upper center', ncol=6, bbox_to_anchor=(.5, 1.1), fontsize=6.2, handlelength=1.6, columnspacing=.8)
fig.tight_layout(w_pad=.6)
fig.savefig(OUT / 'mechanism_order.pdf', bbox_inches='tight')
print('wrote', OUT / 'mechanism_order.pdf')
