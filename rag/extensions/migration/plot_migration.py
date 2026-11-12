"""Dark, colour-blind-safe paper figures from aggregate.json."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    path = Path(path)
    result = json.loads(path.read_text())
    plt.style.use('dark_background')
    colours = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#FFFFFF']
    for metric in ('Recall@10', 'NDCG@10'):
        fig, ax = plt.subplots(figsize=(3.25, 2.65), layout='constrained')
        strategies = sorted({r['strategy'] for r in result['groups']})
        for i, strategy in enumerate(strategies):
            rows = sorted([r for r in result['groups'] if r['strategy'] == strategy], key=lambda r: r['f'])
            x = [r['f'] for r in rows]
            y = [r['metrics'][metric]['mean'] for r in rows]
            low = [r['metrics'][metric]['seed_min'] for r in rows]
            high = [r['metrics'][metric]['seed_max'] for r in rows]
            ax.plot(x, y, label=strategy, color=colours[i % len(colours)], lw=1.1, marker='.', ms=3)
            ax.fill_between(x, low, high, color=colours[i % len(colours)], alpha=.14)
        ax.set(xlabel='Migrated fraction f', ylabel=metric, xlim=(0, 1))
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.grid(alpha=.18)
        ax.legend(fontsize=5.3, loc='best')
        if result['smoke']:
            ax.set_title('SMOKE - not for reporting', fontsize=8)
        fig.savefig(path.parent / (metric.replace('@', '_at_') + '.pdf'), facecolor=fig.get_facecolor())
        fig.savefig(path.parent / (metric.replace('@', '_at_') + '.png'), dpi=180, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('aggregate', type=Path)
    plot(ap.parse_args().aggregate)
