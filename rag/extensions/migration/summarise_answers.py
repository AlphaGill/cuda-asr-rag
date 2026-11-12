"""Summarise judged dev answers per configuration: means, paired bootstrap vs baseline, generation cost.
Run from the repository root after evaluate_answers.py has written results/rag/judge/dev_<config>/."""
import json, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from core import bootstrap_difference

CONFIGS = ['old_only_f0', 'new_only_f1', 'tailz_mix_f0.5', 'naive_mix_f0.5', 'naive_mix_f0.9']
DIMS = ['correctness', 'grounding', 'completeness', 'normalised_answer_score']
OUT = pathlib.Path('results/rag/analysis/answers')

def load(config):
    judged = {r['query_id']: r for r in map(json.loads, open(f'results/rag/judge/dev_{config}/answer_judge_per_query.jsonl'))}
    cands = {r['query_id']: r for r in map(json.loads, open(f'results/rag/answers/dev_{config}.jsonl'))}
    summary = json.load(open(f'results/rag/judge/dev_{config}/answer_judge_summary.json'))
    return judged, cands, summary

base_j, _, _ = load('old_only_f0')
qids = sorted(base_j)
result = {}
for c in CONFIGS:
    j, cand, summ = load(c)
    assert sorted(j) == qids, c
    row = {'judge_model': summ['judge_model'], 'repeats': summ['repeats'], 'queries': summ['queries'], 'coverage': summ['coverage']}
    for d in DIMS:
        v = [j[q][d] for q in qids]; b = [base_j[q][d] for q in qids]
        row[d] = {'mean': float(np.mean(v)), 'difference_vs_old_only': bootstrap_difference(v, b)}
    t = [cand[q]['timing'] for q in qids]
    gen = np.array([x['generation_ms'] for x in t]); pt = np.array([x.get('prompt_tokens') or np.nan for x in t])
    ct = np.array([x.get('completion_tokens') or np.nan for x in t])
    row['generation_ms'] = {'median': float(np.median(gen)), 'p95': float(np.percentile(gen, 95))}
    row['prompt_tokens'] = {'median': float(np.nanmedian(pt)), 'mean': float(np.nanmean(pt))}
    row['completion_tokens'] = {'median': float(np.nanmedian(ct))}
    # Fraction of answers declaring the evidence insufficient (simple lexical check, reported as indicative only).
    row['says_insufficient'] = float(np.mean([('insufficient' in cand[q]['answer'].lower()) or ('does not provide' in cand[q]['answer'].lower()) or ('not contain' in cand[q]['answer'].lower()) for q in qids]))
    result[c] = row
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'answers_summary.json').write_text(json.dumps(result, indent=2))
for c, r in result.items():
    d = r['normalised_answer_score']['difference_vs_old_only']
    print(f"{c:16s} corr {r['correctness']['mean']:.2f} ground {r['grounding']['mean']:.2f} compl {r['completeness']['mean']:.2f} "
          f"norm {r['normalised_answer_score']['mean']:.3f} diff {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] "
          f"gen_med {r['generation_ms']['median']:.0f}ms ptok {r['prompt_tokens']['median']:.0f} insuff {r['says_insufficient']:.2f}")
