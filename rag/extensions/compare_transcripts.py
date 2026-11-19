"""Compare transcripts from our CUDA kernels (ASR_CUDA=all) with the PyTorch reference (ASR_CUDA=none)."""
import json, re, sys, pathlib
import numpy as np

# Lower case, punctuation removed (apostrophes kept), split into words
def norm(t): return re.sub(r"[^a-z0-9' ]", ' ', t.lower()).split()

# Word-level edit distance (insertions, deletions, substitutions), keeping one row of the table
def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]

T = pathlib.Path('results/rag/transcripts'); out = {}  # paths are relative to the repo root
for split in ['practice', 'dev']:
    ours = {r['query_id']: r for r in map(json.loads, open(T / f'{split}_asr-all.jsonl'))}
    ref = {r['query_id']: r for r in map(json.loads, open(T / f'{split}_asr-none.jsonl'))}
    assert set(ours) == set(ref)  # both runs must cover the same queries
    err = words = exact = 0; diffs = []
    for q in sorted(ours):
        a, b = norm(ours[q]['transcript']), norm(ref[q]['transcript'])
        e = edits(a, b); err += e; words += len(b); exact += (a == b)
        if e: diffs.append({'query_id': q, 'ours': ours[q]['transcript'], 'pytorch': ref[q]['transcript'], 'word_edits': e})
        
    # Same query order in both arrays, so ms_o / ms_r gives per-query ratios
    ms_o = np.array([ours[q]['asr_ms'] for q in ours]); ms_r = np.array([ref[q]['asr_ms'] for q in ours])
    
    # WER pools all edits over all PyTorch words, rather than averaging per query
    out[split] = {'queries': len(ours), 'exact_match_rate': exact / len(ours), 'wer_ours_vs_pytorch': err / words,
                  'ours_asr_ms_median': float(np.median(ms_o)), 'pytorch_asr_ms_median': float(np.median(ms_r)),
                  'ours_asr_ms_mean': float(ms_o.mean()), 'pytorch_asr_ms_mean': float(ms_r.mean()),
                  'median_ratio_ours_over_pytorch': float(np.median(ms_o / ms_r)), 'differing': diffs}
    print(f"{split}: {len(ours)} queries, exact {exact}/{len(ours)} ({exact/len(ours):.1%}), WER {err/words:.2%}, "
          f"ASR median ours {np.median(ms_o):.0f} ms vs PyTorch {np.median(ms_r):.0f} ms (median ratio {np.median(ms_o/ms_r):.2f})")

# Optional argument: a folder re-transcribed with the hand-in kernels, checked against both caches above
if len(sys.argv) > 1:
    F = pathlib.Path(sys.argv[1])
    for split in ['practice', 'dev']:
        final = {r['query_id']: r for r in map(json.loads, open(F / f'{split}_asr-all.jsonl'))}
        ours = {r['query_id']: r for r in map(json.loads, open(T / f'{split}_asr-all.jsonl'))}
        ref = {r['query_id']: r for r in map(json.loads, open(T / f'{split}_asr-none.jsonl'))}
        assert set(final) == set(ours)
        ms_f = np.array([final[q]['asr_ms'] for q in final])
        out[split]['final_kernels'] = {
            'source': F.name, 'queries': len(final),
            'exact_match_rate_vs_initial_kernels': float(np.mean([norm(final[q]['transcript']) == norm(ours[q]['transcript']) for q in final])),
            'exact_match_rate_vs_pytorch': float(np.mean([norm(final[q]['transcript']) == norm(ref[q]['transcript']) for q in final])),
            'asr_ms_median': float(np.median(ms_f)), 'asr_ms_mean': float(ms_f.mean())}
        print(f"{split} (hand-in kernels): exact vs initial {out[split]['final_kernels']['exact_match_rate_vs_initial_kernels']:.1%}, "
              f"vs PyTorch {out[split]['final_kernels']['exact_match_rate_vs_pytorch']:.1%}, ASR median {np.median(ms_f):.0f} ms")

dest = pathlib.Path('results/rag/analysis/asr_agreement/summary.json')
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=2))

# Show a few differing dev transcripts, if any
for d in out['dev']['differing'][:6]: print('  ours:', d['ours'], '\n  torch:', d['pytorch'])
