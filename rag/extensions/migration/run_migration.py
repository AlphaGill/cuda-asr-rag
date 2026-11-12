"""Reproducible representation-migration experiment; never imports ASR/ELM."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

# Fix CPU parallelism before importing numpy/torch; record the effective values.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from src.data import CourseData, load_jsonl
from src.encoder import LocalEncoder
from src.retriever import ExactDenseRetriever
from src.metrics import recall_at_k, mrr_at_k, ndcg_at_k
from core import (FRACTIONS, METRICS, Partition, StrategySearch, fit_map, normalise,
                  bootstrap_difference, corpus_clusters, migration_mask)
from costs import measure
from plot_migration import plot

PREFIX = 'Represent this sentence for searching relevant passages: '


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


class BEncoder:
    def __init__(self, prefix):
        model_path = ROOT / 'models/enc_b'
        if not (model_path / 'modules.json').exists():
            from huggingface_hub import snapshot_download
            snapshot_download('BAAI/bge-small-en-v1.5', local_dir=model_path,
                              ignore_patterns=['onnx/*', 'openvino/*', '*.onnx', '*.bin', '*.h5', '*.ot'])
        self.base = LocalEncoder(model_path, device='cpu')
        self.prefix = PREFIX if prefix else ''

    def encode(self, text):
        return self.base.encode(self.prefix + text)


def metrics(ranking, ids, rel):
    ranked = [ids[int(i)] for i in ranking]
    return {**{f'Recall@{k}': recall_at_k(ranked, rel, k) for k in (5, 10, 20, 100)},
            'MRR@10': mrr_at_k(ranked, rel, 10), 'NDCG@10': ndcg_at_k(ranked, rel, 10)}


def tune(a, b, qa, qb, qids, ids, qrels, seeds):
    """Small declared grid, NDCG@10 objective, practice only, fixed f=.5.

    All practice queries are used (five artificial ones in smoke). First grid
    item wins ties. This is tuning, not held-out evidence.
    """
    partitions = []
    for seed in seeds:
        mask = np.zeros(len(a), dtype=bool)
        mask[np.random.default_rng(seed).permutation(len(a))[:len(a)//2]] = True
        partitions.append((Partition(a, b, mask), mask))

    def score(rule, k=60, n=100, mapping=None, frac=.02):
        vals = []
        for partition, mask in partitions:
            w = fit_map(a[mask], b[mask], *mapping) if mapping else None
            for i, qid in enumerate(qids):
                query_b = normalise(qa[i] @ w) if w is not None else qb[i]
                ranking = partition.search(qa[i], query_b, rule, k, n, frac)
                vals.append(metrics(ranking, ids, qrels[qid])['NDCG@10'])
        return float(np.mean(vals))

    trials = []
    def choose(name, candidates, fn):
        scores = [fn(c) for c in candidates]
        trials.extend({'parameter': name, 'candidate': c, 'practice_ndcg10': s}
                      for c, s in zip(candidates, scores))
        return candidates[int(np.argmax(scores))]
    n = choose('calibration_top_n', [100, 500, 1000], lambda n: score('zscore', n=n))
    frac = choose('tail_frac', [.005, .01, .02, .05, .1], lambda f: score('tailz', frac=f))
    k = choose('rrf_k', [10, 60, 100], lambda k: score('rrf', k=k))
    mapping = choose('mapping', [('procrustes', .01), ('ridge', .001), ('ridge', .01), ('ridge', .1)],
                     lambda m: score('raw', mapping=m))
    rule = choose('mapped_merge', ['raw', 'zscore', 'tailz', 'rrf'],
                  lambda r: score(r, k=k, n=n, mapping=mapping, frac=frac))
    return {'calibration_top_n': n, 'tail_frac': frac, 'rrf_k': k, 'map_method': mapping[0],
            'ridge_lambda': mapping[1], 'mapped_merge': rule, 'trials': trials,
            'objective': 'mean practice NDCG@10 at f=0.5 over three migration seeds',
            'practice_query_ids': qids}


def aggregate(rows, qids):
    baseline = {r['query_id']: r for r in rows if r['strategy'] == 'old_only'}
    groups = []
    for strategy, f in sorted({(r['strategy'], r['f']) for r in rows}):
        selected = [r for r in rows if r['strategy'] == strategy and r['f'] == f]
        group = {'strategy': strategy, 'f': f, 'metrics': {}}
        for metric in METRICS:
            seed_means = [np.mean([r[metric] for r in selected if r['seed'] == seed])
                          for seed in sorted({r['seed'] for r in selected})]
            query_means = [np.mean([r[metric] for r in selected if r['query_id'] == qid]) for qid in qids]
            group['metrics'][metric] = {
                'mean': float(np.mean(seed_means)), 'seed_std': float(np.std(seed_means, ddof=1)),
                'seed_min': float(min(seed_means)), 'seed_max': float(max(seed_means)),
                'difference_vs_old_only': bootstrap_difference(query_means, [baseline[q][metric] for q in qids])}
        latencies = [r['search_ms'] for r in selected]
        group['search_latency'] = {'median_ms': float(np.median(latencies)),
                                   'p95_ms': float(np.percentile(latencies, 95)), 'runs': len(latencies)}
        group['index_vector_bytes'] = selected[0]['index_vector_bytes']
        group['map_bytes'] = selected[0]['map_bytes']
        group['fit_seconds_by_seed'] = {str(r['seed']): r['fit_seconds'] for r in selected}
        groups.append(group)
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['practice', 'dev'], default='practice')
    ap.add_argument('--transcripts', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tuning', type=Path, help='Required for dev: tuning.json from a real practice run')
    ap.add_argument('--bge-prefix', action='store_true')
    ap.add_argument('--order', choices=['random', 'length', 'cluster'], default='random')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--no-mps', action='store_true', help='Skip optional MPS re-embedding cost measurement')
    args = ap.parse_args()
    if args.threads < 1:
        ap.error('--threads must be positive')
    if args.smoke and (args.split != 'practice' or not args.out.resolve().is_relative_to(REPO/'collab/scratch/002')):
        ap.error('Smoke must use practice and an output below collab/scratch/002/')
    if not args.smoke and args.transcripts is None:
        ap.error('--transcripts is required outside smoke')
    if args.split == 'dev' and args.tuning is None:
        ap.error('dev requires frozen --tuning from practice')
    if args.out.exists():
        ap.error('Output already exists; use a new directory to preserve evidence')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    started = time.perf_counter()
    args.out.mkdir(parents=True)
    data = CourseData(ROOT/'data/rag_corpus')
    emb_dir = data.data_dir/'embeddings'
    indexes = [ExactDenseRetriever(emb_dir/f'corpus_enc_{s}.npy', emb_dir/f'corpus_enc_{s}_ids.json') for s in ('a', 'b')]
    a, b = [r.embeddings for r in indexes]
    ids = indexes[0].record_ids
    if ids != indexes[1].record_ids or a.shape != b.shape or len(set(ids)) != len(ids):
        raise ValueError('Corpus enc_a/enc_b shapes or unique ID ordering differ')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or set(ids) != set(data.records):
        raise ValueError('Invalid corpus vectors or corpus/embedding ID coverage')
    qrels = data.load_qrels(args.split)
    qids = [str(row['query_id']) for row in data.audio_items(args.split)]
    cache_path = args.transcripts
    if args.smoke:
        qids = qids[:5]
        cache_path = args.out/'fake_transcripts.jsonl'
        cache_path.write_text(''.join(json.dumps({'query_id': q, 'transcript':
            data.record_text(next(iter(qrels[q]))).split('. ')[0]})+'\n' for q in qids))
    cache = {}
    for row in load_jsonl(cache_path):
        q = str(row['query_id'])
        if q in cache or not isinstance(row['transcript'], str) or not row['transcript'].strip():
            raise ValueError(f'Duplicate or invalid transcript for query {q}')
        cache[q] = row['transcript']
    missing = set(qids) - cache.keys()
    if missing:
        raise ValueError(f'Incomplete transcript cache: {len(missing)} missing queries')
    print(f'Encoding {len(qids)} queries on CPU', flush=True)
    enc_a, enc_b = LocalEncoder(ROOT/'models/enc_a', device='cpu'), BEncoder(args.bge_prefix)
    qa = np.stack([enc_a.encode(cache[q]) for q in qids])
    qb = np.stack([enc_b.encode(cache[q]) for q in qids])
    hashes = {p.name: digest(p) for p in sorted(emb_dir.iterdir()) if p.is_file()}
    seeds = [11, 29, 47]
    lengths = np.array([len(data.record_text(r)) for r in ids])
    clusters = corpus_clusters(a) if args.order == 'cluster' else None
    (args.out/'migration_order.json').write_text(json.dumps({
        'order': args.order, 'fractions': [
            {'seed': s, 'requested_f': f, 'actual_f': float(migration_mask(
                a, f, s, args.order, lengths, clusters).mean())}
            for s in seeds for f in FRACTIONS]}, indent=2))
    if args.tuning:
        tuning = json.loads(args.tuning.read_text())
        if tuning['split'] != 'practice' or tuning['smoke'] != args.smoke:
            raise ValueError('Tuning must come from practice with matching smoke status')
        if tuning['bge_prefix'] != args.bge_prefix or tuning['corpus_sha256'] != hashes:
            raise ValueError('Tuning encoder prefix or corpus differs')
    else:
        print('Tuning on practice at f=0.5', flush=True)
        tuning = tune(a, b, qa, qb, qids, ids, qrels, seeds)
        tuning.update(split='practice', smoke=args.smoke, bge_prefix=args.bge_prefix, corpus_sha256=hashes,
                      transcript_sha256=digest(cache_path))
    tuning['label'] = 'SMOKE - not for reporting' if args.smoke else 'Practice-only tuning'
    (args.out/'tuning.json').write_text(json.dumps(tuning, indent=2))
    rule, k, n = tuning['mapped_merge'], tuning['rrf_k'], tuning['calibration_top_n']
    start = time.perf_counter()
    w_all = fit_map(a, b, tuning['map_method'], tuning['ridge_lambda'])
    fit_all = time.perf_counter()-start
    rows = []
    def record(strategy, f, seed, search, memory, wbytes=0, fit=0):
        search(0)  # warmup, excluded from timing
        for i, qid in enumerate(qids):
            start = time.perf_counter()
            ranking = search(i)
            elapsed = (time.perf_counter()-start)*1000
            rows.append({'label': 'SMOKE - not for reporting' if args.smoke else args.split,
                         'query_id': qid, 'strategy': strategy, 'f': f, 'seed': seed,
                         **metrics(ranking, ids, qrels[qid]), 'search_ms': elapsed,
                         'index_vector_bytes': memory, 'map_bytes': wbytes, 'fit_seconds': fit})
    for seed in seeds:
        for f in FRACTIONS:
            print(f'Seed {seed}, f={f}', flush=True)
            strategies = ['old_only', 'naive_mix', 'calibrated_mix', 'tailz_mix', 'rrf_dual',
                          'mapped_query', 'mapped_query_all', 'dual_full']
            if f == 1:
                strategies.append('new_only')
            for strategy in strategies:
                serving = StrategySearch(a, b, strategy, f, seed, tuning, w_all, fit_all,
                                         args.order, lengths, clusters)
                record(strategy, f, seed, lambda i: serving.search(qa[i], qb[i]),
                       serving.memory_bytes, serving.map_bytes, serving.fit_seconds)
    with (args.out/'per_query.csv').open('w') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Measuring encoder and migration costs', flush=True)
    costs = measure(enc_a, enc_b, cache[qids[0]], [data.record_text(r) for r in ids], b,
                    args.smoke, not args.no_mps)
    result = {'smoke': args.smoke, 'label': 'SMOKE - not for reporting' if args.smoke else args.split,
              'split': args.split, 'queries': len(qids), 'seeds': seeds, 'fractions': FRACTIONS,
              'groups': aggregate(rows, qids), 'costs': costs, 'corpus_sha256': hashes,
              'transcript_sha256': digest(cache_path), 'tuning_sha256': digest(args.out/'tuning.json'),
              'elapsed_seconds': time.perf_counter()-started,
              'bootstrap': {'resamples': 10000, 'seed': 1729, 'unit': 'query, averaged across migration seeds'}}
    result['source_sha256'] = {str(p.relative_to(REPO)): digest(p) for p in [
        *sorted(Path(__file__).parent.glob('*.py')),
        *[ROOT/'src'/name for name in ('data.py', 'metrics.py', 'encoder.py', 'retriever.py')]]}
    result['model_sha256'] = {str(p.relative_to(ROOT)): digest(p)
        for model in ('enc_a', 'enc_b') for p in sorted((ROOT/'models'/model).rglob('*'))
        if p.is_file() and '.cache' not in p.parts}
    (args.out/'aggregate.json').write_text(json.dumps(result, indent=2))
    command = shlex.join([sys.executable, *sys.argv])
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO, text=True)
    (args.out/'README.md').write_text(f'''# {result['label']}

Command (repository root): `{command}`

Git SHA: `{sha}`; working tree dirty: {bool(dirty)}. Date UTC: {datetime.now(timezone.utc).isoformat()}.
GPU type: none for retrieval; optional MPS throughput is labelled separately. Migration seeds: {seeds}.
Search: one warmup per configuration, one timed search per query per seed. Exact float32 numpy matmul.
Migration order: {args.order}. Length means Unicode character count (stable corpus-row ties).
Cluster uses k=20, k-means seed 1729, n_init=10 and seeded whole-cluster traversal.
Whole-cluster prefixes nearest requested f are used; actual fractions are recorded in migration_order.json.
Encoder runs and throughput repeat counts: aggregate.json. Query vectors cached in memory for retrieval timing.
Encoding latency must be added separately (both encoders except old_only/mapped_query and new_only).
mapped_query_all also uses only enc_a. Encoder timings use the first transcript repeatedly at batch size one.
Model and source hashes in aggregate.json identify the exact local artefacts even with an uncommitted tree.
Index bytes count float32 serving vectors only; map bytes separate. Excludes IDs, runtime, model weights,
temporary arrays, fitting workspace and the experiment driver's simultaneously resident source arrays.
Full rank RRF uses k={k}. Top-N z-score uses N={n}; local ranks include every document.
Mapping uses q_a @ W, {tuning['map_method']}, ridge lambda={tuning['ridge_lambda']}.
mapped_query_all uses all corpus pairs as an upper bound, including not-yet-migrated documents.
Maps use only migrated pairs otherwise. No map is needed at f=0. Dual_full repeats at every f as a constant reference.
Tuning objective and all trials: tuning.json; dev loads frozen choices without tuning on dev.
Paired CIs resample queries 10,000 times after averaging migration seeds; seed ranges measure migration variability.
Practice values used for tuning are not held-out quality estimates. Smoke uses five artificial queries and reduced
cost budgets; smoke values must never enter the coursework report. Real runs require complete split caches.
Full migration time is a linear sample projection, not a measured full-corpus migration.
Elapsed before plots: {result['elapsed_seconds']:.3f} s.
''')
    plot(args.out/'aggregate.json')
    print(f'Finished: {args.out} ({time.perf_counter()-started:.1f} s)', flush=True)


if __name__ == '__main__':
    main()
