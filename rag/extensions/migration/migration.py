"""Representation-migration investigation: shared retrieval code and every command.

Run from the repository root:

    python rag/extensions/migration/migration.py <command> [options]

Commands (``<command> --help`` lists each one's options):
    run                retrieval harness: practice tuning or frozen dev evaluation, plus costs
    answers            answer candidates for one strategy from cached transcripts
    summarise-answers  judged dev answers: means, paired bootstrap, generation cost
    analyse            offline mechanism diagnostics on dev (CPU only, frozen practice tuning)
    validate           harness parity check and uncensored relevant ranks
    plot               quality-versus-f figures from a run's aggregate.json
    plot-mechanisms    report figures from the logged mechanism diagnostics
    demo               video demo: raw cosine merge versus tail-z merge for one query
    fingerprint        identify the supplied encoders by cosine agreement on 40 records

No command imports ASR. Only ``answers`` without ``--no-elm`` contacts ELM.
"""
from __future__ import annotations

import os
import sys

_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
_COMMAND = sys.argv[1] if __name__ == '__main__' and len(sys.argv) > 1 else ''
# Fix CPU parallelism before importing numpy/torch; record the effective values.
if _COMMAND in ('analyse', 'validate'):
    for _name in _THREAD_VARS:
        os.environ[_name] = '1'
elif _COMMAND != 'fingerprint':
    for _name in _THREAD_VARS:
        os.environ.setdefault(_name, '1')
if _COMMAND == 'analyse':
    os.environ['HF_HUB_OFFLINE'] = '1'

import argparse
import csv
import hashlib
import json
import platform
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # rag/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from src.data import CourseData, load_jsonl
from src.encoder import LocalEncoder
from src.retriever import ExactDenseRetriever
from src.metrics import recall_at_k, mrr_at_k, ndcg_at_k

FRACTIONS = (0., .1, .25, .5, .75, .9, 1.)
METRICS = ('Recall@5', 'Recall@10', 'Recall@20', 'Recall@100', 'MRR@10', 'NDCG@10')
STRATEGIES = ('old_only', 'new_only', 'naive_mix', 'calibrated_mix', 'tailz_mix',
              'rrf_dual', 'mapped_query', 'dual_full')
PREFIX = 'Represent this sentence for searching relevant passages: '
SEEDS = (11, 29, 47)
ANALYSIS = REPO/'results/rag/analysis'
FROZEN_TUNING = REPO/'results/rag/migration/practice_final/tuning.json'
DEV_TRANSCRIPTS = REPO/'results/rag/transcripts/dev_asr-all.jsonl'


# Exact CPU retrieval and mapping primitives. No model or service calls.

def migration_mask(a, f, seed, order='random', lengths=None, clusters=None):
    """Nested migrations; cluster mode uses the nearest whole-cluster prefix.

    K-means labels are fitted once (k=20, random_state=1729); only the cluster
    traversal varies with migration seed. Actual f can differ from requested f.
    """
    if not np.isfinite(f) or not 0 <= f <= 1:
        raise ValueError('f must be finite and between zero and one')
    mask = np.zeros(len(a), dtype=bool)
    rng = np.random.default_rng(seed)
    if order == 'random':
        indices = rng.permutation(len(a))
    elif order == 'length':
        if lengths is None or len(lengths) != len(a):
            raise ValueError('length order requires aligned text lengths')
        indices = np.argsort(lengths, kind='stable')
    elif order == 'cluster':
        if clusters is None or len(clusters) != len(a):
            raise ValueError('cluster order requires aligned cluster labels')
        labels = rng.permutation(np.unique(clusters))
        counts = np.array([np.sum(clusters == c) for c in labels])
        prefix = np.r_[0, np.cumsum(counts)]
        stop = int(np.argmin(np.abs(prefix - f * len(a))))
        return np.isin(clusters, labels[:stop])
    else:
        raise ValueError(f'Unknown migration order: {order}')
    mask[indices[:round(f * len(a))]] = True
    return mask


def corpus_clusters(a):
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=20, random_state=1729, n_init=10,
                      algorithm='lloyd').fit_predict(a)


class StrategySearch:
    """Shared serving configuration for harness rankings and answer candidates.

    Construction (partitioning/map fitting) is excluded from search latency.
    mapped_query_all is a harness-only upper bound, never a serving option.
    """
    def __init__(self, a, b, strategy, f, seed, tuning, w_all=None, fit_all=0.,
                 order='random', lengths=None, clusters=None):
        if strategy not in (*STRATEGIES, 'mapped_query_all'):
            raise ValueError(f'Unknown strategy: {strategy}')
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError('f must be finite and between zero and one')
        self.a, self.b, self.strategy, self.tuning = a, b, strategy, tuning
        self.weight, self.fit_seconds = None, 0.
        self.memory_bytes = a.nbytes if strategy == 'old_only' else b.nbytes
        if strategy == 'dual_full':
            self.memory_bytes = a.nbytes + b.nbytes
        elif strategy not in ('old_only', 'new_only'):
            mask = migration_mask(a, f, seed, order, lengths, clusters)
            self.partition = Partition(a, b, mask)
            self.memory_bytes = self.partition.memory_bytes
            if strategy == 'mapped_query' and mask.any():
                start = time.perf_counter()
                self.weight = fit_map(a[mask], b[mask], tuning['map_method'], tuning['ridge_lambda'])
                self.fit_seconds = time.perf_counter() - start
            elif strategy == 'mapped_query_all':
                if w_all is None:
                    raise ValueError('mapped_query_all requires a pre-fitted upper-bound map')
                self.weight, self.fit_seconds = w_all, fit_all

    @property
    def encoders(self):
        if self.strategy in ('old_only', 'mapped_query', 'mapped_query_all'):
            return ('enc_a',)
        if self.strategy == 'new_only':
            return ('enc_b',)
        return ('enc_a', 'enc_b')

    @property
    def map_bytes(self):
        return self.weight.nbytes if self.weight is not None else 0

    def search(self, qa=None, qb=None):
        if self.strategy == 'old_only':
            return top(self.a @ normalise(qa))
        if self.strategy == 'new_only':
            return top(self.b @ normalise(qb))
        k, n = self.tuning['rrf_k'], self.tuning['calibration_top_n']
        frac = self.tuning.get('tail_frac', .02)
        if self.strategy == 'dual_full':
            ids = np.arange(len(self.a))
            return merge(ids, self.a @ normalise(qa), ids, self.b @ normalise(qb),
                         len(self.a), 'rrf', k, n, frac)
        if self.strategy in ('mapped_query', 'mapped_query_all'):
            qb = normalise(qa @ self.weight) if self.weight is not None else qa
            rule = self.tuning['mapped_merge']
        else:
            rule = {'naive_mix': 'raw', 'calibrated_mix': 'zscore', 'tailz_mix': 'tailz',
                    'rrf_dual': 'rrf'}[self.strategy]
        return self.partition.search(qa, qb, rule, k, n, frac)


def normalise(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def top(scores, count=100):
    """Descending score with stable corpus-row tie breaking."""
    count = min(count, len(scores))
    if count == 0:
        return np.empty(0, dtype=int)
    # Include all ties at the boundary before stable sorting.
    threshold = np.partition(scores, len(scores) - count)[len(scores) - count]
    candidates = np.flatnonzero(scores >= threshold)
    return candidates[np.argsort(-scores[candidates], kind='stable')[:count]]


def fit_map(a, b, method='procrustes', ridge=.01):
    """Row-vector convention: q_b = q_a @ W. Float64 solve for stability."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not len(a):
        raise ValueError('Cannot fit a map without migrated pairs')
    cross = a.T @ b
    if method == 'procrustes':
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        w = u @ vt
    elif method == 'ridge':
        if ridge <= 0:
            raise ValueError('ridge must be positive')
        w = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), cross)
    else:
        raise ValueError(method)
    return np.asarray(w, dtype=np.float32)


class Partition:
    """Materialised serving index: exactly one vector per corpus record."""
    def __init__(self, a, b, migrated):
        self.n = len(a)
        self.ai = np.flatnonzero(~migrated)
        self.bi = np.flatnonzero(migrated)
        self.a = np.ascontiguousarray(a[self.ai])
        self.b = np.ascontiguousarray(b[self.bi])

    @property
    def memory_bytes(self):
        return self.a.nbytes + self.b.nbytes

    def search(self, qa, qb, rule='raw', rrf_k=60, top_n=100, tail_frac=.02):
        sa, sb = self.a @ normalise(qa), self.b @ normalise(qb)
        return merge(self.ai, sa, self.bi, sb, self.n, rule, rrf_k, top_n, tail_frac)


def merge(ai, sa, bi, sb, size, rule='raw', rrf_k=60, top_n=100, tail_frac=.02):
    """Merge two disjoint sub-indexes scored in different embedding spaces.

    raw:    raw cosine (scales are not comparable across encoders).
    zscore: standardise each side by the mean/std of its top_n scores (fixed N).
    tailz:  quantile-matched tail z-score: standardise each side by the mean/std of
            its top tail_frac fraction. With a random migration order each side is a
            representative sample of the corpus under its own encoder, so equal fractions
            select corresponding percentile levels on both sides, which removes the
            partition-size effect of a fixed top_n. Matching tail moments is an affine
            calibration heuristic, not a guarantee that relevance scores are comparable;
            its quality is evaluated on held-out queries.
    rrf:    reciprocal-rank fusion of full local rankings.
    """
    scores = np.full(size, -np.inf, dtype=np.float32)
    if rule == 'rrf':
        # Full local ranks, not truncated top-100 lists. This also supports
        # overlapping full indexes, where a record receives both contributions.
        scores[:] = 0
        for ids, values in ((ai, sa), (bi, sb)):
            order = top(values, len(values))
            scores[ids[order]] += 1. / (rrf_k + np.arange(1, len(order) + 1))
    else:
        for ids, values in ((ai, sa), (bi, sb)):
            if rule == 'zscore' and len(values):
                head = values[top(values, top_n)]
                values = (values - head.mean()) / max(float(head.std()), 1e-8)
            elif rule == 'tailz' and len(values):
                head = values[top(values, max(10, int(round(tail_frac * len(values)))))]
                values = (values - head.mean()) / max(float(head.std()), 1e-8)
            elif rule not in ('raw', 'zscore', 'tailz'):
                raise ValueError(rule)
            scores[ids] = values
    return top(scores)


def bootstrap_difference(values, baseline, seed=1729, resamples=10000):
    """Queries are sampling units; caller first averages migration seeds."""
    delta = np.asarray(values) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 500):
        idx = rng.integers(0, len(delta), size=(min(500, resamples-start), len(delta)))
        means.extend(delta[idx].mean(axis=1))
    return {'mean': float(delta.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist()}


# Shared helpers for the commands.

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


def write_csv(path, rows):
    with path.open('x') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def dump(path, obj):
    with path.open('x') as fp:
        json.dump(obj, fp, indent=2)


def stats(x):
    x = np.asarray(x).ravel()
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std()),
                **{f'q{p:g}': float(np.percentile(x, p)) for p in (0, 1, 5, 25, 50, 75, 95, 99, 100)})


def shown(path):
    """Repository-relative path for READMEs, absolute only outside the repository."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def command_line(argv):
    return shlex.join(['python', 'rag/extensions/migration/migration.py', *argv])


# Measured costs; projections are explicitly derived, never measurements.

def clock_ms(fn, repeats, warmups=5):
    for _ in range(warmups):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append((time.perf_counter() - start) * 1000)
    return {'median_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95)),
            'runs': repeats, 'warmups': warmups}


def hardware():
    try:
        cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        ram = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))
    except (OSError, subprocess.CalledProcessError):
        cpu, ram = platform.processor(), None
    return {'platform': platform.platform(), 'cpu': cpu, 'ram_bytes': ram,
            'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
            'torch_interop_threads': torch.get_num_interop_threads(),
            'numpy_version': np.__version__, 'numpy_blas': str(np.show_config(mode='dicts'))}


def measure(enc_a, enc_b, query, texts, b_vectors, smoke=False, include_mps=True):
    repeats = 5 if smoke else 200
    result = {'hardware': hardware(), 'query_encoding_cpu': {
        'enc_a': clock_ms(lambda: enc_a.encode(query), repeats),
        'enc_b': clock_ms(lambda: enc_b.encode(query), repeats)},
        'smoke_reduced_budgets': smoke}
    sample_size = min(len(texts), 10 if smoke else 1000)
    check_size = min(len(texts), 10 if smoke else 200)
    # Documents must never receive the BGE query instruction.
    encoded = enc_b.base.encode_many(texts[:check_size], batch_size=64)
    cosine = np.sum(encoded * b_vectors[:check_size], axis=1)
    result['enc_b_reproduction'] = {'sample_size': check_size, 'min_cosine': float(cosine.min()),
                                    'mean_cosine': float(cosine.mean()),
                                    'pass': bool(np.all(cosine >= .999))}
    if not result['enc_b_reproduction']['pass']:
        raise ValueError('enc_b does not reproduce supplied corpus vectors at cosine >= .999')
    throughput = []
    devices = ['cpu']
    if include_mps and torch.backends.mps.is_available():
        devices.append('mps')
    for device in devices:
        enc_b.base.model.to(device)
        for batch in (1, 16, 64):
            enc_b.base.encode_many(texts[:min(batch, sample_size)], batch_size=batch)
            if device == 'mps':
                torch.mps.synchronize()
            start = time.perf_counter()
            enc_b.base.encode_many(texts[:sample_size], batch_size=batch)
            if device == 'mps':
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            throughput.append({'device': device, 'batch_size': batch, 'sample_size': sample_size,
                               'repeats': 1, 'seconds': elapsed, 'docs_per_second': sample_size/elapsed,
                               'projected_full_seconds': len(texts)*elapsed/sample_size})
    enc_b.base.model.to('cpu')
    result['corpus_reembedding'] = throughput
    result['document_sample'] = 'First rows in verified corpus embedding ID order; documents have no query prefix.'
    result['projection_note'] = 'Linear projection from sample; excludes loading, I/O and W fitting.'
    return result


# Command: run (reproducible representation-migration experiment).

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


def cmd_run(argv):
    """Reproducible representation-migration experiment; never imports ASR/ELM."""
    ap = argparse.ArgumentParser(prog='migration.py run', description=cmd_run.__doc__)
    ap.add_argument('--split', choices=['practice', 'dev'], default='practice')
    ap.add_argument('--transcripts', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tuning', type=Path, help='Required for dev: tuning.json from a real practice run')
    ap.add_argument('--bge-prefix', action='store_true')
    ap.add_argument('--order', choices=['random', 'length', 'cluster'], default='random')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--no-mps', action='store_true', help='Skip optional MPS re-embedding cost measurement')
    args = ap.parse_args(argv)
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
        *sorted(HERE.glob('*.py')),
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


# Command: plot (dark, colour-blind-safe figures from aggregate.json).

def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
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


def cmd_plot(argv):
    """Dark, colour-blind-safe quality-versus-f figures from a run's aggregate.json."""
    ap = argparse.ArgumentParser(prog='migration.py plot', description=cmd_plot.__doc__)
    ap.add_argument('aggregate', type=Path)
    plot(ap.parse_args(argv).aggregate)


# Command: answers (answer candidates from cached transcripts and frozen settings).

def capture_usage(generator):
    """Observe the response before unchanged ELMGenerator discards usage.

    The original client performs exactly the baseline request. No model,
    temperature, messages, retries or timeout settings are changed.
    """
    usage = {}
    create = generator.client.chat.completions.create

    def wrapped_create(*args, **kwargs):
        usage.clear()
        response = create(*args, **kwargs)
        tokens = getattr(response, 'usage', None)
        for name in ('prompt_tokens', 'completion_tokens'):
            value = tokens.get(name) if isinstance(tokens, dict) else getattr(tokens, name, None)
            if value is not None:
                usage[name] = value
        return response

    generator.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=wrapped_create)))
    return usage


def retrieve_ids(serving, ids, vectors, k):
    """Same ranking function as the run command, truncated after ranking."""
    ranking = serving.search(vectors.get('enc_a'), vectors.get('enc_b'))
    return [ids[int(i)] for i in ranking[:k]]


def build_candidate(item, cached, split, serving, ids, encoders, data, builder,
                    k, generator=None, usage=None):
    transcript = cached['transcript']
    vectors, embedding_ms = {}, {}
    for name in serving.encoders:
        start = time.perf_counter()
        vectors[name] = encoders[name].encode(transcript)
        embedding_ms[name] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    record_ids = retrieve_ids(serving, ids, vectors, k)
    retrieval_ms = (time.perf_counter() - start) * 1000
    built = builder.build(transcript, record_ids, data)
    generation = generator.generate(built['prompt']) if generator is not None else None
    timing = {'asr_ms': cached['asr_ms'], 'embedding_ms': embedding_ms,
              'retrieval_ms': retrieval_ms,
              'generation_ms': generation['latency_ms'] if generation else 0.,
              'prompt_chars': len(built['prompt']), 'prompt_words': len(built['prompt'].split()),
              'context_record_ids': record_ids}
    if usage:
        timing.update(usage)
    return {'query_id': str(item['query_id']), 'split': split,
            'transcript': transcript, 'answer': generation['answer'] if generation else '',
            'retrieved_record_ids': record_ids, 'timing': timing}


def cmd_answers(argv):
    """Answer candidates from cached transcripts and frozen migration settings.

    No ASR is imported. --no-elm never constructs the generator or loads dotenv.
    """
    from src.context_builder import SimpleContextBuilder
    ap = argparse.ArgumentParser(prog='migration.py answers', description=cmd_answers.__doc__)
    ap.add_argument('--split', choices=['practice', 'dev'], required=True)
    ap.add_argument('--transcripts', type=Path, required=True)
    ap.add_argument('--tuning', type=Path, required=True)
    ap.add_argument('--strategy', choices=STRATEGIES, required=True)
    ap.add_argument('--f', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--no-elm', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args(argv)
    if not np.isfinite(args.f) or not 0 <= args.f <= 1 or args.seed < 0:
        ap.error('--f must be in [0, 1] and --seed nonnegative')
    if not 1 <= args.k <= 100 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        ap.error('--k must be in [1, 100]; --threads and --limit must be positive')
    if args.output.exists():
        ap.error('Output exists; choose a new filename to preserve prior results')
    tuning = json.loads(args.tuning.read_text())
    if tuning['split'] != 'practice':
        ap.error('--tuning must come from practice')
    if tuning['smoke'] and not (args.no_elm and args.split == 'practice'
                               and args.output.resolve().is_relative_to(REPO/'collab/scratch/003')):
        ap.error('Smoke tuning is only allowed with --no-elm on practice under collab/scratch/003')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    data = CourseData(ROOT/'data/rag_corpus')
    emb_dir = data.data_dir/'embeddings'
    hashes = {p.name: digest(p) for p in sorted(emb_dir.iterdir()) if p.is_file()}
    if tuning['corpus_sha256'] != hashes:
        ap.error('Tuning corpus hashes differ from the local corpus embeddings')
    indexes = [ExactDenseRetriever(emb_dir/f'corpus_enc_{s}.npy',
               emb_dir/f'corpus_enc_{s}_ids.json') for s in ('a', 'b')]
    a, b = [r.embeddings for r in indexes]
    ids = indexes[0].record_ids
    if (ids != indexes[1].record_ids or a.shape != b.shape or len(set(ids)) != len(ids)
            or not np.isfinite(a).all() or not np.isfinite(b).all() or set(ids) != set(data.records)):
        raise ValueError('Invalid corpus vectors, shapes, ID ordering or coverage')
    items = data.audio_items(args.split)
    if args.limit is not None:
        items = items[:args.limit]
    cache = {}
    for row in load_jsonl(args.transcripts):
        qid = str(row['query_id'])
        if qid in cache or not isinstance(row['transcript'], str) or not row['transcript'].strip():
            raise ValueError(f'Duplicate or invalid transcript: {qid}')
        for key in ('asr_ms', 'audio_seconds'):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {key}: {qid}')
        cache[qid] = row
    if not items or any(str(item['query_id']) not in cache for item in items):
        raise ValueError('Transcript cache does not cover the selected queries')
    serving = StrategySearch(a, b, args.strategy, args.f, args.seed, tuning)
    encoders = {}
    if 'enc_a' in serving.encoders:
        encoders['enc_a'] = LocalEncoder(ROOT/'models/enc_a', device='cpu')
    if 'enc_b' in serving.encoders:
        encoders['enc_b'] = BEncoder(tuning['bge_prefix'])
    generator, usage = None, None
    if not args.no_elm:
        from src.generator import ELMGenerator
        generator = ELMGenerator()
        usage = capture_usage(generator)
    builder = SimpleContextBuilder()
    provenance = {'strategy': args.strategy, 'f': args.f, 'seed': args.seed, 'k': args.k,
                  'no_elm': args.no_elm, 'smoke': tuning['smoke'],
                  'label': 'SMOKE - not for reporting' if tuning['smoke'] else args.split,
                  'tuning_sha256': digest(args.tuning), 'transcripts_sha256': digest(args.transcripts),
                  'map_fit_seconds': serving.fit_seconds, 'bge_prefix': tuning['bge_prefix'],
                  'threads': args.threads}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as fp:
        for item in items:
            row = build_candidate(item, cache[str(item['query_id'])], args.split, serving,
                                  ids, encoders, data, builder, args.k, generator, usage)
            row['migration'] = provenance
            fp.write(json.dumps(row, ensure_ascii=False) + '\n')
            fp.flush()
            print(item['query_id'], flush=True)


# Command: summarise-answers.

ANSWER_CONFIGS = ['old_only_f0', 'new_only_f1', 'tailz_mix_f0.5', 'naive_mix_f0.5', 'naive_mix_f0.9']
ANSWER_DIMS = ['correctness', 'grounding', 'completeness', 'normalised_answer_score']


def cmd_summarise_answers(argv):
    """Summarise judged dev answers per configuration: means, paired bootstrap vs baseline,
    generation cost. Run after evaluate_answers.py has written results/rag/judge/dev_<config>/."""
    ap = argparse.ArgumentParser(prog='migration.py summarise-answers', description=cmd_summarise_answers.__doc__)
    ap.add_argument('--out', type=Path, default=ANALYSIS/'answers')
    args = ap.parse_args(argv)

    def load(config):
        judged = {r['query_id']: r for r in map(json.loads, open(REPO/f'results/rag/judge/dev_{config}/answer_judge_per_query.jsonl'))}
        cands = {r['query_id']: r for r in map(json.loads, open(REPO/f'results/rag/answers/dev_{config}.jsonl'))}
        summary = json.load(open(REPO/f'results/rag/judge/dev_{config}/answer_judge_summary.json'))
        return judged, cands, summary

    base_j, _, _ = load('old_only_f0')
    qids = sorted(base_j)
    result = {}
    for c in ANSWER_CONFIGS:
        j, cand, summ = load(c)
        assert sorted(j) == qids, c
        row = {'judge_model': summ['judge_model'], 'repeats': summ['repeats'], 'queries': summ['queries'], 'coverage': summ['coverage']}
        for d in ANSWER_DIMS:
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
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'answers_summary.json').write_text(json.dumps(result, indent=2))
    for c, r in result.items():
        d = r['normalised_answer_score']['difference_vs_old_only']
        print(f"{c:16s} corr {r['correctness']['mean']:.2f} ground {r['grounding']['mean']:.2f} compl {r['completeness']['mean']:.2f} "
              f"norm {r['normalised_answer_score']['mean']:.3f} diff {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] "
              f"gen_med {r['generation_ms']['median']:.0f}ms ptok {r['prompt_tokens']['median']:.0f} insuff {r['says_insufficient']:.2f}")


# Command: analyse (CPU-only mechanism diagnostics using frozen practice tuning and cached ASR).

def aggregate_diagnostics(rows, key_names, baseline):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key_names), []).append(r)
    result = []
    for key, selected in groups.items():
        entry = dict(zip(key_names, key)); entry['metrics'] = {}
        for metric in METRICS:
            qids = sorted({r['query_id'] for r in selected})
            byq = [np.mean([r[metric] for r in selected if r['query_id'] == q]) for q in qids]
            byseed = [np.mean([r[metric] for r in selected if r['seed'] == s]) for s in SEEDS]
            entry['metrics'][metric] = dict(mean=float(np.mean(byq)), seed_min=float(min(byseed)),
                seed_max=float(max(byseed)), difference_vs_old_only=bootstrap_difference(byq, [baseline[q][metric] for q in qids]))
        entry['actual_f'] = float(np.mean([r['actual_f'] for r in selected]))
        result.append(entry)
    return result


def cmd_analyse(argv):
    """CPU-only mechanism diagnostics using frozen practice tuning and cached ASR."""
    ap = argparse.ArgumentParser(prog='migration.py analyse', description=cmd_analyse.__doc__)
    ap.add_argument('--bge-prefix', action='store_true', required=True)
    ap.add_argument('--out', type=Path, default=ANALYSIS, help='Parent of the task output directories')
    ap.add_argument('--tuning', type=Path, default=FROZEN_TUNING)
    ap.add_argument('--transcripts', type=Path, default=DEV_TRANSCRIPTS)
    args = ap.parse_args(argv)
    base, tuning_path, transcripts = args.out, args.tuning, args.transcripts
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    data = CourseData(ROOT/'data/rag_corpus')
    emb = data.data_dir/'embeddings'
    ids = json.loads((emb/'corpus_enc_a_ids.json').read_text())
    assert ids == json.loads((emb/'corpus_enc_b_ids.json').read_text())
    a, b = [np.load(emb/f'corpus_enc_{c}.npy') for c in ('a', 'b')]
    tuning = json.loads(tuning_path.read_text())
    assert tuning['split'] == 'practice' and not tuning['smoke'] and tuning['bge_prefix']
    assert {p.name: digest(p) for p in emb.iterdir() if p.is_file()} == tuning['corpus_sha256']
    qids = [str(r['query_id']) for r in data.audio_items('dev')]
    cache = {str(r['query_id']): r['transcript'] for r in load_jsonl(transcripts)}
    rel = data.load_qrels('dev'); lookup = {rid: i for i, rid in enumerate(ids)}
    relevant = [np.array([lookup[r] for r in rel[q]], dtype=int) for q in qids]
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO, text=True)
    meta = dict(date=datetime.now(timezone.utc).isoformat(), git_sha=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip(),
        queries=len(qids), documents=len(ids), seeds=SEEDS, tuning_sha256=digest(tuning_path), transcript_sha256=digest(transcripts),
        corpus_sha256=tuning['corpus_sha256'], source_sha256={p.name: digest(p) for p in HERE.glob('*.py')})

    def init_task(name):
        out = base/name
        out.mkdir(parents=True, exist_ok=False)
        dump(out/'metadata.json', meta)
        (out/'README.md').write_text(f'''# {name}

Command from repository root: `{command_line(['analyse', *argv])}`

Date UTC: {meta['date']}. Git SHA: `{meta['git_sha']}` ({'working tree contains uncommitted changes' if dirty else 'clean working tree'}).
GPU: none. CPU, one torch/BLAS thread. Split: dev; {meta['queries']} queries; {meta['documents']} documents.
Frozen tuning: `{shown(tuning_path)}`, tail_frac={tuning['tail_frac']:g}; no dev tuning.
Transcripts: `{shown(transcripts)}`. BGE query prefix enabled, documents unprefixed.
Repeat count: one deterministic evaluation per query/configuration/seed; seeds 11, 29, 47.
Query vectors/scores reused across configurations; no timings or model-cost claims from this run.
Input and analysis-source SHA256 hashes are in metadata.json. No ELM, dotenv or cluster access.
''')
        return out

    scoreout = init_task('score_scale')
    print(f'Encoding {len(qids)} dev queries (offline CPU)', flush=True)
    enc_a = LocalEncoder(ROOT/'models/enc_a', device='cpu')
    qa = np.stack([enc_a.encode(cache[q]) for q in qids])
    enc_b = LocalEncoder(ROOT/'models/enc_b', device='cpu')
    qb = np.stack([enc_b.encode(PREFIX+cache[q]) for q in qids])
    np.savez(scoreout/'query_vectors.npz', qa=qa, qb=qb, qids=qids)
    # Match the harness matrix-vector arithmetic exactly, rather than batched GEMM.
    sa = np.stack([a @ normalise(q) for q in qa]); sb = np.stack([b @ normalise(q) for q in qb])
    distributions = {}; perquery = []
    for label, scores in [('enc_a', sa), ('enc_b', sb)]:
        sets = dict(all_docs=scores.ravel(), relevant=np.concatenate([v[r] for v,r in zip(scores,relevant)]))
        for k in (1,10,100):
            sets[f'top_{k}'] = np.concatenate([v[top(v,k)] for v in scores])
        distributions[label] = {s: stats(v) for s,v in sets.items()}
        for q, v, r in zip(qids, scores, relevant):
            perquery.append(dict(encoder=label, query_id=q, **{f'all_{k}': val for k,val in stats(v).items()},
                                 relevant_mean=float(v[r].mean()), top1=float(v.max())))
    dump(scoreout/'distributions.json', distributions); write_csv(scoreout/'per_query_scores.csv', perquery)
    baseline = {q: metrics(top(sa[i]), ids, rel[q]) for i,q in enumerate(qids)}
    rules = dict(old_only=None,new_only=None,naive_mix='raw',calibrated_mix='zscore',tailz_mix='tailz',rrf_dual='rrf')
    kout = init_task('rrf')
    orderout = init_task('order')
    sensout = init_task('sensitivity')
    mapout = init_task('mapping')
    print('Fitting k=20 corpus clusters', flush=True)
    clusters = corpus_clusters(a); np.save(orderout/'cluster_labels.npy', clusters)
    lengths = np.array([len(data.record_text(r)) for r in ids])
    mechanism = []; ranks = []; orderrows = []; sensrows = []; masks = []
    for order in ('random','length','cluster'):
        for seed in SEEDS:
            for f in FRACTIONS:
                print(f'{order} seed={seed} f={f}', flush=True)
                mask = migration_mask(a,f,seed,order,lengths,clusters)
                ai,bi = np.flatnonzero(~mask),np.flatnonzero(mask)
                actual = float(mask.mean())
                masks.append(dict(order=order,seed=seed,f=f,actual_f=actual,
                                  mean_old_length=float(lengths[ai].mean()) if len(ai) else None,
                                  mean_new_length=float(lengths[bi].mean()) if len(bi) else None))
                pa, pb = np.ascontiguousarray(a[ai]), np.ascontiguousarray(b[bi])
                for i,q in enumerate(qids):
                    # Match materialised Partition.search float32 arithmetic exactly.
                    va, vb = pa @ normalise(qa[i]), pb @ normalise(qb[i])
                    for strategy,rule in rules.items():
                        ranking = top(sa[i]) if strategy == 'old_only' else top(sb[i]) if strategy == 'new_only' else merge(ai,va,bi,vb,len(a),rule,tuning['rrf_k'],tuning['calibration_top_n'],tuning['tail_frac'])
                        row = dict(order=order,seed=seed,f=f,actual_f=actual,query_id=q,strategy=strategy,**metrics(ranking,ids,rel[q]))
                        orderrows.append(row)
                        if order == 'random' and strategy in ('naive_mix','tailz_mix','rrf_dual'):
                            share = float(mask[ranking[:10]].mean())
                            mechanism.append(dict(seed=seed,f=f,actual_f=actual,query_id=q,strategy=strategy,
                                new_top10_share=share,minority_top10_share=(share if actual < .5 else 1-share) if 0<actual<1 else 0.,
                                expected_minority_share=min(actual,1-actual)))
                            ranklookup = {int(j): k+1 for k,j in enumerate(ranking)}
                            # Record exact local rank and censored global rank for every relevant record.
                            for rid in relevant[i]:
                                new = bool(mask[rid]); idx = bi if new else ai; vals = sb[i] if new else sa[i]
                                local_rank = 1 + int(np.sum(vals[idx] > vals[rid])) + int(np.sum((vals[idx] == vals[rid]) & (idx < rid)))
                                ranks.append(dict(seed=seed,f=f,query_id=q,strategy=strategy,record_id=ids[rid],partition='enc_b' if new else 'enc_a',
                                    local_rank=local_rank,merged_rank_top100=ranklookup.get(int(rid),''),outside_top100=int(int(rid) not in ranklookup)))
                    if order == 'random':
                        for frac in (.005,.01,.02,.05,.1):
                            ranking = merge(ai,va,bi,vb,len(a),'tailz',tail_frac=frac)
                            sensrows.append(dict(seed=seed,f=f,actual_f=actual,tail_frac=frac,query_id=q,**metrics(ranking,ids,rel[q])))
    write_csv(scoreout/'partition_shares.csv',mechanism)
    write_csv(scoreout/'relevant_ranks.csv',ranks)
    share_groups = []
    for strategy in ('naive_mix','tailz_mix','rrf_dual'):
        for f in FRACTIONS:
            selected = [r for r in mechanism if r['strategy']==strategy and r['f']==f]
            share_groups.append(dict(strategy=strategy,f=f,new_top10_share=float(np.mean([r['new_top10_share'] for r in selected])),
                                     minority_top10_share=float(np.mean([r['minority_top10_share'] for r in selected]))))
    dump(scoreout/'partition_summary.json',share_groups)
    dump(kout/'summary.json',[r for r in share_groups if r['strategy']=='rrf_dual'])
    write_csv(kout/'per_query.csv',[r for r in mechanism if r['strategy']=='rrf_dual'])
    write_csv(orderout/'per_query.csv',orderrows); dump(orderout/'partitions.json',masks)
    dump(orderout/'aggregate.json',aggregate_diagnostics(orderrows,('order','strategy','f'),baseline))
    write_csv(sensout/'per_query.csv',sensrows); dump(sensout/'aggregate.json',aggregate_diagnostics(sensrows,('tail_frac','f'),baseline))
    print('Mapping diagnostics: disjoint 80/20 corpus train/test, both map families',flush=True)
    maprows = []; mapsummary = []
    for seed in SEEDS:
        perm = np.random.default_rng(seed).permutation(len(a)); train,test = perm[:int(.8*len(a))],perm[int(.8*len(a)):]
        for method in ('procrustes','ridge'):
            w = fit_map(a[train],b[train],method,tuning['ridge_lambda'])
            doccos = np.sum(normalise(a[test] @ w)*b[test],axis=1)
            qcos = np.sum(normalise(qa @ w)*qb,axis=1)
            mapped_metrics = [metrics(top(b @ normalise(q @ w)),ids,rel[qid]) for q,qid in zip(qa,qids)]
            direct_metrics = [metrics(top(sb[i]),ids,rel[qid]) for i,qid in enumerate(qids)]
            mapsummary.append(dict(seed=seed,method=method,ridge_lambda=tuning['ridge_lambda'],train_n=len(train),test_n=len(test),
                heldout_corpus_cosine=stats(doccos),query_cosine=stats(qcos),
                mapped_new_only_ndcg10=float(np.mean([r['NDCG@10'] for r in mapped_metrics])),
                direct_new_only_ndcg10=float(np.mean([r['NDCG@10'] for r in direct_metrics]))))
            for idx,c in zip(test,doccos): maprows.append(dict(seed=seed,method=method,kind='heldout_document',id=ids[idx],cosine=float(c)))
            for q,c in zip(qids,qcos): maprows.append(dict(seed=seed,method=method,kind='dev_query',id=q,cosine=float(c)))
    write_csv(mapout/'per_pair.csv',maprows); dump(mapout/'summary.json',mapsummary)
    for out, text in [(scoreout, 'Distributions pool query-document pairs; sd is population SD. All top-k sets pool k scores per query. Relevant records use positive qrels only. relevant_ranks.csv records exact within-partition ranks; merged ranks outside the top 100 are explicitly censored, not assigned rank 101. Expected f is a size reference, not a relevance-calibration guarantee.'),
        (kout,'Disjoint full local ranks use identical 1/(k+r) credit on each side. With at least five records per side, merged top 10 contains exactly five per side; k cannot change this interleaving. At f=0.5 there is no unique minority. Endpoints have no minority.'),
        (orderout,'Length is increasing Unicode character count, stable corpus-row ties; all three seeds are identical and do not supply independent order variability. Cluster is ordinary Euclidean k-means on unit enc_a vectors, k=20, n_init=10, seed=1729. Clusters migrate whole in seeded random label order, choosing the prefix nearest requested f (first prefix wins ties). See partitions.json for actual fractions. CIs use 10,000 paired query bootstrap resamples after averaging seeds, versus complete enc_a. They do not measure generalisation over all possible migration orders.'),
        (sensout,'Sensitivity analysis only: the choice 0.05 was frozen on practice. Dev results do not select a new choice. Random order only. CIs resample queries after seed averaging. Tail head count is max(10, round(tail_frac * partition_size)), capped by available records, matching merge.'),
        (mapout,'Maps use disjoint 80% random corpus training pairs and 20% held-out corpus pairs for each seed. Corpus and query cosine summaries pool normalised predictions. Ridge lambda=0.01 is fixed for diagnosis, not re-tuned. mapped_new_only is a diagnostic using the new corpus with mapped old queries, not the deployed mixed strategy. Query mismatch and weaker mapped retrieval support a transfer limitation, not proof of a specific semantic cause.')]:
        with (out/'README.md').open('a') as fp: fp.write('\n'+text+'\n')
    print('All diagnostics finished',flush=True)


# Command: validate (original-harness parity and uncensored relevant ranks).

def cmd_validate(argv):
    """Check original-harness parity and compute uncensored relevant ranks."""
    ap = argparse.ArgumentParser(prog='migration.py validate', description=cmd_validate.__doc__)
    ap.add_argument('--base', type=Path, default=ANALYSIS, help='Directory written by the analyse command')
    ap.add_argument('--harness', type=Path, default=REPO/'results/rag/migration/dev_final/per_query.csv',
                    help='per_query.csv of the frozen dev run')
    ap.add_argument('--tuning', type=Path, default=FROZEN_TUNING)
    args = ap.parse_args(argv)
    base = args.base
    old=list(csv.DictReader(args.harness.open()))
    new=list(csv.DictReader((base/'order/per_query.csv').open()))
    lookup={(r['query_id'],r['strategy'],r['f'],r['seed']):r for r in old}
    differences=[]; n=0
    for r in new:
        if r['order']!='random':continue
        key=(r['query_id'],r['strategy'],r['f'],r['seed'])
        if key not in lookup:continue
        n+=1
        for m in METRICS:
            delta=float(r[m])-float(lookup[key][m])
            if delta: differences.append(dict(query_id=key[0],strategy=key[1],f=key[2],seed=key[3],metric=m,delta=delta))
    print('Matched rows',n,'nonzero metric differences',len(differences),flush=True)
    dump(base/'validation.json',dict(matched_prior_rows=n,nonzero_metric_differences=len(differences),
        maximum_metric_difference=max([abs(r['delta']) for r in differences],default=0),
        source_sha256={p.name:digest(p) for p in HERE.glob('*.py')}))
    if differences: write_csv(base/'parity_differences.csv',differences)
    assert not differences, 'Canonical random order must reproduce the frozen harness'
    tuning=json.loads(args.tuning.read_text())
    emb=ROOT/'data/rag_corpus/embeddings'
    a,b=[np.load(emb/f'corpus_enc_{c}.npy') for c in ('a','b')]
    ids=json.loads((emb/'corpus_enc_a_ids.json').read_text()); ridx={r:i for i,r in enumerate(ids)}
    cache=np.load(base/'score_scale/query_vectors.npz');qa,qb,qids=cache['qa'],cache['qb'],cache['qids']
    qrels={}
    for r in csv.DictReader((ROOT/'data/rag_corpus/qrels_dev.tsv').open(),delimiter='\t'):
        if float(r.get('score',1))>0:qrels.setdefault(r['query_id'],[]).append(ridx[r['record_id']])
    records=[]
    for seed in SEEDS:
        for f in FRACTIONS:
            mask=migration_mask(a,f,seed);ai,bi=np.flatnonzero(~mask),np.flatnonzero(mask)
            pa,pb=np.ascontiguousarray(a[ai]),np.ascontiguousarray(b[bi])
            for i,q in enumerate(qids):
                sa,sb=pa@normalise(qa[i]),pb@normalise(qb[i])
                for strategy,rule in [('naive_mix','raw'),('tailz_mix','tailz'),('rrf_dual','rrf')]:
                    scores=np.zeros(len(a),np.float32)
                    local_ranks=np.empty(len(a),int)
                    for idx,values in ((ai,sa),(bi,sb)):
                        order=top(values,len(values));local_ranks[idx[order]]=np.arange(1,len(values)+1)
                        if rule=='tailz' and len(values):
                            head=values[top(values,max(10,int(round(tuning['tail_frac']*len(values)))))]
                            values=(values-head.mean())/max(float(head.std()),1e-8)
                        if rule=='rrf':scores[idx[order]]=1./(tuning['rrf_k']+np.arange(1,len(values)+1))
                        else:scores[idx]=values
                    order=top(scores,len(scores))
                    np.testing.assert_array_equal(order[:100],merge(ai,sa,bi,sb,len(a),rule,tuning['rrf_k'],tuning['calibration_top_n'],tuning['tail_frac']))
                    ranks=np.empty(len(a),int);ranks[order]=np.arange(1,len(a)+1)
                    for idx in qrels[q]:
                        records.append(dict(seed=seed,f=f,query_id=q,strategy=strategy,record_id=ids[idx],partition='enc_b' if mask[idx] else 'enc_a',local_rank=int(local_ranks[idx]),merged_rank=int(ranks[idx])))
    write_csv(base/'score_scale/relevant_ranks_exact.csv',records)
    summary=[]
    for strategy in ('naive_mix','tailz_mix','rrf_dual'):
        for f in FRACTIONS:
            for partition in ('enc_a','enc_b'):
                selected=[r for r in records if r['strategy']==strategy and r['f']==f and r['partition']==partition]
                if not selected:continue
                summary.append(dict(strategy=strategy,f=f,partition=partition,n=len(selected),
                    local_rank=stats([r['local_rank'] for r in selected]),merged_rank=stats([r['merged_rank'] for r in selected]),
                    relevant_in_merged_top10=float(np.mean([r['merged_rank']<=10 for r in selected]))))
    dump(base/'score_scale/relevant_rank_summary.json',summary)
    print('Exact relevant-rank rows:',len(records),flush=True)


# Command: plot-mechanisms (print-ready figures from logged evidence, no recomputation).

def cmd_plot_mechanisms(argv):
    """Print-ready figures from the logged mechanism diagnostics (no recomputation)."""
    ap = argparse.ArgumentParser(prog='migration.py plot-mechanisms', description=cmd_plot_mechanisms.__doc__)
    ap.add_argument('--base', type=Path, default=ANALYSIS, help='Analysis directory; QA PNGs are written here')
    ap.add_argument('--figures', type=Path, default=REPO/'report/latex_template/figures', help='Report PDF figures')
    args = ap.parse_args(argv)
    base, out = args.base, args.figures
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#000000']
    plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'legend.fontsize':7,
                         'xtick.labelsize':7,'ytick.labelsize':7,'figure.facecolor':'white',
                         'axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})

    def save(fig,name):
        fig.tight_layout(pad=.5)
        fig.savefig(out/f'{name}.pdf')
        # PNG is QA evidence, kept under analysis, not an additional report figure.
        fig.savefig(base/f'{name}.png',dpi=180)
        plt.close(fig)

    out.mkdir(parents=True,exist_ok=True)
    d = json.loads((base/'score_scale/distributions.json').read_text())
    fig,ax = plt.subplots(figsize=(2.6,2.1))
    groups = ['all_docs','top_100','top_10','top_1','relevant']
    for j,enc in enumerate(('enc_a','enc_b')):
        x=np.arange(5)+(.12 if j else -.12)
        center=np.array([d[enc][g]['q50'] for g in groups])
        lo=np.array([d[enc][g]['q5'] for g in groups]); hi=np.array([d[enc][g]['q95'] for g in groups])
        ax.errorbar(x,center,yerr=[center-lo,hi-center],fmt='o' if j==0 else 's',ms=3,lw=1,color=colors[j],label=enc.replace('_',' '))
    ax.set_xticks(range(5),['All','Top\n100','Top\n10','Top\n1','Rel.'])
    ax.set_ylabel('Query-document cosine'); ax.set_ylim(0,1)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=2); ax.grid(axis='y',alpha=.15)
    save(fig,'mech_scores')
    rows=json.loads((base/'order/aggregate.json').read_text())
    fig,axs=plt.subplots(2,1,figsize=(2.6,3.7),sharex=True,sharey=True)
    for ax,order in zip(axs,('length','cluster')):
        for j,(strategy,label) in enumerate([('old_only','Old'),('new_only','New'),('naive_mix','Raw'),('calibrated_mix','Top-500 z'),('tailz_mix','Tail z'),('rrf_dual','RRF')]):
            r=sorted([x for x in rows if x['order']==order and x['strategy']==strategy],key=lambda x:x['f'])
            x=[v['f'] for v in r]; y=[v['metrics']['NDCG@10']['mean'] for v in r]
            ax.plot(x,y,color=colors[j],label=label,ls=['--',':','-.','--','-',':'][j],lw=1.1,marker='o' if strategy=='tailz_mix' else None,ms=2)
            ax.fill_between(x,[v['metrics']['NDCG@10']['seed_min'] for v in r],[v['metrics']['NDCG@10']['seed_max'] for v in r],color=colors[j],alpha=.10)
        ax.set_title(order.capitalize(),fontsize=8); ax.set_ylabel('NDCG@10'); ax.grid(alpha=.15); ax.set_ylim(0,.6)
    axs[0].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.52),columnspacing=.6,handlelength=1.3)
    axs[-1].set_xlabel('Requested migrated fraction'); axs[-1].set_xticks([0,.25,.5,.75,1])
    save(fig,'order_robustness')
    rows=json.loads((base/'sensitivity/aggregate.json').read_text())
    fig,ax=plt.subplots(figsize=(2.6,2.1))
    for j,frac in enumerate((.005,.01,.02,.05,.1)):
        r=sorted([x for x in rows if x['tail_frac']==frac],key=lambda x:x['f'])
        ax.plot([v['f'] for v in r],[v['metrics']['NDCG@10']['mean'] for v in r],label=f'{frac:g}'+(' (frozen)' if frac==.05 else ''),
                color=colors[j],ls=['--',':','-.','-','--'][j],lw=1.3 if frac==.05 else .8,marker='o' if frac==.05 else None,ms=2)
    ax.set_xlabel('Migrated fraction'); ax.set_ylabel('NDCG@10'); ax.set_ylim(.35,.52); ax.grid(alpha=.15)
    ax.legend(frameon=False,ncol=2,columnspacing=.6,handlelength=1.4,loc='lower center',bbox_to_anchor=(.5,1.0))
    save(fig,'tailfrac_sensitivity')


# Command: demo (one query, a 90%-migrated index, raw-cosine merge vs tail-z merge).

def cmd_demo(argv):
    """Video demo: one query, a 90%-migrated index, raw-cosine merge vs tail-z merge.

Shows which half (enc_a = old, enc_b = migrated) each of the top-5 records comes from, its score,
whether it is judged relevant, and a text snippet. CPU only, no ELM calls.

    python rag/extensions/migration/migration.py demo --split dev --query-index 3 --f 0.9 \\
        --transcripts results/rag/transcripts/dev_asr-all.jsonl \\
        --tuning results/rag/migration/practice_final/tuning.json
"""
    ap = argparse.ArgumentParser(prog='migration.py demo', description=cmd_demo.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', default='dev'); ap.add_argument('--query-index', type=int, default=0)
    ap.add_argument('--f', type=float, default=0.9); ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--transcripts', type=Path, required=True); ap.add_argument('--tuning', type=Path, required=True)
    ap.add_argument('--k', type=int, default=5)
    a = ap.parse_args(argv)
    data = CourseData(ROOT / 'data/rag_corpus'); emb = data.data_dir / 'embeddings'
    A, B = np.load(emb / 'corpus_enc_a.npy'), np.load(emb / 'corpus_enc_b.npy')
    ids = json.loads((emb / 'corpus_enc_a_ids.json').read_text())
    tuning = json.loads(a.tuning.read_text())
    item = data.audio_items(a.split)[a.query_index]; qid = item['query_id']
    tr = {r['query_id']: r for r in map(json.loads, a.transcripts.open())}[qid]
    rel = data.load_qrels(a.split)[qid]
    print(f"\nQuery {qid} ({a.split}); audio {item['audio_file']}\nASR transcript (our CUDA kernels, {tr.get('asr_ms', 0)/1000:.1f} s): {tr['transcript']}")
    t = time.perf_counter(); qa = LocalEncoder(ROOT / 'models/enc_a', device='cpu').encode(tr['transcript'])
    qb = BEncoder(tuning['bge_prefix']).encode(tr['transcript']); enc_ms = (time.perf_counter() - t) * 1000
    mask = np.zeros(len(A), bool); mask[np.random.default_rng(a.seed).permutation(len(A))[:round(a.f * len(A))]] = True
    part = Partition(A, B, mask)
    print(f"Index: {len(A):,} records, {mask.sum():,} migrated to enc_b (f = {a.f}), one vector per record\n")
    for title, rule in [('RAW COSINE MERGE', 'raw'), ('TAIL-Z MERGE (ours)', 'tailz')]:
        t = time.perf_counter()
        rank = part.search(qa, qb, rule, tuning['rrf_k'], tuning['calibration_top_n'], tuning.get('tail_frac', .05))
        ms = (time.perf_counter() - t) * 1000
        print(f"== {title}  (search {ms:.2f} ms)")
        for r, i in enumerate(rank[:a.k], 1):
            half = 'enc_b (migrated)' if mask[i] else 'enc_a (old)     '
            raw = float((B[i] @ normalise(qb)) if mask[i] else (A[i] @ normalise(qa)))
            star = 'RELEVANT' if ids[i] in rel else '        '
            text = data.record_text(ids[i]).replace('\n', ' ')[:70]
            print(f"  {r}. {half} cos={raw:.3f} {star} {text}")
        hits = sum(ids[i] in rel for i in rank[:10]); print(f"  relevant in top-10: {hits}/{len(rel)}\n")


# Command: fingerprint (identify the supplied encoders).

FINGERPRINT_CANDIDATES = ['sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/all-MiniLM-L12-v2',
    'BAAI/bge-small-en-v1.5', 'intfloat/e5-small-v2', 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1',
    'thenlper/gte-small', 'sentence-transformers/paraphrase-MiniLM-L6-v2', 'sentence-transformers/msmarco-MiniLM-L6-cos-v5']


def cmd_fingerprint(argv):
    """Identify the supplied encoders: mean cosine between each candidate's embeddings of the first
    40 corpus records and the supplied enc_a/enc_b vectors. Downloads candidate models on first use."""
    argparse.ArgumentParser(prog='migration.py fingerprint', description=cmd_fingerprint.__doc__).parse_args(argv)
    import warnings
    warnings.filterwarnings('ignore')
    from sentence_transformers import SentenceTransformer
    d = ROOT/'data/rag_corpus'
    rows = [json.loads(l) for _, l in zip(range(40), open(d/'corpus.jsonl'))]
    texts = [r['text'] for r in rows]
    A = np.load(d/'embeddings/corpus_enc_a.npy')[:40]; B = np.load(d/'embeddings/corpus_enc_b.npy')[:40]
    local = SentenceTransformer(str(ROOT/'models/enc_a'), device='cpu')
    E = local.encode(texts, normalize_embeddings=True); print('local enc_a vs A', np.mean(np.sum(E*A,1)).round(4), 'vs B', np.mean(np.sum(E*B,1)).round(4))
    for c in FINGERPRINT_CANDIDATES:
        for prefix in ['', 'passage: ']:
            if prefix and 'e5' not in c: continue
            try:
                m = SentenceTransformer(c, device='cpu'); E = m.encode([prefix+t for t in texts], normalize_embeddings=True)
                print(f'{c:50s} {prefix!r:12s} A={np.mean(np.sum(E*A,1)):.4f} B={np.mean(np.sum(E*B,1)):.4f}', flush=True)
            except Exception as e: print(c, 'ERR', str(e)[:100])


COMMANDS = {'run': cmd_run, 'answers': cmd_answers, 'summarise-answers': cmd_summarise_answers,
            'analyse': cmd_analyse, 'validate': cmd_validate, 'plot': cmd_plot,
            'plot-mechanisms': cmd_plot_mechanisms, 'demo': cmd_demo, 'fingerprint': cmd_fingerprint}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__, file=sys.stdout if argv and argv[0] in ('-h', '--help') else sys.stderr)
        sys.exit(0 if argv and argv[0] in ('-h', '--help') else 2)
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
