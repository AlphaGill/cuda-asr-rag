"""Exact dense retrieval across a partially re-embedded corpus."""
import numpy as np

STRATEGIES = ('old_only', 'new_only', 'naive_mix', 'calibrated_mix', 'tailz_mix',
              'rrf_dual', 'dual_full')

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

    Construction (partitioning) is excluded from search latency.
    """
    def __init__(self, a, b, strategy, f, seed, tuning,
                 order='random', lengths=None, clusters=None):
        if strategy not in STRATEGIES:
            raise ValueError(f'Unknown strategy: {strategy}')
        if not np.isfinite(f) or not 0 <= f <= 1:
            raise ValueError('f must be finite and between zero and one')
        self.a, self.b, self.strategy, self.tuning = a, b, strategy, tuning
        self.memory_bytes = a.nbytes if strategy == 'old_only' else b.nbytes
        if strategy == 'dual_full':
            self.memory_bytes = a.nbytes + b.nbytes
        elif strategy not in ('old_only', 'new_only'):
            mask = migration_mask(a, f, seed, order, lengths, clusters)
            self.partition = Partition(a, b, mask)
            self.memory_bytes = self.partition.memory_bytes

    @property
    def encoders(self):
        if self.strategy == 'old_only':
            return ('enc_a',)
        if self.strategy == 'new_only':
            return ('enc_b',)
        return ('enc_a', 'enc_b')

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
