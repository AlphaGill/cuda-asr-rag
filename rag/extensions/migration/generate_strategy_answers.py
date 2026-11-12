"""Answer candidates from cached transcripts and frozen migration settings.

No ASR is imported. --no-elm never constructs the generator or loads dotenv.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

try:
    from .run_migration import ROOT, REPO, BEncoder, digest
    from .core import STRATEGIES, StrategySearch
except ImportError:  # Direct script execution, as in the documented CLI.
    from run_migration import ROOT, REPO, BEncoder, digest
    from core import STRATEGIES, StrategySearch

import numpy as np
import torch
from src.context_builder import SimpleContextBuilder
from src.data import CourseData, load_jsonl
from src.encoder import LocalEncoder
from src.retriever import ExactDenseRetriever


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
    """Same ranking function as run_migration.py, truncated after ranking."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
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
    args = ap.parse_args()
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


if __name__ == '__main__':
    main()
