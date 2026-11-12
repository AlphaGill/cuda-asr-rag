"""Video demo: one query, a 90%-migrated index, raw-cosine merge vs tail-z merge.

Shows which half (enc_a = old, enc_b = migrated) each of the top-5 records comes from, its score,
whether it is judged relevant, and a text snippet. CPU only, no ELM calls.

    python rag/extensions/migration/demo_migration.py --split dev --query-index 3 --f 0.9 \
        --transcripts results/rag/transcripts/dev_asr-all.jsonl \
        --tuning results/rag/migration/practice_final/tuning.json
"""
from pathlib import Path
import argparse, json, sys, time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from src.data import CourseData
from src.encoder import LocalEncoder
from core import Partition, normalise
from run_migration import BEncoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', default='dev'); ap.add_argument('--query-index', type=int, default=0)
    ap.add_argument('--f', type=float, default=0.9); ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--transcripts', type=Path, required=True); ap.add_argument('--tuning', type=Path, required=True)
    ap.add_argument('--k', type=int, default=5)
    a = ap.parse_args()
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


if __name__ == '__main__':
    main()
