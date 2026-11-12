"""CPU-only handoff 006 diagnostics using frozen practice tuning and cached ASR."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT/'rag')]
from core import FRACTIONS, METRICS, top, normalise, merge, fit_map, migration_mask, corpus_clusters, bootstrap_difference
from run_migration import metrics, digest, PREFIX
from src.data import CourseData, load_jsonl
from src.encoder import LocalEncoder

SEEDS = (11, 29, 47)
BASE = ROOT/'results/rag/analysis'
TUNING = ROOT/'results/rag/migration/practice_final/tuning.json'
TRANSCRIPTS = ROOT/'results/rag/transcripts/dev_asr-all.jsonl'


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


def init_task(name, meta):
    out = BASE/name
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'metadata.json', meta)
    (out/'README.md').write_text(f'''# {name}

Command from repository root: `~/mls-rag-env/bin/python rag/extensions/migration/analyse_mechanisms.py --bge-prefix`

Date UTC: {meta['date']}. Git SHA: `{meta['git_sha']}` (working tree contains uncommitted changes).
GPU: none. CPU, one torch/BLAS thread. Split: dev; {meta['queries']} queries; {meta['documents']} documents.
Frozen tuning: `results/rag/migration/practice_final/tuning.json`, tail_frac=0.05; no dev tuning.
Transcripts: `results/rag/transcripts/dev_asr-all.jsonl`. BGE query prefix enabled, documents unprefixed.
Repeat count: one deterministic evaluation per query/configuration/seed; seeds 11, 29, 47.
Query vectors/scores reused across configurations; no timings or model-cost claims from this run.
Input and analysis-source SHA256 hashes are in metadata.json. No ELM, dotenv or cluster access.
''')
    return out


def aggregate(rows, key_names, baseline):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bge-prefix', action='store_true', required=True)
    args = ap.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    data = CourseData(ROOT/'rag/data/rag_corpus')
    emb = data.data_dir/'embeddings'
    ids = json.loads((emb/'corpus_enc_a_ids.json').read_text())
    assert ids == json.loads((emb/'corpus_enc_b_ids.json').read_text())
    a, b = [np.load(emb/f'corpus_enc_{c}.npy') for c in ('a', 'b')]
    tuning = json.loads(TUNING.read_text())
    assert tuning['split'] == 'practice' and not tuning['smoke'] and tuning['bge_prefix']
    assert {p.name: digest(p) for p in emb.iterdir() if p.is_file()} == tuning['corpus_sha256']
    qids = [str(r['query_id']) for r in data.audio_items('dev')]
    cache = {str(r['query_id']): r['transcript'] for r in load_jsonl(TRANSCRIPTS)}
    rel = data.load_qrels('dev'); lookup = {rid: i for i, rid in enumerate(ids)}
    relevant = [np.array([lookup[r] for r in rel[q]], dtype=int) for q in qids]
    meta = dict(date=datetime.now(timezone.utc).isoformat(), git_sha=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        queries=len(qids), documents=len(ids), seeds=SEEDS, tuning_sha256=digest(TUNING), transcript_sha256=digest(TRANSCRIPTS),
        corpus_sha256=tuning['corpus_sha256'], source_sha256={p.name: digest(p) for p in HERE.glob('*.py')})
    scoreout = init_task('score_scale', meta)
    print(f'Encoding {len(qids)} dev queries (offline CPU)', flush=True)
    enc_a = LocalEncoder(ROOT/'rag/models/enc_a', device='cpu')
    qa = np.stack([enc_a.encode(cache[q]) for q in qids])
    enc_b = LocalEncoder(ROOT/'rag/models/enc_b', device='cpu')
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
    kout = init_task('rrf', meta)
    orderout = init_task('order', meta)
    sensout = init_task('sensitivity', meta)
    mapout = init_task('mapping', meta)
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
    dump(orderout/'aggregate.json',aggregate(orderrows,('order','strategy','f'),baseline))
    write_csv(sensout/'per_query.csv',sensrows); dump(sensout/'aggregate.json',aggregate(sensrows,('tail_frac','f'),baseline))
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
        (sensout,'Sensitivity analysis only: the choice 0.05 was frozen on practice. Dev results do not select a new choice. Random order only. CIs resample queries after seed averaging. Tail head count is max(10, round(tail_frac * partition_size)), capped by available records, matching core.merge.'),
        (mapout,'Maps use disjoint 80% random corpus training pairs and 20% held-out corpus pairs for each seed. Corpus and query cosine summaries pool normalised predictions. Ridge lambda=0.01 is fixed for diagnosis, not re-tuned. mapped_new_only is a diagnostic using the new corpus with mapped old queries, not the deployed mixed strategy. Query mismatch and weaker mapped retrieval support a transfer limitation, not proof of a specific semantic cause.')]:
        with (out/'README.md').open('a') as fp: fp.write('\n'+text+'\n')
    print('All diagnostics finished',flush=True)

if __name__ == '__main__': main()
