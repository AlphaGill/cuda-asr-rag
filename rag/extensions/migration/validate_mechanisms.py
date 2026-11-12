"""Check original-harness parity and compute uncensored relevant ranks."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[key]='1'
import csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from core import normalise,top,merge,migration_mask
from analyse_mechanisms import write_csv,dump,stats,digest
BASE=ROOT/'results/rag/analysis'

def main():
    old=list(csv.DictReader((ROOT/'results/rag/migration/dev_final/per_query.csv').open()))
    new=list(csv.DictReader((BASE/'order/per_query.csv').open()))
    lookup={(r['query_id'],r['strategy'],r['f'],r['seed']):r for r in old}
    differences=[]; n=0
    metric_names=('Recall@5','Recall@10','Recall@20','Recall@100','MRR@10','NDCG@10')
    for r in new:
        if r['order']!='random':continue
        key=(r['query_id'],r['strategy'],r['f'],r['seed'])
        if key not in lookup:continue
        n+=1
        for m in metric_names:
            delta=float(r[m])-float(lookup[key][m])
            if delta: differences.append(dict(query_id=key[0],strategy=key[1],f=key[2],seed=key[3],metric=m,delta=delta))
    print('Matched rows',n,'nonzero metric differences',len(differences),flush=True)
    dump(BASE/'validation.json',dict(matched_prior_rows=n,nonzero_metric_differences=len(differences),
        maximum_metric_difference=max([abs(r['delta']) for r in differences],default=0),
        source_sha256={p.name:digest(p) for p in HERE.glob('*.py')}))
    if differences: write_csv(BASE/'parity_differences.csv',differences)
    assert not differences, 'Canonical random order must reproduce the frozen harness'
    tuning=json.loads((ROOT/'results/rag/migration/practice_final/tuning.json').read_text())
    emb=ROOT/'rag/data/rag_corpus/embeddings'
    a,b=[np.load(emb/f'corpus_enc_{c}.npy') for c in ('a','b')]
    ids=json.loads((emb/'corpus_enc_a_ids.json').read_text()); ridx={r:i for i,r in enumerate(ids)}
    cache=np.load(BASE/'score_scale/query_vectors.npz');qa,qb,qids=cache['qa'],cache['qb'],cache['qids']
    qrels={}
    for r in csv.DictReader((ROOT/'rag/data/rag_corpus/qrels_dev.tsv').open(),delimiter='\t'):
        if float(r.get('score',1))>0:qrels.setdefault(r['query_id'],[]).append(ridx[r['record_id']])
    records=[]
    for seed in (11,29,47):
        for f in (0.,.1,.25,.5,.75,.9,1.):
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
    write_csv(BASE/'score_scale/relevant_ranks_exact.csv',records)
    summary=[]
    for strategy in ('naive_mix','tailz_mix','rrf_dual'):
        for f in (0.,.1,.25,.5,.75,.9,1.):
            for partition in ('enc_a','enc_b'):
                selected=[r for r in records if r['strategy']==strategy and r['f']==f and r['partition']==partition]
                if not selected:continue
                summary.append(dict(strategy=strategy,f=f,partition=partition,n=len(selected),
                    local_rank=stats([r['local_rank'] for r in selected]),merged_rank=stats([r['merged_rank'] for r in selected]),
                    relevant_in_merged_top10=float(np.mean([r['merged_rank']<=10 for r in selected]))))
    dump(BASE/'score_scale/relevant_rank_summary.json',summary)
    print('Exact relevant-rank rows:',len(records),flush=True)

if __name__=='__main__':main()
