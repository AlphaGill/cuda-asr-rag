import json, sys, numpy as np, warnings
warnings.filterwarnings("ignore")
from sentence_transformers import SentenceTransformer
d='~/mls-cw/rag/data/rag_corpus/'
rows=[json.loads(l) for _,l in zip(range(40), open(d+'corpus.jsonl'))]
texts=[r['text'] for r in rows]
A=np.load(d+'embeddings/corpus_enc_a.npy')[:40]; B=np.load(d+'embeddings/corpus_enc_b.npy')[:40]
cands=['sentence-transformers/all-MiniLM-L6-v2','sentence-transformers/all-MiniLM-L12-v2','BAAI/bge-small-en-v1.5','intfloat/e5-small-v2','sentence-transformers/multi-qa-MiniLM-L6-cos-v1','thenlper/gte-small','sentence-transformers/paraphrase-MiniLM-L6-v2','sentence-transformers/msmarco-MiniLM-L6-cos-v5']
local=SentenceTransformer('~/mls-cw/rag/models/enc_a', device='cpu')
E=local.encode(texts, normalize_embeddings=True); print('local enc_a vs A', np.mean(np.sum(E*A,1)).round(4), 'vs B', np.mean(np.sum(E*B,1)).round(4))
for c in cands:
    for prefix in ['', 'passage: ']:
        if prefix and 'e5' not in c: continue
        try:
            m=SentenceTransformer(c, device='cpu'); E=m.encode([prefix+t for t in texts], normalize_embeddings=True)
            print(f'{c:50s} {prefix!r:12s} A={np.mean(np.sum(E*A,1)):.4f} B={np.mean(np.sum(E*B,1)):.4f}', flush=True)
        except Exception as e: print(c, 'ERR', str(e)[:100])
