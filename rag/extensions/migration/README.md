# Representation migration harness

All code is in two files: `migration.py` (shared retrieval code plus one subcommand per task;
`migration.py --help` lists them) and `test_migration.py` (unit tests). Run from the repository
root with a Python environment that has the RAG requirements plus matplotlib and scikit-learn
(the top-level README sets one up). No ASR, ELM or Slurm calls,
except that `answers` without `--no-elm` calls ELM.

| Subcommand | Purpose |
|---|---|
| `run` | practice tuning or frozen dev evaluation, plus costs (also writes quick-look `plot` figures) |
| `plot` | quick-look quality-versus-f figures from `aggregate.json` (not the report figures) |
| `answers` | answer candidates for one strategy |
| `summarise-answers` | judged answer means, bootstrap, generation cost |
| `analyse` | offline mechanism diagnostics |
| `validate` | harness parity and uncensored relevant ranks |
| `demo` | video demonstration only: raw versus tail-z merge for one query |
| `fingerprint` | identify the supplied encoders |

The report figures come from `report/make_figures.py`. Strategy names in the code map to the
report as follows:

| Code name | Report name |
|---|---|
| `old_only` | enc_a only (baseline) |
| `new_only` | enc_b only (f=1) |
| `naive_mix` | raw mix |
| `calibrated_mix` | top-N z (top-500 z) |
| `tailz_mix` | tail-z |
| `rrf_dual` | RRF of halves |
| `dual_full` | two full indexes + RRF |

Some historical evidence READMEs under `results/` name the earlier per-task scripts
(`run_migration.py`, `generate_strategy_answers.py`, `analyse_mechanisms.py` and so on); each is now
the matching subcommand above, with the same options and defaults.
The enc_b model is downloaded from Hugging Face on first use into the ignored `rag/models/enc_b/`.
Retrieval and query encoding use CPU. Optional MPS applies only to corpus throughput.

```sh
PYTHONPATH="$PWD/rag:$PWD" python -m unittest rag.extensions.migration.test_migration -v
python rag/extensions/migration/migration.py run --split practice --smoke --out scratch/smoke/run
python rag/extensions/migration/migration.py run --split practice --transcripts <practice.jsonl> --out results/rag/migration/practice-plain
python rag/extensions/migration/migration.py run --split dev --transcripts <dev.jsonl> --tuning results/rag/migration/practice-plain/tuning.json --out results/rag/migration/dev-plain
python rag/extensions/migration/migration.py plot results/rag/migration/dev-plain/aggregate.json
```

Use fresh output paths, which are never overwritten. `--bge-prefix` adds the BGE instruction to
queries only and must match between practice and dev. `--threads` sets torch CPU threads (default one).
`--no-mps` skips optional MPS throughput. Input cache must cover the entire requested split, except smoke.
No reference text is used as a real query. Smoke creates five practice queries from relevant documents,
labels all outputs `SMOKE - not for reporting`, and reduces costs to five encoding runs and ten documents.

The single-vector mixed index partitions documents by nested permutations, seeds 11, 29 and 47.
All searches use exact float32 numpy matrix-vector products. Z-score calibration uses the mean and
standard deviation of the top N scores within each sub-index, applied to all its scores before merging.
Practice selects N from 100/500/1000, the tail-z fraction from 0.005/0.01/0.02/0.05/0.1 and RRF k
from 10/60/100. Selection uses mean NDCG@10 at f=0.5 across all practice queries and all three seeds,
with deterministic first-candidate tie breaking; each setting is chosen separately, not by exhaustive
joint optimisation. Dev cannot tune or consume smoke tuning files.

Per-query metrics and timing are in CSV. Aggregate JSON includes mean, standard deviation and range
across migration seeds, plus paired bootstrap differences versus old_only (10,000 resamples of queries,
after averaging seeds). These intervals capture query sampling, not the full uncertainty over migration
orders. Search timing excludes encoding and partition construction. Byte counts represent
serving vectors, not process RSS or encoder model memory.
The driver retains both source matrices for experiments, so process RSS exceeds serving-index bytes.

Real runs measure warm batch-one encoding over 200 runs per encoder, verify 200 enc_b documents
against supplied vectors at cosine >=0.999, then measure 1,000 documents at batch sizes 1/16/64 on CPU
and MPS if available. Throughput uses one timed pass per configuration after warmup. Full-corpus times
are explicitly labelled linear projections, excluding loading and I/O. Costs depend on text
length and cache state; use repeated independent real runs for stable system-cost conclusions.

Quick-look `plot` figures use a dark theme, show seed ranges and use a colour-blind-safe palette at
3.25 inch width; they are not used in the report. No smoke metric
is evidence of retrieval performance. Real practice is for tuning; reserve dev for final quality claims.

## Answer candidates from cached transcripts

```sh
python rag/extensions/migration/migration.py answers --split dev --transcripts <dev.jsonl> --tuning <practice-run>/tuning.json --strategy rrf_dual --f 0.5 --seed 11 --k 5 --output <fresh-candidates.jsonl> --limit 5 --no-elm
python rag/scripts/evaluate_answers.py --split dev --candidates <fresh-candidates.jsonl> --dry-run --allow-subset
PYTHONPATH="$PWD/rag:$PWD" python -m unittest rag.extensions.migration.test_migration -v
```

Supported strategies: `old_only`, `new_only`, `naive_mix`, `calibrated_mix`, `tailz_mix`,
`rrf_dual` and `dual_full`. Serving and the retrieval harness both use `StrategySearch` in
`migration.py`; partition seeds, rounding, tie breaks and merges are shared.
`new_only` serves the complete new index at every supplied f, as a constant reference;
the retrieval harness records that reference at f=1 only. k is restricted to 1 through 100,
matching the harness's ranked-list length. Prefix choice is taken from frozen tuning.

Cache rows require `query_id`, nonempty `transcript`, nonnegative finite `asr_ms` and
`audio_seconds`. Coverage is checked for the selected split/subset, in manifest order.
No ASR is imported. Output uses exclusive creation and is flushed after each row; on failure,
the partial file is preserved and a fresh filename is required. No resume mode is provided.

`--no-elm` skips generator construction entirely, so no dotenv load or API call occurs.
Answers are empty strings, permitted by the supplied evaluator. To generate real answers,
remove `--no-elm`; `ELMGenerator` and `SimpleContextBuilder` remain unchanged. The client
response is observed only to retain prompt/completion token usage when returned by the API.
Do a five-query trial before removing `--limit` for full split generation. Candidate files
remain separate for every strategy/fraction/seed and must never be overwritten.

Row `timing` includes copied cache ASR time, `embedding_ms` keyed by the encoder actually
called, retrieval and generation time, prompt character/word counts, ordered context IDs,
and usage tokens if supplied. Encoders run on CPU with one thread by default. Per-query
encoding includes any first-call warmup; model loading is excluded from these times.
`migration` records strategy, fraction, seed, k, prefix, thread count, smoke/no-ELM flags and
input SHA256 hashes.

Smoke tuning is accepted only for `--no-elm --split practice` output under
`scratch/smoke/`. Those outputs are explicitly labelled `SMOKE - not for reporting`.
Dev and all real generation reject smoke tuning. Corpus embedding hashes must match tuning.

## Migration order and offline mechanism diagnostics

`run --order {random,length,cluster}` selects migration order. The default
retains the original seeded random permutation. `length` uses increasing Unicode character
count, with corpus-row tie breaks, so seeds repeat the same order. `cluster` fits Euclidean
k-means on the unit enc_a corpus vectors (k=20, seed 1729, ten initialisations), then traverses
whole clusters in seed-specific random order. It chooses the whole-cluster prefix nearest the
requested fraction, with earlier prefixes winning ties; `migration_order.json` records the
actual fractions. Cluster mode requires scikit-learn; the other modes retain existing dependencies.

The CPU-only `analyse` command uses the same mask and merge functions, frozen
practice tuning, offline local encoders, and single-query encoding/materialised partition
matvecs matching the original harness:

```sh
python rag/extensions/migration/migration.py analyse --bge-prefix
```

It refuses existing task output directories. Outputs default to `results/rag/analysis/` (`--out`
chooses another parent; `validate --base` reads it), with
input/source hashes, query-level metrics and paired query-bootstrap differences. The sensitivity
sweep is labelled as dev sensitivity, and does not replace the practice-selected tail fraction.
Figure 2 of the report is drawn from these outputs by `report/make_figures.py`.
