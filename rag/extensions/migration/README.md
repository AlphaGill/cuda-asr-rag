# Representation migration harness

All code is in two files: `migration.py` (shared retrieval code plus one subcommand per task;
`migration.py --help` lists them) and `test_migration.py` (unit tests). Run from the repository
root with the `mls-rag` conda environment (`conda activate mls-rag`). No ASR, ELM or Slurm calls,
except that `answers` without `--no-elm` calls ELM.

| Subcommand | Purpose | Earlier script name (in historical `results/` READMEs) |
|---|---|---|
| `run` | practice tuning or frozen dev evaluation, plus costs | `run_migration.py` (with `core.py`, `costs.py`) |
| `plot` | quality-versus-f figures from `aggregate.json` | `plot_migration.py` |
| `answers` | answer candidates for one strategy | `generate_strategy_answers.py` |
| `summarise-answers` | judged answer means, bootstrap, generation cost | `summarise_answers.py` |
| `analyse` | offline mechanism diagnostics | `analyse_mechanisms.py` |
| `validate` | harness parity and uncensored relevant ranks | `validate_mechanisms.py` |
| `plot-mechanisms` | report figures from the diagnostics | `plot_mechanisms.py` |
| `demo` | video demo: raw versus tail-z merge for one query | `demo_migration.py` |
| `fingerprint` | identify the supplied encoders | `fingerprint_encoders.py` |

The subcommands keep the earlier scripts' options and defaults, so their outputs are unchanged.
The enc_b model is downloaded from Hugging Face on first use into the ignored `rag/models/enc_b/`.
Retrieval, query encoding and mapping use CPU. Optional MPS applies only to corpus throughput.

```sh
PYTHONPATH="$PWD/rag:$PWD" python -m unittest rag.extensions.migration.test_migration -v
python rag/extensions/migration/migration.py run --split practice --smoke --out collab/scratch/002/smoke-new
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
Practice selects N from 100/500/1000, RRF k from 10/60/100, and Procrustes versus ridge with lambda
0.001/0.01/0.1. Selection uses mean NDCG@10 at f=0.5 across all practice queries and all three seeds,
with deterministic first-candidate tie breaking. Mapping is chosen with raw merging, then its merge
rule is chosen among raw/z-score/RRF. This staged search is explicit, not exhaustive joint optimisation.
The chosen method is refitted separately on the migrated pairs for each f and seed. Fit-on-all is
labelled `mapped_query_all` and is an upper bound. Dev cannot tune or consume smoke tuning files.

Per-query metrics and timing are in CSV. Aggregate JSON includes mean, standard deviation and range
across migration seeds, plus paired bootstrap differences versus old_only (10,000 resamples of queries,
after averaging seeds). These intervals capture query sampling, not the full uncertainty over migration
orders. Search timing excludes encoding, partition construction and W fitting; fitting is recorded
separately. Byte counts represent serving vectors and W, not process RSS or encoder model memory.
The driver retains both source matrices for experiments, so process RSS exceeds serving-index bytes.

Real runs measure warm batch-one encoding over 200 runs per encoder, verify 200 enc_b documents
against supplied vectors at cosine >=0.999, then measure 1,000 documents at batch sizes 1/16/64 on CPU
and MPS if available. Throughput uses one timed pass per configuration after warmup. Full-corpus times
are explicitly labelled linear projections, excluding loading, I/O and map fitting. Costs depend on text
length and cache state; use repeated independent real runs for stable system-cost conclusions.

Dark figures show seed ranges and use a colour-blind-safe palette at 3.25 inch width. No smoke metric
is evidence of retrieval performance. Real practice is for tuning; reserve dev for final quality claims.

## Answer candidates from cached transcripts

```sh
python rag/extensions/migration/migration.py answers --split dev --transcripts <dev.jsonl> --tuning <practice-run>/tuning.json --strategy rrf_dual --f 0.5 --seed 11 --k 5 --output <fresh-candidates.jsonl> --limit 5 --no-elm
python rag/scripts/evaluate_answers.py --split dev --candidates <fresh-candidates.jsonl> --dry-run --allow-subset
PYTHONPATH="$PWD/rag:$PWD" python -m unittest rag.extensions.migration.test_migration -v
```

Supported strategies: `old_only`, `new_only`, `naive_mix`, `calibrated_mix`, `rrf_dual`,
`mapped_query` (migrated pairs only) and `dual_full`. Serving and the retrieval harness both
use `StrategySearch` in `migration.py`; partition seeds, rounding, maps, tie breaks and merges are shared.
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
encoding includes any first-call warmup; model loading and map fitting are excluded from
these times. Map fit time is recorded separately under `migration`, together with strategy,
fraction, seed, k, prefix, thread count, smoke/no-ELM flags and input SHA256 hashes.

Smoke tuning is accepted only for `--no-elm --split practice` output under
`collab/scratch/003/`. Those outputs are explicitly labelled `SMOKE - not for reporting`.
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
python rag/extensions/migration/migration.py plot-mechanisms
```

It refuses existing task output directories. Outputs default to `results/rag/analysis/` (`--out`
chooses another parent; `validate --base` reads it), with
input/source hashes, query-level metrics and paired query-bootstrap differences. The sensitivity
sweep is labelled as dev sensitivity, and does not replace the practice-selected tail fraction.
The mapping diagnostic fits disjoint 80/20 corpus splits and evaluates both corpus and query
transfer; it does not reselect the frozen map. Print figures use white backgrounds and 8 pt serif
text at 2.6 inch width. Intervals in `mech_scores.pdf` show pooled 5th-95th percentiles around
medians; order-robustness shading shows migration-seed ranges, not confidence intervals.
