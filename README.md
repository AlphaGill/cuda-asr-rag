# GPU-Accelerated Speech Recognition & RAG

Two performance questions from a team project at the University of Edinburgh. How should a speech encoder choose a CUDA tile size? How can a search service keep ranking documents while it replaces an embedding model?

| Experiment | Baseline | Result |
| --- | ---: | ---: |
| Encoder FC1 + GELU, RTX 2080 Ti | 14.233 ms | **9.608 ms** with a larger tile |
| Retrieval at 90% random migration | 0.0789 nDCG@10 | **0.4151** with calibrated scores |

## Explore the results on a CPU

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

The demo reads [kernel timings](kernels.csv) and [retrieval scores](retrieval.csv), then merges a synthetic pair of result lists. Document 532 stands out within its own index but disappears when the two lists are sorted by raw score. The example runs offline.

## CUDA kernels

[The tiled matrix multiplication](cuda/csrc/task3_gemm.cu) stages inputs in shared memory and fuses bias and optional GELU into the output step. Increasing the tile width from 16 to 32 sped up a 1,500-row encoder operation by **1.48×**. The single-row language model head took 4.426 ms at tile 32 and only 1.548 ms at tile 8. The implementation selects a tile size by row count. The speedup applies to that encoder operation alone.

The [CUDA sources](cuda/csrc) also implement rotary embeddings, reductions and attention. With Linux, an NVIDIA GPU, the CUDA toolkit and cuBLAS installed, run the kernel tests with the following command.

```sh
make -C cuda test
```

## Search during an embedding migration

[The retrieval module](migration.py) keeps one vector per document. It searches each partition with its matching query encoder. Raw cosine scores from different encoders can occupy different ranges, allowing the smaller partition to dominate the ranking.

The **tail-z** method standardises scores against the highest-scoring 5% of each partition, using at least ten scores where available. The experiment covered 24,000 documents, 125 development queries and three random migration orders. At 90% migration, the calibrated merge recovered most of the all-new index's 0.4181 nDCG@10. Ordering migration by document length or topic weakened this result. Random order matters because the partitions need comparable document populations.

## Scope and credit

Collaborative work by Aryandeep Singh Gill and teammates. This edition includes the team's completed kernels, core ranking code and tests, plus aggregate results and an independent CPU demo. It omits course data, model weights, cluster scripts and private service integrations. The CUDA scaffold and test harness come from [Edinburgh Machine Learning Systems](https://github.com/ed-aisys/edin-mls-26-autumn) under [CC0](LICENSE-CC0.txt). The optional corpus clustering helper uses scikit-learn.
