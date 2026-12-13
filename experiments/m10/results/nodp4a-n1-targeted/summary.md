# nodp4a-port (n=1 only variant), targeted run

commit: m10/nodp4a-port b8d4824f1 (mmv-nodp4a only for ne11 == 1, MMVQ for 2-8, mm-nodp4a for 9-256)
GPU2 (1 GPU), GPU4-7 (4 GPU). Not the full bench.sh suite (time limit before pause).

correctness: test-backend-ops MUL_MAT q4_K/q5_K/q6_K (contiguous): all OK

| op (m=4096) | baseline us | variant us | change |
|---|---:|---:|---:|
| q4_K n=1 k=14336 | 962.96 | 645.48 | +49.2% |
| q5_K n=1 k=14336 | 1078.64 | 855.59 | +26.1% |
| q6_K n=1 k=14336 | 1189.98 | 1130.31 | +5.3% |
| q4_K n=1 k=4096 | 325.20 | 186.63 | +74.2% |
| q4_K/q5_K/q6_K n=2-8 | - | - | within +-1% |

| llama-bench | baseline t/s | variant t/s | variant + GGML_CUDA_GRAPHS_PRE_VOLTA=1 |
|---|---:|---:|---:|
| TinyLlama Q4_K_M pp512 (GPU2) | 435.94 | 442.65 | 447.18 |
| TinyLlama Q4_K_M tg128 (GPU2) | 36.93 | 59.61 (+61%) | 62.47 (+69%) |
| Qwen3.6-35B-A3B pp512 (GPU4-7) | 84.76 | 100.45 (+18.5%) | 100.36 |
| Qwen3.6-35B-A3B tg128 (GPU4-7) | 11.12 | 11.20 | 11.36 |

First port (mmv-nodp4a also for n=2-4, mm-nodp4a for n=5-256) regressed n=2-8: q6_K n=4 -46%, q5_K n=8 -37%, q4_K n=8 -22%.
