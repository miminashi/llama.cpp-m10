# 44 host-delay-slope

Branch m10/host-delay-slope (GGML_META_ISSUE_DELAY_US: busy-wait after each graph_compute_async in the meta issue loop). 35B-A3B, -sm tensor, NCCL LL, llama-bench -p 0 -n 128 -r 3, 2 rounds.

| N | d=0 | d=5 | d=10 | d=20 (us) |
|---|---|---|---|---|
| 4 | 27.62 | 27.57 | 27.54 | 27.43 |
| 8 | 31.08 | 31.14 | 30.95 | 30.55 |

Calibration: d=500 at N=4 gives 5.64 t/s (177 ms/token vs 36.2), so about 70 issues per GPU per token (70 x 4 x 500 us = 141 ms).
Injected at d=20: N=4 5.6 ms/token, N=8 11.2 ms/token. Observed increase: N=4 ~0.25 ms, N=8 ~0.55 ms. Slope 0.04-0.05.

Conclusion: host issue is not on the tg critical path (host runs ahead of the GPUs by more than 10 ms per token). The token time is set by GPU work plus allreduce waits. Whole-token / chunk graph capture (row 37) would not help tg.
