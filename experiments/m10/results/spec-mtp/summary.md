# 32 spec-mtp (Qwen3.6-35B-A3B-MTP UD-Q4_K_XL, llama-server, -sm tensor N=4, NCCL LL)

m10-opt 39730e859 build-nccl, GPUs 0-3, -fa 1 -c 4096 -np 1, temp 0, max_tokens 256, thinking off, 2 rounds (each K: server restart, cool to <=65 C).

| K | code t/s (acc) | prose t/s (acc) | tool t/s (acc) | mean | vs K=0 |
|---|---|---|---|---|---|
| 0 | 27.35 | 27.50 | 27.34 | 27.40 | - |
| 1 | 31.95 (0.89) | 31.02 (0.81) | 31.66 (0.93) | 31.54 | +15.1% |
| 2 | 34.51 (0.84) | 29.98 (0.64) | 34.34 (0.84) | 32.94 | +20.2% |
| 3 | 32.77 (0.71) | 27.27 (0.51) | 33.50 (0.73) | 31.18 | +13.8% |

acc = draft_n_accepted / draft_n. Rounds agree within 2%.

Output vs K=0 (greedy): code/tool same for K=1,2; prose diverges at char 61 for all K (near-tie token, "European Renaissance" vs "Democratization of Knowledge"); K=3 diverges for code (char 698) and tool (char 7, key name). Same output in both rounds, so it is batch-size numerics (verify batch k+1 vs 1 token), not nondeterminism.

Run: `G=0,1,2,3 OUT=n4 bash run.sh` (run.sh, prompt_*.txt in this dir).

## N=8 (row 45), GGML_CUDA_ALLREDUCE=flat, m10-opt 7e1ea62b4 + delay patch at 0 (llama.cpp-m10-d), GPUs 0-7, 2 rounds

| K | code t/s (acc) | prose t/s (acc) | tool t/s (acc) | mean | vs K=0 |
|---|---|---|---|---|---|
| 0 | 31.37 | 32.14 | 31.38 | 31.63 | - |
| 1 | 34.25 (0.89) | 34.34 (0.81) | 34.28 (0.93) | 34.29 | +8.4% |
| 2 | 36.81 (0.84) | 31.04 (0.58) | 37.28 (0.84) | 35.04 | +10.8% |
| 3 | 34.27 (0.68) | 29.96 (0.52) | 38.58 (0.80) | 34.27 | +8.4% |

Draft p_min defaults to 0, so the verify shape is already fixed at K+1 (the p-min 0 test from row 45 is moot).

## N=8 with expert split (row 46), LLAMA_SPLIT_EXPERTS=1, flat, m10-opt f01ba4bf1, GPUs 0-7, 2 rounds

| K | code t/s (acc) | prose t/s (acc) | tool t/s (acc) | mean | vs K=0 |
|---|---|---|---|---|---|
| 0 | 33.59 | 34.50 | 32.53 | 33.54 | - |
| 1 | 36.11 (0.90) | 36.71 (0.82) | 35.72 (0.93) | 36.18 | +7.9% |
| 2 | 42.88 (0.84) | 38.78 (0.64) | 42.45 (0.83) | 41.37 | +23.3% |
| 3 | 41.86 (0.72) | 35.38 (0.51) | 44.88 (0.80) | 40.71 | +21.4% |

With the expert split, the verify batch spreads over all GPUs: K=2 gain grows from +10.8% to +23.3%, and K=2 reaches 41.4 t/s (vs 35.0 without split).

## N=4 with expert split, LLAMA_SPLIT_EXPERTS=1, flat, m10-opt f01ba4bf1, GPUs 0-3, 2 rounds

| K | code t/s (acc) | prose t/s (acc) | tool t/s (acc) | mean | vs K=0 |
|---|---|---|---|---|---|
| 0 | 30.44 | 30.80 | 30.04 | 30.43 | - |
| 1 | 34.70 (0.89) | 33.21 (0.78) | 33.66 (0.88) | 33.86 | +11.3% |
| 2 | 40.82 (0.84) | 34.23 (0.60) | 40.81 (0.83) | 38.62 | +26.9% |
| 3 | 37.41 (0.66) | 32.71 (0.50) | 43.03 (0.80) | 37.72 | +24.0% |
