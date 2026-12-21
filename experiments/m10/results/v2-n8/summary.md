# 43 v2-n8: requant variants with flat + expert split

35B-A3B, -sm tensor -fa 1, GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL, llama-bench -p 512 -n 128 -r 3, 2 rounds with alternating order. N=4 = GPUs 2,3,6,7, N=8 = GPUs 0-7. Binary: ~/llama.cpp-m10 (m10-opt f01ba4bf1).

- base: UD-Q4_K_XL
- v1: output.weight Q8_0 -> Q4_K
- v2: all Q8_0 tensors except token_embd -> Q4_K (251 tensors), no imatrix (made 2026-12-19, PPL 5.8778 vs 5.8361 base, 40 chunks)

| model | N=4 pp512 | N=4 tg128 | N=8 pp512 | N=8 tg128 |
|---|---|---|---|---|
| base | 281.7 / 281.6 | 31.40 / 31.45 | 336.3 / 336.3 | 35.04 / 34.87 |
| v1 | 281.4 / 281.4 | 32.20 / 32.24 (+2.5%) | 335.7 / 336.5 | 35.11 / 35.69 (+1.3%) |
| v2 | 280.4 / 279.9 | 35.90 / 35.90 (+14.2%) | 335.5 / 334.9 | 38.35 / 38.62 (+10.2%) |

The old pp drop of v2 (-25%) is gone with the expert split. Next: rebuild v2 with the unsloth imatrix (v2i) and check PPL; same rule for the MTP model (row 47).
