# 50 n8-gpu-trace

N=8 (GPUs 0-7), flat + expert split, CUDA graphs on, nvprof --print-gpu-trace, llama-bench -p 0 -n 32. Last 16 tokens. Analysis: ana.py / ana2.py / ana3.py, output in ana_g1.txt.

- Wall time under nvprof is 41.8 ms/token (28.6 ms without nvprof). nvprof slows the host issue.
- Compute (all kernels except flat) is 17.4-18.3 ms/token on every GPU, so the GPUs do not differ in speed. Top: mul_mat_vec_q (the dense Q8_0 slices) 7.5 ms, mmv_nodp4a::mv_ids (experts) 3.2-4.1 ms, mul_mat_vec_f (mirrored F32 router and ssm alpha/beta) 2.1 ms, rms_norm / bin_bcast / quantize_q8_1 about 0.65 ms each.
- The flat kernel time goes from 17.9 ms (GPU 0) to 8.1 ms (GPU 7). GPU k starts the flat kernel later by about 7-15 us per index (GPU 7: +104 us median), and all GPUs end at the same time. GPU 7 is fed last by the host and has about 1 ms idle gaps after each flat. Under nvprof the host issue is the pace setter, but the delay slope rerun (host-delay-slope/summary.md) shows the host has about 14 ms of slack without nvprof.
- SM clock during tg128 (dmon_plain.txt): 1137-1150 MHz on all GPUs, max 73 C. No thermal throttle, so row 51 is not needed.
- Conclusion: the biggest part is the compute of the dense Q8_0 slices (7.5 of 18 ms). Fewer bytes (v2 type requant) is the main lever, consistent with row 43 (+10-14% tg).
