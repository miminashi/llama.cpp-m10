ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8120 MiB):
  Device 0: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   1 |           tg128 |         36.67 ± 0.02 |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   1 |   tg128 @ d4096 |         33.47 ± 0.01 |

build: unknown (0)
