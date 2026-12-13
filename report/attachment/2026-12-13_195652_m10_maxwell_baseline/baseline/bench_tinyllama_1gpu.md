ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8120 MiB):
  Device 0: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   0 |           pp512 |        409.25 ± 1.37 |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   0 |           tg128 |         32.77 ± 0.00 |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   1 |           pp512 |        433.87 ± 0.66 |
| llama 1B Q4_K - Medium         | 636.18 MiB |     1.10 B | CUDA       |  99 |   1 |           tg128 |         36.87 ± 0.02 |

build: unknown (0)
