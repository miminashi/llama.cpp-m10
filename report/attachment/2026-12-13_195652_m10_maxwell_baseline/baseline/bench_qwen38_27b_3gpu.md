ggml_cuda_init: found 3 CUDA devices (Total VRAM: 24362 MiB):
  Device 0: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 1: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 2: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | CUDA       |  99 |   1 |           pp512 |         18.39 ± 0.04 |
| qwen35 27B Q4_K - Medium       |  16.34 GiB |    27.32 B | CUDA       |  99 |   1 |           tg128 |          2.01 ± 0.01 |

build: unknown (0)
