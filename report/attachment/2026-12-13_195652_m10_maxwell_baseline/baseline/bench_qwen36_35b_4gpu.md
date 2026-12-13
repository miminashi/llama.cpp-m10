ggml_cuda_init: found 4 CUDA devices (Total VRAM: 32482 MiB):
  Device 0: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 1: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 2: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 3: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |   1 |           pp512 |         84.17 ± 0.29 |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |   1 |           tg128 |         11.18 ± 0.28 |

build: unknown (0)
