ggml_cuda_init: found 15 CUDA devices (Total VRAM: 121810 MiB):
  Device 0: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 1: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 2: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 3: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 4: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 5: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 6: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 7: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 8: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 9: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 10: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 11: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 12: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 13: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
  Device 14: Tesla M10, compute capability 5.0, VMM: yes, VRAM: 8120 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| gpt-oss 120B Q4_K - Medium     |  58.45 GiB |   116.83 B | CUDA       |  99 |   1 |           pp512 |         45.54 ± 0.62 |
| gpt-oss 120B Q4_K - Medium     |  58.45 GiB |   116.83 B | CUDA       |  99 |   1 |           tg128 |          7.77 ± 0.10 |

build: unknown (0)
