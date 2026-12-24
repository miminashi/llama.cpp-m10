# 61 prod-shape: 本番に近い条件での速度 (2026-12-24、途中)

ビルド: `~/llama.cpp-m10-mvgn/build-nccl` (m10-opt ea51905d7 相当、kquant-mvgn)。N=8 (GPU 0-7)、tensor split + flat + NCCL LL、FA on、KV f16。iLO MaximumCooling。各計測は全 GPU 65 °C 以下から開始。

## コンテキストの深さと速度 (llama-bench -p 512 -n 128 -d D -r 1、`depth.sh`)

| model | depth | pp512 (t/s) | tg128 (t/s) | 計測後の最高温度 |
|---|---|---|---|---|
| base | 0 | 329.6 | 34.05 | 63 |
| base | 4096 | 245.5 | 33.81 | 66 |
| base | 16384 | 150.8 | 29.17 | 75 |
| base | 32768 | 99.3 | 24.26 | 85 |
| v2o | 0 | 333.3 | 36.96 | 65 |
| v2o | 4096 | 241.1 | 36.13 | 68 |
| v2o | 16384 | 150.3 | 31.09 | 75 |
| v2o | 32768 | 95.9 | 25.54 | 84 |

- tg は 4k まではほぼ落ちないが、16k で -14%、32k で -29% (base)。pp は 4k で -26%、32k で -70%
- 32k の計測は深さ分の prefill (32k token、約 5 分) を含むので 85 °C まで上がる
- GPU 別メモリは llama-bench 終了後に取ったため 0 MiB で無効 (llama-server で取り直す)
