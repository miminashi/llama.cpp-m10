# 58 ladder: 施策ごとの寄与 (最終 A/B を兼ねる)

- 実施: 2026-12-25 14:20-14:53 JST (57 soak の直後、`~/fin/chain.sh` から)
- 最終ビルド F = `~/llama.cpp-m10-rmv/build-nccl` (m10-opt `61117ff1b` 相当: 49/62/66/67/68/69 込み)
- 基準ビルド O = `~/llama.cpp-m10-base0/build-nccl` (`483dccd92`、最適化前)
- GPU: N=4 は 0-3、N=8 は 0-7。各 step を 3 巡 (巡の中で step を順番に回す)、各回の開始は GPU 最高 65 °C 以下
- `llama-bench -fa 1 -ngl 99 -p 512 -n 128 -r 2`、モデルは Qwen3.6-35B-A3B UD-Q4_K_XL (rf16 / v5o は再量子化版)
- スクリプト: [ladder.sh](ladder.sh)、生データ: [out/](out/)

> **訂正 (2026-12-25 20 時ごろ):** 最初の版では、最適化前のビルドの tensor N=8 を `GGML_CUDA_ALLREDUCE=flat` で測っていた。最適化前のビルドはこの値を知らず、警告を出して最も遅い `none` で動いていた。`GGML_CUDA_ALLREDUCE=nccl` で測り直し、以下の値を差し替えた (スクリプト: [base0_nccl.sh](base0_nccl.sh))。

## 結果 (3 巡の平均)

| step | ビルド | GPU | 分割 | AllReduce | expert 分割 | モデル | pp512 | tg128 | tg 比 (基準 layer4 比) |
|---|---|---|---|---|---|---|---:|---:|---:|
| base0_layer4 | 基準 | 4 | layer | - | - | base | 84.1 | 11.24 | 1.00 |
| layer4 | 最終 | 4 | layer | - | - | base | 107.0 | 18.18 | 1.62 |
| tensor4_nccl | 最終 | 4 | tensor | NCCL | なし | base | 177.2 | 29.36 | 2.61 |
| tensor4_flat | 最終 | 4 | tensor | flat | なし | base | 177.2 | 34.22 | 3.04 |
| tensor4_flat_split | 最終 | 4 | tensor | flat | あり | base | 280.8 | 36.88 | 3.28 |
| tensor8_flat_split | 最終 | 8 | tensor | flat | あり | base | 352.1 | 41.38 | 3.68 |
| tensor8_rf16 | 最終 | 8 | tensor | flat | あり | rf16 | 340.2 | **41.98** | 3.73 |
| tensor8_v5o | 最終 | 8 | tensor | flat | あり | v5o | 302.1 | 36.65 | 3.26 |
| base0_tensor8_nccl | 基準 | 8 | tensor | NCCL | - | base | 96.6 | 18.32 | 1.63 |
| base0_tensor8 | 基準 | 8 | tensor | none (flat を知らないため) | - | base | 92.5 | 11.92 | 1.06 |

ばらつき: tg の巡間の標準偏差は 0.25 以下。pp512 の tensor8_flat_split だけは 377 / 340 / 339 と 2 つの値に分かれた (1 巡目だけ高い)。rf16 の pp は 3 巡とも 340。pp の N=8 は 340-377 の幅で見ておく。

## わかったこと

- **同じ 4 GPU で、最適化前の layer 分割 11.2 t/s から 36.9 t/s (3.3 倍)、8 GPU で 41.4 t/s (3.7 倍)、router F16 モデルで 42.0 t/s。** pp512 は 84 -> 352 (4.2 倍)。
- 寄与 (tg、上の行から順に積み上げ):
  - カーネル (dp4a なしの mat-vec、FA、ほか) だけで layer4 が 11.2 -> 18.2 (+62%)
  - tensor 分割 (NCCL) で 29.4 (+61%)
  - flat AllReduce で 34.2 (+17%)。pp は変わらない
  - expert 分割で 36.9 (+8%)、pp は 177 -> 281 (+58%)
  - 8 GPU にして 41.4 (+12%)、pp 352 (+25%)
  - router F16 モデルで 42.0 (+1.5%)
- 基準ビルドも NCCL を使えば tensor N=8 で 18.3 t/s (layer N=4 の 1.6 倍)。同じ tensor N=8 どうしの比較では、tg 18.3 -> 41.4 (2.3 倍)、pp 96.6 -> 352 (3.6 倍)。
- v5o (密層 Q5_K) は最終ビルドでは base より 11% 遅い (36.7 vs 41.4)。最適化した Q4_K / Q8_0 の経路に乗らない分が出る。品質は base 比 KLD 0.009 で、速度を落としてまで使う理由はない。
