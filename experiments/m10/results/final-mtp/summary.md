# 最終 MTP 計測: 最終ビルドと基準ビルド、6 種のプロンプト

- 実施: 2026-12-25 14:53-16:05 JST (58 ladder の直後、`~/fin/chain.sh` から)
- 最終ビルド `~/llama.cpp-m10-rmv/build-nccl` (m10-opt `61117ff1b` 相当)、基準ビルド `~/llama.cpp-m10-base0/build-nccl` (`483dccd92`)
- tensor N=8 (GPU 0-7)、`GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL`、llama-server `-c 4096 -np 1`、256 token、thinking off
- temp 0 と 0.6 (top_p 0.95 / top_k 20 / seed = 巡番号)、2 巡の平均。K=0 は MTP なし、K=2 は `--spec-type draft-mtp --spec-draft-n-max 2`
- 表の値は t/s、括弧内は draft の採択率
- スクリプト: [all.sh](all.sh)、[run.sh](run.sh)、集計 [ana.md](ana.md) (`python3 ../mtp-requant/ana.py n8_*`)

> **訂正 (2026-12-25 20 時ごろ):** 最初の版では、最適化前のビルドの tensor N=8 を `GGML_CUDA_ALLREDUCE=flat` で測っていた。最適化前のビルドはこの値を知らず、警告を出して最も遅い `none` で動いていた。`GGML_CUDA_ALLREDUCE=nccl` で測り直し、以下の値を差し替えた (スクリプト: [../ladder/base0_nccl.sh](../ladder/base0_nccl.sh)、データは n8_base0_nccl/)。

## まとめ (6 プロンプトの平均 t/s、temp 0 / 0.6)

| ビルド | モデル | K=0 | K=2 | K=2 の利得 |
|---|---|---|---|---|
| 基準 (NCCL) | base | 18.1 / 18.1 | 29.5 / 29.9 | +63% / +65% |
| 基準 (none) | base | 11.1 / 11.0 | 22.3 / 22.3 | +101% / +103% |
| 最終 | base | 40.0 / 41.1 | **44.8 / 46.1** | +12% / +12% |
| 最終 | rf16 | 41.2 / 41.9 | 44.3 / 45.8 | +8% / +9% |
| 最終 | v2o | 38.3 / 39.0 | 42.3 / 41.1 | +10% / +6% |
| 最終 | v5o | 36.8 / 37.3 | 40.4 / 40.7 | +10% / +9% |

最終ビルドの base、K=2 のプロンプト別 (temp 0.6): code 48.3 (0.82)、prose 43.0 (0.69)、tool 48.1 (0.92)、ja 36.5 (0.50)、math 49.8 (0.88)、json 50.9 (0.93)。

## わかったこと

- **MTP あり同士で、基準 (NCCL) 29.9 t/s -> 最終 46.1 t/s (1.5 倍)。MTP なし同士では 18.1 -> 41.1 (2.3 倍)。**
- 最終ビルドでは MTP の利得が +12% に縮んだ (12-23 の kquant ビルドでは +19%、基準ビルド (NCCL) では +63〜65%)。1 token の検証コストより、1 token の decode が速くなった分が大きいため。
- 日本語 (採択率 0.50) では K=2 が MTP なしより遅い (36.5 vs 41.3)。散文は +4%。コード・JSON・数学・tool は +17〜+24%。
- 最速は最終ビルドの base + MTP (平均 46 t/s)。rf16 は MTP なしで +1.9〜+2.9% 速いが、MTP ありではほぼ同じ (45.8 vs 46.1)。
- 採択率は再量子化モデルでも base とほぼ同じ。v2o / v5o は K=0 が遅いので、K=2 でも base を超えない。
