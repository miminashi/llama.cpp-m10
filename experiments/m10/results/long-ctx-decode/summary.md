# 長いコンテキストでの tg 低下の原因と FA デコードカーネルの改善

- 実施日時: 2026年12月24日 (JST)
- ブランチ `m10/long-ctx-decode` (base: `805496b6c` m10-opt)。サーバ t120h-m10、Tesla M10 (cc 5.0、GM107、5 SM/GPU)、CUDA 12.8
- ビルド: `cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so`
  - A (base) = `~/llama.cpp-m10-mvgn/build-nccl` (m10-opt と同じコード)、B (new) = `~/llama.cpp-m10-lcd/build-nccl`
- モデル: `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (qwen35moe、40 層のうち full attention は 4 層ごとの 10 層、n_head 16、n_head_kv 2、head 256、GQA 8)
- 本番構成: GPU 0-7、`-sm tensor -fa 1 -ngl 99`、`GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR`、KV f16
- 参照: [prod-shape](../prod-shape/summary.md)、[fa-dec-q8-ab](../fa-dec-q8-ab/summary.md)、[n8-gpu-trace](../n8-gpu-trace/summary.md)

## 前提・目的

prod-shape (施策 61) で tg128 が 34.1 (d=0) から 29.2 (16k)、24.3 (32k) t/s に落ち、KV を q8_0 にしても変わらなかった。
深さで伸びる処理を特定し、安く直せるなら直す。

## 1. プロファイル (nsys、tg32、tg 部分のみ)

`prof.sh` (nsys `-t cuda --cuda-graph-trace=node`、llama-bench `-p 0 -n 32 -d D -r 1`、base ビルド) と `ana.py` (prefill の最後のカーネル以降を tg とみなし、GPU ごとのカーネル時間をトークン数で割る)。
値は 1 トークンあたりの ms、8 GPU の平均 / 最大の GPU。nsys 下なので壁時計は遅いが、カーネル時間はそのまま使える。

| kernel | d=0 平均 | d=0 最大 | d=16k 平均 | d=16k 最大 | 増分 (平均) |
|---|---:|---:|---:|---:|---:|
| flash_attn_tile (f16 KV の FA) | 0.069 | 0.086 | 1.803 | 2.173 | +1.734 |
| flash_attn_combine_results | 0.013 | 0.017 | 0.013 | 0.016 | 0 |
| ggml_cuda_ar_flat_kernel (待ちを含む) | 14.763 | 18.322 | 18.273 | 21.293 | +3.51 (待ち) |
| mul_mat_vec_q | 7.516 | 7.794 | 7.454 | 7.634 | -0.06 |
| mul_mat_vec_f | 2.078 | 2.166 | 2.034 | 2.042 | -0.04 |
| mvg_ids + mv_ids | 2.974 | | 2.910 | | -0.06 |
| rms_norm + k_bin_bcast + quantize_q8_1 | 1.954 | | 1.916 | | -0.04 |
| gated_delta_net_cuda | 0.525 | 0.548 | 0.523 | 0.525 | 0 |
| k_set_rows | 0.010 | 0.012 | 0.010 | 0.012 | 0 |

- 深さで伸びるのは FA カーネルだけ。GDN (状態は固定長)、マスク、set_rows、CPU 側は変わらない。flat の伸びは FA を待つ時間。
- n_head_kv = 2 なので、tensor split では各 full attention 層の KV ヘッドは 8 GPU のうち 2 GPU に 1 ヘッドずつ載る (層ごとにローテーション)。1 層の FA は 1 GPU が 1 KV ヘッド (Q 8 ヘッド) を処理する時間で決まり、残りの 6 GPU は allreduce で待つ。
- d=16k の FA は 1 回 0.72 ms (1.80 ms x 8 GPU / 20 回)。10 層が直列なので 1 トークンで約 7 ms がクリティカルパスに乗る。

単体 (test-backend-ops perf に追加したケース hsk=256, nh=1, GQA 8, nb=1、base コード、GPU 12):

| kv | tile (f16) | dec_nodp4a (q8_0) |
|---:|---:|---:|
| 4096 | 193 us | 196 us |
| 16384 | 712 us | 739 us |
| 32768 | 1404 us | 1463 us |

f16 32k の KV 1 ヘッドは 32 MiB なので 1404 us は 23 GB/s。q8_0 (17 MiB) もほぼ同じ時間で 12 GB/s。どちらも帯域ではなく並列度で詰まっている。nvprof で見ると、どちらもグリッドは 5 ブロック (1 SM に 1 ブロック):

- tile: 256 スレッド、83 レジスタ、共有メモリ 41.5 KB → 1 SM 1 ブロック、8 warp
- dec_nodp4a (q8_0): 128 スレッド、224 レジスタ、共有メモリ 32.25 KB (warp ごとの結果バッファ `sm_acc[NW][G][D]`) → 1 SM 1 ブロック、4 warp

KV を q8_0 にしても速くならなかったのはこのため (q8_0 のカーネルも 4 warp/SM でレイテンシを隠せない)。

## 2. 変更 (commit `284e31807`)

1. `fattn-dec-nodp4a.cuh`: ブロック内の warp 結果の統合を、warp ごとのバッファ (NW x G x D float = 32 KB) から 1 つのバッファ (8 KB) への順番の加算に変えた。各 warp は先にブロック内の最大値でスケールする。共有メモリが 8.25 KB になり、レジスタで決まる 2 ブロック/SM (8 warp) まで載る。launch_fattn が occupancy から決める parallel_blocks も 5 から 10 になる。
2. `fattn.cu`: dec_nodp4a を f16 KV でも使う (カーネルは KV_F16 の読み出しを元から持っていた)。条件は cc < 6.0 (Maxwell) かつ K/V 行数 > 1024。短い KV では tile カーネルの方が速い (下表。dec_nodp4a は起動あたりの固定費が約 40 us 大きい)。カバー判定を `ggml_cuda_flash_attn_ext_dec_nodp4a_covered` に分け、`ggml_cuda_get_best_fattn_kernel` でも VEC を返すようにした (f16 変換用の一時領域を確保しないため)。q8_0 KV の経路は変わらない (統合の変更だけ)。
3. `test-backend-ops.cpp`: eval に GQA 4/8、hs 128/256、nb 1/2/4、kv 2048、f16/q8_0 のケース (24 件) を追加。perf にデコードのケース (kv 512-32768) を追加。

試して採らなかったもの (GPU 13 単体、kv=32k、比較対象は f16 653 / q8_0 695 us):

- butterfly の選択をビットマスクから三項演算子 (SEL) へ: f16 724 / q8_0 675 us。本番の f16 が遅くなるので不採用
- `__launch_bounds__(128, 3)` で 3 ブロック/SM: f16 710 / q8_0 765 us (レジスタ不足で遅い)
- 次ステップの K/V 行の先読み (ダブルバッファ): f16 814 / q8_0 809 us (レジスタ増で遅い)
- 最大値が変わらない時の acc 再スケールの省略 (`__any_sync`): f16 683 / q8_0 703 us (改善なし)

## 3. 結果

### 単体 (test-backend-ops perf、hsk=256, nh=1, GQA 8, nb=1、GPU 13、us/run)

| kv | tile f16 (base) | new f16 | new q8_0 |
|---:|---:|---:|---:|
| 512 | 33.9 | 34.9 (tile) | 52.7 |
| 1024 | 53.2 | 53.3 (tile) | 62.6 |
| 2048 | 96.8 | 81.7 | 80.2 |
| 4096 | 186.8 | 121.5 | 125.2 |
| 16384 | 703.2 | 347.1 | 363.2 |
| 32768 | 1380.7 | 651.0 | 684.3 |

tile f16 (base) は同じバイナリで f16 の経路を一時的に切って計測した値 (一時コード、コミットなし)。
32k の f16 は 32 MiB / 651 us = 52 GB/s。q8_0 (base 1463 us) も 2.1 倍速い。

### test-backend-ops -o FLASH_ATTN_EXT (eval、GPU 12)

- base: 4521 OK、0 FAIL (not supported 1635)
- new: 4545 OK、0 FAIL (not supported 1635)。追加した 24 件 (f16 kv=2048 は新しい経路) を含む

### perplexity (wikitext-2 test、本番構成、`ppl.sh`)

`-ub 1` で全トークンをデコード経路で処理する。値は決定的 (同じビルドの再実行で全チャンク一致)。

| 条件 | A (base) | B (new) |
|---|---:|---:|
| -c 512 --chunks 10 -ub 1 (B は f16 を全長で dec_nodp4a にした版) | 7.0897 | 7.0777 |
| -c 512 --chunks 10 -ub 512 (prefill 経路、参照) | 7.0876 | - |
| -c 2048 --chunks 3 -ub 1 (最終版、kv > 1024 で dec_nodp4a) | 6.1453 | 6.1342 |

統計誤差 (±0.27-0.35) に対して差は 0.2 % 以下で、prefill 経路 (7.0876) との差も A と同程度。MoE の経路選択が小さな数値差で変わるので、デコード経路どうしでもこの程度は揺れる。

### End-to-end A/B (本番構成、llama-bench -p 0 -n 128 -d D -r 1、交互、各回 全 GPU 65 °C 以下から開始、`ab.sh`)

| depth | 順序 | A (base) t/s | B (new) t/s | B/A (平均) |
|---:|---|---|---|---:|
| 0 | A B A B | 34.37 / 34.43 | 34.46 / 34.47 | +0.2 % |
| 16384 | A B B A | 29.26 / 29.27 | 32.39 / 32.69 | +11.2 % |
| 32768 | A B B A | 24.23 / 24.21 | 29.70 / 29.60 | +22.4 % |

- 32k の 1 トークンは 41.3 ms → 33.7 ms (-7.6 ms)。d=0 (29.1 ms) との差は 12.2 ms から 4.7 ms に縮んだ
- 32k の計測は prefill (約 5 分) を含み、終了時 84-85 °C
- f16 を全長で dec_nodp4a にした最初の版は d=0 で 33.89 → 33.65 (-0.7 %、A B A B B A) だったので、f16 は kv > 1024 に限った

## 4. 残り

- 1 層の FA は 2 GPU (KV ヘッド 2 つ) でしか並列にならず、6 GPU が待つ。KV を系列方向にも分けて 8 GPU で処理すれば FA は約 1/4 になるが、meta バックエンドの KV 分割と部分結果 (max と sum) の統合が要るので大きな変更になる。
- dec_nodp4a は 32k f16 で 52 GB/s、q8_0 は演算 (変換とバタフライ) で律速。q8_0 KV の利点は今もメモリ量だけ。
- dec_nodp4a の起動あたりの固定費 (約 40 us) の原因は未確認 (大きく展開したカーネルの命令キャッシュのミスを疑っている)。q8_0 KV の短い文脈では base から同じ。

## 再現方法

```bash
# サーバ上。このディレクトリのスクリプトを ~/lcd に置く
cd ~/lcd
# プロファイル (base ビルド)
./prof.sh ~/llama.cpp-m10-mvgn/build-nccl/bin 0 p_d0
./prof.sh ~/llama.cpp-m10-mvgn/build-nccl/bin 16384 p_d16k
nsys export --type sqlite -o p_d16k.sqlite p_d16k.nsys-rep && python3 ana.py p_d16k.sqlite
# 単体
bash faperf.sh ~/llama.cpp-m10-lcd/build-nccl 13
CUDA_VISIBLE_DEVICES=12 ~/llama.cpp-m10-lcd/build-nccl/bin/test-backend-ops -o FLASH_ATTN_EXT -b CUDA0
# perplexity (後ろの -c/--chunks が優先される)
ORDER="A B" ./ppl.sh
ORDER=A UB=512 TAG=ub512 ./ppl.sh
ORDER="A B" EXTRA="-c 2048 --chunks 3" TAG=c2k ./ppl.sh
# A/B
./ab.sh 0 "A B A B"; ./ab.sh 16384 "A B B A"; ./ab.sh 32768 "A B B A"
```
