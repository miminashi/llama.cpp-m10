# 62 mmvq-slice-shape: N=8 slice 形状の Q8_0 mat-vec

- 実施: 2026-12-24 16:20-18:40 JST、ブランチ `m10/mmvq-slice-shape` (base: m10-opt `90bfe6174`)
- 結果: **keep 候補**。Q8_0 の n=1 mat-vec を fp32 活性化で計算する新カーネル (mvq8 / mvq8s) にして、毎回の q8_1 量子化カーネルを省いた。Qwen3.6-35B-A3B N=8 tg128 **35.84 -> 36.93 t/s (+3.0%、4 組)**、最終版の確認 2 組で **36.00 -> 37.31 (+3.6%)**。すべての組で B が上。
- 数値は変わる (活性化を量子化しないので精度は上がる方向)。decode PPL (-ub 1) 7.0897 -> 7.0802、batch PPL (-ub 512、MMQ 経路なので影響なし) は 7.0740 で同一。

## 前提・目的

- 本番は Qwen3.6-35B-A3B UD-Q4_K_XL を 8 GPU の `-sm tensor` + expert split で動かす。n8-gpu-trace (50) で dense Q8_0 の `mul_mat_vec_q` が 1 トークン約 7.5 ms (計算 18 ms 中) と最大で、小さい slice では約 36 GB/s とされた。
- 目的: slice 形状で launch パラメータ / カーネルを見直して帯域を上げ、e2e tg を A/B する。

## 実際の形状 (GPU ごと、K x M、1 トークンの回数)

デバッグ出力で確認。dense はすべて Q8_0。shared expert は qwen35moe では **mirrored** (全 GPU が全体を計算)。

| 重み | K (ne00) | M (ne01) | 回数/token/GPU |
|---|---:|---:|---:|
| attn_qkv (GDN 30)、attn_q (attention 10、attention 層を持つ GPU 3 は 4096 行) | 2048 | 1024 | 40 |
| attn_gate (30)、ffn_up_shexp / ffn_gate_shexp (40+40、mirrored) | 2048 | 512 | 110 |
| ssm_out (30)、attn_output (10)、ffn_down_shexp (40、mirrored) | 512 | 2048 | 80 |
| output | 2048 | 31040 | 1 |

「約 256x2048」ではなく、512-1024 行 x 2048 と 2048 行 x 512 が主。

## 何が時間を食っているか (q8bench、CUDA graph で 100 回連続、GPU 14)

`q8bench.cu` は重みを 32 MB 超のコピーで回し (L2 に乗らない)、ggml と同じく graph 再生で 1 回あたりの時間を測る。`read_full` は同じバイト数を uint4 で読むだけの下限。新 = 最終版の `launch_q8_0`。

| m x k | read_full us | MMVQ (現行 2x4) us | quantize + MMVQ us | 新 us |
|---|---:|---:|---:|---:|
| 64 x 2048 | 4.63 | 5.98 | 8.87 | 6.30 |
| 256 x 2048 | 10.20 | 12.44 | 15.32 | 12.06 |
| 512 x 2048 | 17.32 | 20.63 | 23.22 | 21.29 |
| 1024 x 2048 | 32.02 | 37.33 | 40.38 | 37.85 |
| 2048 x 512 | 17.39 | 19.88 | 22.38 | 20.48 |
| 1024 x 512 | 10.19 | 12.36 | 15.04 | 12.83 |
| 2048 x 2048 | 61.52 | 70.59 | 74.43 | 72.14 |
| 4096 x 2048 | 120.09 | 138.73 | 140.65 | 140.73 |
| 8192 x 2048 | 237.29 | 273.45 | 275.94 | 272.93 (mvq8s) |
| 31040 x 2048 | 891.45 | 1025.35 | 1029.70 | 1011.41 (mvq8s) |
| 62080 x 2048 | 1780.32 | 2049.23 | 2055.01 | 2001.36 (mvq8s) |
| 2048 x 4096 | 120.08 | 140.94 | 144.20 | 142.49 |
| 4096 x 14336 | 823.67 | 985.20 | 990.19 | 983.90 (mvq8s) |
| 14336 x 4096 | 823.67 | 956.47 | 960.37 | 921.94 (mvq8s) |

GB/s (重みバイト / quantize 込みの時間): 512x2048 48 -> 52、1024x2048 55 -> 59、2048x512 50 -> 54、256x2048 38 -> 46、output 66 -> 67 GB/s。

- 小さい形状が遅い主因は帯域ではなく固定費。空カーネルでも graph 内で約 1.1 us、読むだけのカーネルでも 512x2048 で 17.3 us (76 GB/s なら 14.6 us) で、1 カーネルあたり約 2.7 us の立ち上がりと後始末がある。現行 MMVQ はこの下限より 2-5 us 遅いだけで、パラメータでは詰められなかった。
- 一方 MMVQ の前に毎回 `quantize_q8_1` (src1 を q8_1 にする別カーネル) が走り、graph 内で 2.5-2.9 us かかる。1 トークン 1 GPU で約 250 回。ここを削った。

## 試したこと

| 案 | 結果 |
|---|---|
| MMVQ の nwarps x rows_per_block を 1-8 x 1-8 で sweep (q8_1 のまま) | 現行 2x4 が全形状でほぼ最良 (差 2% 以内)。drop |
| K ループの unroll 2/4 (bit 一致) | 2-10% 遅い。drop |
| 重みを 32 bit 整列ロード + byte_perm、VDR 2/4/8 (q8_1 のまま) | VDR 2 は同等、VDR 4/8 は 30-90% 遅い (dp4a エミュレーションで命令律速)。drop |
| 全ロードを先に出す (2/4 反復分の prefetch) | 5-50% 遅い。drop |
| fp32 活性化 + MMVQ と同じ割り当て (mvq8: 2 warp x 4 行、1 ブロックを 4 レーンで 8 重みずつ、int8 -> float は byte_perm で 2^23 の下位バイトに入れて 1 回引く) | MMVQ 単体と同等で quantize が要らない。採用 |
| fp32 活性化 + 32 行 x 8 ブロックを 16 byte ロードで共有メモリに置く (mvq8s、次のタイルを先読み) | 小さい形状は遅い (同期と CTA 数不足) が、8192 行以上か k >= 8192 で MMVQ より 1-4% 速い。大きい形状だけ採用 |
| q8_1 量子化を MMVQ カーネル内で行う (bit 一致のまま quantize を省く) | CTA ごとに 2048 要素の除算をやり直す分が 1 カーネル分の起動より重いと見積もり、実装せず |

移植でつまずいた点 (記録):
1. mvq8s の共有メモリが 1 word 足りず、最後の行の最後のブロックで範囲外読み -> 4096 行の attn_q (GPU 3) で illegal memory access (bench には余白があり出なかった)。tile を +16 byte にし、test-backend-ops に mvq8s を通るケース (8195 行、k = 8192) を足した。
2. 最初の mvq8 は `__launch_bounds__` の min blocks なし + 行ポインタ配列 + 64 bit 積で、bench の同等品より 50-80% 遅く、e2e が 35.9 -> 33.1 t/s に落ちた (data/ab_bad、data/nvprof_B_first_port.txt)。bench にヘッダを直接 include して比べ、同じ速さにした。mvq8s もタイル読みの 64 bit 積を外して 6% 戻した。

## e2e A/B (Qwen3.6-35B-A3B UD-Q4_K_XL、N=8、tg128 -r 3)

A = `~/llama.cpp-m10-lcd/build-nccl` (m10-opt)、B = `~/llama.cpp-m10-mss/build-nccl`。毎回 GPU <= 65 C から開始、watchdog (wdpid.sh) は発火せず (~/v2/ABORT なし)。

mvq8s のしきい値 4096 行 (data/ab_t4096):

| round | A t/s | B t/s |
|---|---:|---:|
| r1 (A 先) | 35.52 | 36.99 |
| r2 (B 先) | 36.02 | 37.05 |
| r3 (A 先) | 35.95 | 36.91 |
| r4 (B 先) | 35.87 | 36.78 |
| 平均 | 35.84 | 36.93 (+3.0%) |

最終版 (しきい値 8192 行、GPU 3 の 4096 行 attn_q も mvq8) の確認 (data/ab_final):

| round | A t/s | B t/s |
|---|---:|---:|
| r1 (A 先) | 36.13 | 37.26 |
| r2 (B 先) | 35.87 | 37.35 |
| 平均 | 36.00 | 37.31 (+3.6%) |

nvprof (tg32、8 GPU 合計、しきい値 4096 版): Q8_0 の mat-vec + quantize が 2.013 s (MMVQ 1.844 + quantize 0.169、quantize 59400 回) -> 1.842 s (mvq8 1.467 + mvq8s 0.371 + 残りの quantize 0.004) で -8.5%。カーネル数は 1 トークン 1 GPU で約 230 減る (間の隙間も減る)。

1 GPU (GPU 14) の dense Q8_0 モデル tg128 (2 回ずつ): Qwen3-4B-Q8_0 14.17 -> 14.61 (+3.1%)、Qwen3.5-0.8B-Q8_0 62.6 -> 63.5 (+1.4%)。

## 正しさ

- test-backend-ops (GPU 14): `-o MUL_MAT -p type_a=q8_0` 全 OK (追加ケース含む)、`-o MUL_MAT_ID` 1674 OK (A と同じ)。
- `-o MUL_MAT` 全体は A も B も既存の `GGML_ASSERT(convert_func != nullptr)` (ggml-cuda.cu:2013、nvfp4 などの大きい形状) で途中終了する。nvfp4 を除いても別の大形状で同じ assert。終了までの OK は A 1288 / B 1296 (B は追加 8 ケース分多い)、FAIL 0。この assert は A でも出るので今回の変更とは無関係。
- PPL (wikitext-2、c=512、10 chunks、N=8): `-ub 1` (decode 経路) A 7.0897 / B 7.0802、`-ub 512` A 7.0740 / B 7.0740。
- 新カーネルと double 参照の差は相対 1e-4 程度 (q8bench の maxrel)。MMVQ とは bit 一致しない (活性化を q8_1 にしないため)。

## 変更点

- `ggml/src/ggml-cuda/mmv-nodp4a.cuh`: `mvq8` (既定)、`mvq8s` (8192 行以上か k >= 8192、16 byte 整列の行、nb % 8 == 0)、`launch_q8_0`。
- `ggml/src/ggml-cuda/mmvq.cu`: cc < 6.1 の NVIDIA で Q8_0、n=1、ids なし、fusion なし、src1 が 16 byte 整列の f32 なら `launch_q8_0`。`GGML_CUDA_NO_MMV_Q8_0=1` で従来の MMVQ に戻る。
- `tests/test-backend-ops.cpp`: eval に Q8_0 n=1 (m = 33 / 8195、k = 96 / 512 / 2048 / 4128 / 8192)、perf に slice 形状 (64x2048、2048x512、1024x512、31040x2048、2048x4096)。

## 残り / 次の候補

- shared expert が qwen35moe では mirrored で、各 GPU が 3 x 1.1 MB x 40 層 = 約 134 MB/token (GPU あたり Q8_0 dense 読み出しの約 3 分の 1) を重複して読む。dsv4 / glm5_next と同じく up/gate を AXIS_1、down を AXIS_0 (partial、routed expert の partial と同じ allreduce に足せる) にすれば GPU あたり約 117 MB/token 減、約 1.5-1.8 ms/token (tg +5% 程度) の見込み。別施策として提案 (未実装)。
- GDN の attn_qkv と attn_gate、shexp の up と gate は同じ入力の mat-vec なので、まとめれば 1 個約 2.7 us の固定費が 70 回/token 減る (graph 側の変更が必要)。
- mvq8 は n=1 のみ。n=2-4 (MTP 検証) は従来の MMVQ のまま。

## 再現方法

```bash
# ビルド (t120h-m10)
cd ~/llama.cpp-m10-mss && export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so
cmake --build build-nccl -j 24 --target test-backend-ops llama-bench llama-perplexity

# 単体ベンチ (graph 再生、重みは 32 MB 超を回す)
experiments/m10/results/mmvq-slice-shape/build_bench.sh
CUDA_VISIBLE_DEVICES=14 ~/q8bench 100 2 1               # mode 2 = 主要 variant、3 番目の 1 = CUDA graph
Q8B_FRESH=1 CUDA_VISIBLE_DEVICES=14 ~/q8bench 100 2 1   # 毎回 x を書き直す
CUDA_VISIBLE_DEVICES=14 ~/q8bench 100 0 1               # 全 variant

# 正しさ
CUDA_VISIBLE_DEVICES=14 build-nccl/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p type_a=q8_0
CUDA_VISIBLE_DEVICES=14 build-nccl/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID

# e2e A/B と PPL (GPU 0-7、結果は ~/mss/ab、~/mss/ppl_ub1)
NR=4 experiments/m10/results/mmvq-slice-shape/ab.sh & ~/v2/wdpid.sh $! 0,1,2,3,4,5,6,7
UB=1 experiments/m10/results/mmvq-slice-shape/ppl.sh
```

生データ: `data/` (A/B の jsonl、PPL、nvprof summary、bench 出力)。

## 環境

- t120h-m10、Tesla M10 (cc 5.0)、単体は GPU 14、e2e は GPU 0-7。CUDA 12.8、NCCL (~/nccl/build)。
- env: `GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR`、`-sm tensor -fa 1 -ngl 99`。
