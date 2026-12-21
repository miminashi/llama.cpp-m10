# flat-allreduce: ホスト mapped メモリでの flat allreduce と NCCL の microbench

- 日時: 2026-12-21 12:50 - 13:10 (JST)
- サーバ: t120h-m10、microbench は GPU 4-7 (N=8 は後で 0-7、n8.txt)
- コード: flat_ar.cu (このディレクトリ、branch m10/flat-allreduce は m10-opt f98790119 から)。`nvcc -O3 -arch=sm_50`、CUDA 12.8、NCCL 2.32.7 (sm_50)、`NCCL_PROTO=LL`
- 出力: n2.txt、n4.txt (既定ブロック数: 4096 floats 未満 1、以上 4)、n2_b16.txt、n4_b16.txt (16 ブロック)、bench_8b_n2.txt

## 方式

- 1 ホストスレッドが GPU 0..N-1 に順に発行 (meta backend と同じ)。GPU ごとに非ブロッキングストリーム 1 本
- flat: cudaHostAlloc(Mapped | Portable) の共有領域。GPU g のブロック b は自分のチャンクを slot[par][g] に書き、`__threadfence_system` のあと flag[par][b][g] = seq。全 GPU の flag[par][b][*] == seq を待ってから N 個の slot を足して dst へ。par = seq & 1 の 2 面で、次の次の呼び出しまで上書きしない (前の呼び出しを全 GPU が読み終えたことは 1 つ前の flag で保証)
- spin するカーネルが先に動いても、ホストは非同期に全 GPU へ発行し続けるのでデッドロックしない (確認: 全条件で完走、P2P なし)
- 計測: back-to-back 1000 回 (graph は 200 回を 1 本の CUDA graph に capture) の壁時計 / 回数。layer=1 は各 allreduce の前に依存する小カーネル (dst -> src) を入れる
- 正しさ: 各条件のあと全 GPU の結果を比較、layer=0 では期待値とも比較。全件 ok (NCCL も含む)

## 結果 (us / allreduce、f32)

N=2 (GPU 4,5):

| floats (bytes) | NCCL | flat 1-4 blk | flat 16 blk | NCCL layer | flat layer (16 blk) | NCCL graph | flat graph (16 blk) |
|---|---|---|---|---|---|---|---|
| 512 (2 KB) | 18.0 | 15.2 | 23.3 | 19.1 | 26.8 | 19.1 | 20.7 |
| 2048 (8 KB) | 20.2 | 30.1 | 24.8 | 22.1 | 28.1 | 22.1 | 21.8 |
| 4096 (16 KB) | 24.3 | 27.3 | 28.0 | 26.4 | 31.5 | 26.0 | 25.1 |
| 8192 (32 KB) | 31.8 | 39.5 | 35.9 | 33.9 | 39.2 | 33.5 | 32.9 |
| 16384 (64 KB) | 47.5 | 63.3 | 51.5 | 49.9 | 55.8 | 49.5 | 48.6 |

N=4 (GPU 4-7):

| floats (bytes) | NCCL | flat 1-4 blk | flat 16 blk | NCCL layer | flat layer (1-4 blk) | NCCL graph | flat graph (1-4 blk) |
|---|---|---|---|---|---|---|---|
| 512 (2 KB) | 36.1 | 14.6 | 23.4 | 36.4 | 18.9 | 44.6 | 12.5 |
| 2048 (8 KB) | 64.2 | 25.3 | 31.2 | 65.9 | 28.2 | 72.9 | 23.2 |
| 4096 (16 KB) | 83.9 | 40.1 | 43.5 | 85.9 | 43.4 | 91.5 | 37.9 |
| 8192 (32 KB) | 116.1 | 66.7 | 70.0 | 118.1 | 70.0 | 127.8 | 65.1 |
| 16384 (64 KB) | 184.6 | 121.6 | 123.1 | 187.0 | 126.0 | 195.8 | 119.7 |

- N=2 では flat は NCCL と同等以下 (2 KB だけ速い)。(訂正) 以前ここに「既存の internal allreduce は 8B N=2 で NCCL より -4%」と書いたが、internal は cc < 7.0 で init に失敗し meta の butterfly に fallback していた。bench_8b_n2.txt の "internal" は butterfly の数字で、host-flag カーネルの比較ではない
- N=4 では flat が NCCL の 1.5-2.9 倍速い。35B-A3B の tg の 1 回 (hidden 2048 f32 = 8 KB) は 64 -> 25 us
- NCCL は N=2 -> 4 で 2048 floats が 20 -> 64 us と 3 倍。flat は 25-30 us でほぼ変わらない (各 GPU の読み出しは N x 8 KB、PCIe のレイテンシが主)
- CUDA graph に入れても NCCL は速くならない (むしろ +10%)。flat は graph で 1-3 us 縮む

## 見積りと判断

- 1 token の allreduce は 80 回 (施策 25)。N=4 で 80 x (64 - 25) us = 約 3.1 ms / token。N=4 tg は約 36 ms / token なので、allreduce が GPU のクリティカルパスに全部乗っていれば最大 +8% 前後。N=8 は NCCL がさらに遅くなるはずなので効果は大きい可能性があるが、未測定 (GPU 0-3 が空いたら n8 を測る)
- Fable 見積りの「segment あたり約 300 us のオーバーヘッド」に比べ、NCCL のカーネル自体は N=4 で 64 us。残りはホスト側の発行 (graph 起動、event record、NCCL の enqueue) と考えられ、flat だけでは消えない。flat は NCCL の group/enqueue より発行が軽い (GPU ごとにカーネル 1 本) ので、その分も少し減る見込み
- 結論: N>=4 の tg には GGML_CUDA_ALLREDUCE=flat を実装する価値がある (N=4 で最大 +8% 程度の見込み)。既存の internal (allreduce.cu の chunked kernel 経路、2 GPU 専用) を N GPU に一般化するのが最小の変更。N=2 は NCCL のままがよい。実装の前に N=8 の microbench を取る

## 再現

```bash
nvcc -O3 -arch=sm_50 -std=c++17 flat_ar.cu -I$HOME/nccl/build/include -L$HOME/nccl/build/lib -lnccl -Xlinker -rpath=$HOME/nccl/build/lib -o flat_ar
NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=4,5 ./flat_ar 2 1000 > n2.txt
NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=4,5,6,7 ./flat_ar 4 1000 > n4.txt
NCCL_PROTO=LL NCCL_DEBUG=ERROR CUDA_VISIBLE_DEVICES=4,5,6,7 ./flat_ar 4 1000 16 > n4_b16.txt
# N=8: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./flat_ar 8 1000
```

## 実装: GGML_CUDA_ALLREDUCE=flat (2026-12-21 13:15 - 13:55 JST)

- コード: allreduce.cu に `ggml_cuda_ar_flat_*` (N GPU、F32、小テンソル)、ggml-cuda.cu の comm init に "flat"。NCCL も init し、flat に乗らないテンソル (F32 以外、非連続、上限超) は NCCL へ
- 既定: N >= 3 のときだけ flat (`GGML_CUDA_AR_FLAT_MIN_DEVICES`、既定 3)。上限 `GGML_CUDA_AR_FLAT_MAX_BYTES` 既定 min(64 KB, 1 MB / N^2) = N=4 64 KB、N=8 16 KB (n8.txt で N=8 は 4096 floats 以上で NCCL と同等以下)
- sm_50 対応: 待ちは volatile spin のみ。`__nanosleep` は `__CUDA_ARCH__ >= 700` のときだけ
- CUDA graph 対応: token はカーネル引数にしない。GPU ごとの device カウンタ (cudaMalloc 2 int) を読み、token = c + 1、最後に終わったブロックが c に token を書く。stream 上で直列なので graph replay でも進む
- ホスト同期なし: parity 2 面 (token & 1)。呼び出し t-1 の待ちで全 GPU が t-1 を開始済み = t-2 を読み終え済み
- 総和は rank 順の固定順なので全 GPU で同じ値。非アクティブ shard は 0 を書く。ブロック数: 2048 floats 以下 1、それより上 4

### 正しさ (graphs 有効、35B Qwen3.6-35B-A3B-UD-Q4_K_XL、wikitext 20 chunks、-fa 1 -sm tensor)

| | base (m10-opt f98790119 相当) nccl | new nccl | new flat |
|---|---|---|---|
| N=4 (GPU 0-3) ub 512 | 6.6354 | 6.6354 | 6.6354 |
| N=4 (GPU 4-7) ub 512 | - | - | 6.6354 |
| N=8 (GPU 0-7) ub 512 | 6.6266 | - | 6.6266 |
| N=4 (GPU 4-7) ub 8 | - | 6.6345 | 6.6296 |

- 期待値 6.6371 / 6.6320 とは違うが、同じ日の base ビルドも 6.6354 / 6.6266 で、flat は base と一致 (ub 512 では 8 KB の allreduce は無く、大きいテンソルは NCCL のまま)。期待値は以前の m10-opt (counting sort や mmvq 変更の前) の値と思われる
- ub 8 は 8x2048 f32 = 64 KB が flat に乗るので和の順序が NCCL と変わり 6.6296 vs 6.6345 (+-0.229 の範囲内)
- 8B (ppl8b): hidden 4096 x 8 = 128 KB は上限超で NCCL、flat/nccl で同一 (flat 経路の検証にはならない)
- tg512 (flat): N=4 20.83 t/s、N=8 32.40 t/s、ハングなし
- クラッシュ: A/B 8 回 + PPL 7 回 + tg512 2 回、graphs 有効でいずれも CUDA error なし (base/new とも)

### A/B (base nccl vs new flat、交互 2 ラウンド、各 -r 3、<= 65 C 待ち)

| | test | base r1 | base r2 | flat r1 | flat r2 | flat/base |
|---|---|---|---|---|---|---|
| N=4 (GPU 4-7) | pp512 | 175.16 | 170.03 | 168.87 | 169.94 | -1.8% |
| N=4 (GPU 4-7) | tg128 | 28.06 | 27.76 | 30.34 | 30.21 | +8.5% |
| N=8 (GPU 0-7) | pp512 | 142.14 | 187.38 | 186.40 | 187.40 | +13.4% (base r1 が外れ値、r2 同士は 0%) |
| N=8 (GPU 0-7) | tg128 | 31.61 | 31.47 | 31.76 | 32.15 | +1.3% |

- N=4 tg +8.5% は見積り上限 (+8%) どおり。pp512 は allreduce が全部 NCCL のままなので差はノイズ (-1.8%、-3% 以内)
- N=8 tg は +1.3% のみ。microbench では 8 KB で NCCL 58 us -> flat 40 us と差が N=4 (64 -> 25) より小さく、N=8 の 1 token は他の部分 (発行、MoE) が大きい
- 最初の N=4 A/B は check の直後に GPU 4 が 92 C になり、watchdog で 1 回も走らずに中止。冷えてから再実行した (ab4 は再実行分)。N=8 の最高温度は 89 C (check8/wd.log)

### 判断

- keep (N=4 tg +8.5%、悪化は -1.8% のみ)。N=8 は +1.3% で基準未満だが悪化なし。既定の allreduce は nccl のままで、flat は GGML_CUDA_ALLREDUCE=flat で選ぶ

### 再現

```bash
# サーバ: ~/llama.cpp-m10-t (この branch)、~/m10-ab-base-t (f98790119)、ビルドは -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=50
GPUS=4,5,6,7 bash check.sh ~/flat-ar/check4
GPUS=4,5,6,7 bash ab.sh ~/flat-ar/ab4 t
bash run8.sh   # N=8: microbench n8.txt、PPL、tg512、A/B ab8 (wd.sh を並行で温度監視)
python3 summarize_ab.py ab4
```
