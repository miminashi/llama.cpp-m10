# mmv-nodp4a k-quant 2-4 列カーネル (mvgn) と複数トークン MUL_MAT_ID

ブランチ `m10/kquant-mvgn` (base: `d1465728c` m10-opt)。GPU 12 (Tesla M10 1 基, cc 5.0)、CUDA 12.8、driver 570.124.06、`-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50`。

## 目的

MTP K=2 の検証 (n=3 トークン) などで、Q4_K / Q5_K / Q6_K の 2-4 列の行列積が Q8_0 より遅くならないようにする。
base では n>=2 は generic MMVQ (q8_1 活性) に落ち、n=1 の 2.0-2.6 倍かかっていた (q8_0 は 1.17 倍)。

## 結果: test-backend-ops perf (us/run、base / new)

base = 同じブランチのテスト追加コミット `72662e8ec` (カーネル変更前)、new = カーネル変更後。同じ GPU 12 で連続して計測。
MUL_MAT_ID は 256 experts、8 used、n = トークン数 (b=0: src1 はトークンあたり 8 列)。
m <= 2048 の密行列は重みが L2 (2 MB) に乗るので実モデルより速めに出る (下の mvnbench 参照)。

| op | m | k | type | n=1 base / new | n=2 base / new | n=3 base / new | n=4 base / new |
|---|---:|---:|---|---:|---:|---:|---:|
| MUL_MAT | 4096 | 14336 | q4_K | 518.9 / 516.2 | 988.1 / 637.9 | 1352.6 / 843.7 | 1681.2 / 1047.3 |
| MUL_MAT | 4096 | 14336 | q5_K | 656.4 / 657.1 | 1152.1 / 747.8 | 1506.3 / 940.9 | 1912.2 / 1136.7 |
| MUL_MAT | 4096 | 14336 | q6_K | 775.2 / 775.2 | 1123.2 / 924.5 | 1466.9 / 1328.7 | 1772.3 / 1600.8 |
| MUL_MAT | 4096 | 14336 | q8_0 | 999.6 / 1001.3 | 1064.4 / 1063.9 | 1173.0 / 1171.2 | 1349.8 / 1336.7 |
| MUL_MAT | 256 | 2048 | q4_K | 9.1 / 9.2 | 17.1 / 10.4 | 22.7 / 13.9 | 29.9 / 16.8 |
| MUL_MAT | 256 | 2048 | q5_K | 10.4 / 10.4 | 18.8 / 11.6 | 24.0 / 15.1 | 33.0 / 18.4 |
| MUL_MAT | 256 | 2048 | q6_K | 10.6 / 10.7 | 17.9 / 13.6 | 24.2 / 23.1 | 28.7 / 27.7 |
| MUL_MAT | 256 | 2048 | q8_0 | 11.7 / 11.9 | 15.3 / 15.3 | 18.2 / 18.1 | 21.3 / 21.3 |
| MUL_MAT | 512 | 2048 | q4_K | 13.0 / 13.0 | 25.0 / 14.1 | 35.4 / 18.9 | 43.1 / 23.4 |
| MUL_MAT | 512 | 2048 | q5_K | 14.7 / 14.8 | 28.1 / 16.0 | 37.7 / 20.4 | 52.9 / 24.6 |
| MUL_MAT | 512 | 2048 | q6_K | 15.0 / 15.0 | 26.9 / 19.4 | 36.2 / 28.1 | 43.6 / 36.0 |
| MUL_MAT | 512 | 2048 | q8_0 | 17.1 / 17.0 | 21.8 / 21.8 | 26.8 / 26.7 | 32.0 / 32.0 |
| MUL_MAT | 1024 | 2048 | q4_K | 20.8 / 20.8 | 43.2 / 25.3 | 61.1 / 34.4 | 74.3 / 44.0 |
| MUL_MAT | 1024 | 2048 | q5_K | 23.6 / 23.7 | 48.4 / 27.9 | 65.8 / 37.4 | 93.4 / 46.1 |
| MUL_MAT | 1024 | 2048 | q6_K | 24.4 / 24.5 | 46.4 / 36.3 | 63.7 / 54.4 | 75.0 / 70.0 |
| MUL_MAT | 1024 | 2048 | q8_0 | 38.2 / 38.1 | 42.0 / 42.1 | 49.5 / 49.5 | 57.6 / 58.0 |
| MUL_MAT | 2048 | 2048 | q4_K | 42.5 / 42.4 | 85.4 / 50.4 | 116.7 / 65.8 | 142.6 / 81.4 |
| MUL_MAT | 2048 | 2048 | q5_K | 54.0 / 53.3 | 97.0 / 57.9 | 127.8 / 72.9 | 175.7 / 90.2 |
| MUL_MAT | 2048 | 2048 | q6_K | 59.2 / 59.2 | 95.7 / 75.1 | 128.7 / 102.8 | 149.7 / 131.4 |
| MUL_MAT | 2048 | 2048 | q8_0 | 76.5 / 76.5 | 82.4 / 84.7 | 93.1 / 93.2 | 108.0 / 108.7 |
| MUL_MAT | 4096 | 2048 | q4_K | 78.8 / 78.9 | 163.0 / 95.3 | 224.2 / 122.0 | 275.5 / 151.8 |
| MUL_MAT | 4096 | 2048 | q5_K | 94.8 / 94.9 | 186.6 / 107.4 | 247.2 / 136.9 | 336.2 / 165.4 |
| MUL_MAT | 4096 | 2048 | q6_K | 108.0 / 108.2 | 184.9 / 135.4 | 249.3 / 188.1 | 289.2 / 234.0 |
| MUL_MAT | 4096 | 2048 | q8_0 | 144.3 / 146.4 | 155.4 / 155.7 | 177.3 / 177.6 | 207.8 / 209.1 |
| MUL_MAT_ID | 512 | 2048 | q4_K | 81.8 / 81.8 | 218.3 / 153.8 | 327.2 / 228.1 | 431.7 / 300.2 |
| MUL_MAT_ID | 512 | 2048 | q5_K | 97.6 / 97.6 | 259.1 / 183.2 | 386.5 / 271.6 | 511.5 / 358.2 |
| MUL_MAT_ID | 512 | 2048 | q6_K | 112.5 / 112.4 | 281.2 / 214.4 | 417.4 / 316.6 | 558.4 / 417.0 |
| MUL_MAT_ID | 512 | 2048 | q8_0 | 150.5 / 150.3 | 285.0 / 289.5 | 426.2 / 432.1 | 573.8 / 562.9 |
| MUL_MAT_ID | 2048 | 512 | q4_K | 109.5 / 109.8 | 249.2 / 212.7 | 371.0 / 316.6 | 493.7 / 420.8 |
| MUL_MAT_ID | 2048 | 512 | q5_K | 149.8 / 149.6 | 288.9 / 288.9 | 433.6 / 433.6 | 577.8 / 576.9 |
| MUL_MAT_ID | 2048 | 512 | q6_K | 328.0 / 326.2 | 305.5 / 301.1 | 464.5 / 467.6 | 605.5 / 606.1 |
| MUL_MAT_ID | 2048 | 512 | q8_0 | 165.7 / 164.8 | 285.4 / 284.0 | 426.3 / 422.5 | 562.7 / 566.2 |


n=3 の目標 (q4_K / q5_K <= q8_0):

| m x k | q8_0 n=3 | q4_K n=3 | q5_K n=3 | q6_K n=3 |
|---|---:|---:|---:|---:|
| 4096 x 14336 | 1171.2 | 843.7 | 940.9 | 1328.7 |
| 256 x 2048 | 18.1 | 13.9 | 15.1 | 23.1 |
| 512 x 2048 | 26.7 | 18.9 | 20.4 | 28.1 |
| 1024 x 2048 | 49.5 | 34.4 | 37.4 | 54.4 |
| 2048 x 2048 | 93.2 | 65.8 | 72.9 | 102.8 |
| 4096 x 2048 | 177.6 | 122.0 | 136.9 | 188.1 |
| ID 512 x 2048 (x8) | 432.1 | 228.1 | 271.6 | 316.6 |
| ID 2048 x 512 (x8) | 422.5 | 316.6 | 433.6 (MMVQ) | 467.6 (MMVQ) |

- q4_K と q5_K は全形状で q8_0 以下になった (q5_K の down experts k=512 だけは MMVQ のままで q8_0 と同程度)。
- q6_K は n=2 では q8_0 より速い。n=3 では q8_0 より 5-28% 遅く (m=256 で最大)、n=4 では 12-30% 遅い (いずれも base よりは速い)。
- n=1 は変化なし (誤差内)。q8_0 も変化なし (経路は変えていない)。

## 結果: mvnbench (重みを 16 MB 超のコピーで回して L2 に乗らない条件、us)

`experiments/m10/results/kquant-mvgn/mvnbench.cu`。n=1 は `launch()` (mvg)、n=2..4 は `launch_n()` (mvgn)。GPU 14。生データ: [raw/final_mode0.txt](raw/final_mode0.txt)

| type | m x k | n=1 | n=2 | n=3 | n=4 |
|---|---|---:|---:|---:|---:|
| q4_K | 4096 x 14336 | 503.6 | 626.7 | 824.7 | 1019.8 |
| q4_K | 256 / 512 / 1024 / 2048 / 4096 x 2048 | 11.7 / 16.5 / 27.1 / 44.6 / 77.3 | 13.2 / 17.7 / 28.8 / 49.5 / 91.3 | 16.6 / 21.5 / 36.2 / 64.2 / 121.8 | 19.3 / 26.2 / 45.3 / 81.5 / 154.8 |
| q5_K | 4096 x 14336 | 639.6 | 734.6 | 920.0 | 1123.1 |
| q5_K | 256 / 512 / 1024 / 2048 / 4096 x 2048 | 13.7 / 18.9 / 32.8 / 53.0 / 93.1 | 14.6 / 18.9 / 31.7 / 55.7 / 102.8 | 18.4 / 23.3 / 39.5 / 71.0 / 137.1 | 21.6 / 28.1 / 48.6 / 90.8 / 163.7 |
| q6_K | 4096 x 14336 | 758.2 | 902.9 | 1278.4 | 1573.0 |
| q6_K | 256 / 512 / 1024 / 2048 / 4096 x 2048 | 11.5 / 19.8 / 33.4 / 58.3 / 104.3 | 14.8 / 21.7 / 41.5 / 73.0 / 132.0 | 23.7 / 28.8 / 55.7 / 105.8 / 194.8 | 29.1 / 37.5 / 71.0 / 130.9 / 231.1 |

実モデルのスライス (m=256..512) では n=2 は n=1 とほぼ同じ時間、n=3 で 1.3-1.5 倍 (q4_K / q5_K)。

MUL_MAT_ID (mvg_ids / mv_ids、256 experts 中 8、ランダム id、[raw/final_mode2.txt](raw/final_mode2.txt)): q4_K 512x2048 は 1/2/3/4 トークンで 81 / 150 / 220 / 294 us、q5_K 95 / 178 / 266 / 350 us、q6_K 108 / 204 / 310 / 407 us (トークン数にほぼ比例)。

## ビット一致

mvgn の各列は n=1 の mvg と同じ演算を同じ順序で行うので、ビット単位で一致する。mvnbench で全形状・全型・n=2..4 について `launch_n()` の列 j と `launch()` を x_j に適用した結果を memcmp で比較し、不一致 0 (ndiff=0)。

- 重みの float 化 (bf) は 1 回だけ。dl, dh の加算順 (t, k の順)、sl, sh の加算順 (k = 0..15)、combine の式、warp 内リダクションは mvg と同じ。
- sl, sh (16 要素の活性の和) は block 全体で 1 回、staging のときに同じ順序 (0 から 16 個を順に足す) で計算して shared memory に置く。

MUL_MAT_ID は各 (トークン, slot) を 1 トークン時と同じカーネル (mvg_ids / mv_ids) で計算するので、1 トークン時と同じ結果になる。

## 正しさ

`test-backend-ops` eval、GPU 13 (new) と GPU 14 (base) で同じテスト一覧を実行。

- `-o MUL_MAT -b CUDA0`: new 484 OK / 0 FAIL、base 484 OK / 0 FAIL。両方とも同じ場所 (nvfp4 m=16 n=16 k=64 m_v=20 の次のケース) で `GGML_ASSERT(convert_func != nullptr)` (ggml-cuda.cu:2013) で abort する。既存の問題。追加した n=2..4 のケース (q4_K/q5_K/q6_K、m=33/2051、k=2048/6144、計 36 件) は abort より前にあり、全 OK。
- `-o MUL_MAT_ID -b CUDA0`: new 1674 OK / 0 FAIL、base 1674 OK / 0 FAIL。追加した n=2..4 トークンのケース (16 experts 中 4、m=33/256、k=2048、b=0/1、負の id あり、ids のオフセット付き view、計 63 件) を含む。
- m=1 の評価ケースは base でも不安定なので追加していない。

## 設計

### mvgn (密行列 2-4 列)

mvg と同じ配置: 8 レーンのグループが 1 行の全 super-block を受け持ち、warp 内の 4 グループで 4 行、1 グループ RG=2 行。Q6_K は 8 super-block ごとに展開して 16 バイトロードのみ (行の先頭からのずれがコンパイル時定数)。

1. super-block ごとに RG 行分の重みをロードして decode (整数) し、4 ワードずつ bf で float にする (1 重み 1 PRMT)。
2. その float を N 列の活性 (shared memory) と FFMA する。1 重みあたり PRMT 1 + FFMA N。
3. 活性は XC super-block ずつ (N<=3: 8、N=4: 4) N 列分を staging する。staging するスレッドが 16 float の区間ごとに和 (sl, sh) を計算して shared memory に置く。mvg は warp ごとに毎回 32 FADD していたが、列数倍になると無視できないので 1 回にした。
4. 8 warp / block、`__launch_bounds__(256, 2)` (レジスタ 128 以下)。

M10 では n=3 で命令発行がボトルネックになる (q4_K 4096x14336、SASS から見積もって 1 重みあたり約 7 命令、約 70 G 重み/s)。最初の素直な版 (列ごとに bf と sl/sh を計算) は n=3 で base の MMVQ より遅かった (q4_K 2.1 ms)。

チューニング (mvnbench mode 1、生データ raw/sweep{2,3,4}.txt): RG=2 が RG=1 より速い (活性の LDS を 2 行で共有)。MINB=3 (レジスタ 85) は N=4 や Q6_K でスピルが出て遅く、Q4_K の N=3 でも MINB=2 より少し遅い。MINB=1 は占有率が下がって遅い。WP=8 は m=256 でわずかに遅い (q4_K n=3 16.7 vs 16.0 us) 以外は WP=4 より速いか同じ。XC=8 は N=4 だと shared memory が 35 KB になり遅いので N=4 は XC=4。

### MUL_MAT_ID 複数トークン

mvg_ids / mv_ids の grid に z = トークンを足した (`tok_strides`: ids, x, y のトークン間の stride)。1 トークンのときは `MT=false` のインスタンスを使い、従来とまったく同じコードになる (z の加算を入れたままだと k=512 の n=1 が 5% 遅くなったため)。

- k が 2048 の倍数 (gate/up experts) は mvg_ids、Q6_K も含む。
- k=512 (down experts) の旧 mv_ids は q4_K だけ複数トークンで使う。q5_K は MMVQ の方がわずかに速く (2 トークン 289 vs 300 us)、Q6_K は従来どおり MMVQ。
- 8 トークンまで (`MAX_TOKENS`)、それ以上は MMVQ。

### dispatch (mmvq.cu)

`ggml_cuda_mul_mat_vec_q` の「GPUs without __dp4a」ブロック、n=1 と同じ条件 (NVIDIA、cc < DP4A、Q4_K/Q5_K/Q6_K、ids/fusion なし、src1 f32 16 バイト境界) で ne11 = 2..4、ne12 = ne13 = 1、nb11 % 16 == 0 のとき `launch_n()`。k が 2048 の倍数でないなど mvg の条件を満たさないときは false を返し MMVQ へ。MUL_MAT_ID は `ne2 == ne12` (トークン数) の条件で `launch_ids()` に ntok と stride を渡す。

旧 mvn (766a7ca6f で切り離されていた未使用のカーネル) は削除して mvgn に置き換えた。

## 残り / 気づいたこと

- q6_K の n>=3 は q8_0 より遅い。q6_K の decode (qh の 2 ビットを 2 箇所へ) とロード (16 バイト境界合わせの PRMT) が重い。命令キャッシュの影響を疑ってコードを小さくした版 (ロードを誤ったまま) も試したが 7% しか変わらず、主因は命令数。
- 複数トークンの MoE は (トークン, slot) ごとに独立に計算している。同じ expert を選んだトークン同士で重みの decode を共有する版は未実装 (test-backend-ops のランダム id ではほぼ重ならない。MTP の draft トークンでは重なりが多い可能性がある)。
- e2e (MTP) は未計測。

## 再現

```bash
# server dir: ~/llama.cpp-m10-mvgn (rsync of the worktree)
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_CURL=OFF
cmake --build build -j 20 --target test-backend-ops llama-bench
# perf
CUDA_VISIBLE_DEVICES=12 build/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p "type_a=(q4_K|q5_K|q6_K|q8_0),type_b=f32,m=[0-9]+,n=[1-4],k=(14336|2048),"
CUDA_VISIBLE_DEVICES=12 build/bin/test-backend-ops perf -o MUL_MAT_ID -b CUDA0 -p "type_a=(q4_K|q5_K|q6_K|q8_0),type_b=f32,n_mats=256,n_used=8,b=0,m=[0-9]+,n=[1-4],k"
# eval
CUDA_VISIBLE_DEVICES=13 build/bin/test-backend-ops -o MUL_MAT -b CUDA0
CUDA_VISIBLE_DEVICES=13 build/bin/test-backend-ops -o MUL_MAT_ID -b CUDA0
# standalone (L2-cold) bench, exactness against mvg, sweeps
nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/src/ggml-cuda experiments/m10/results/kquant-mvgn/mvnbench.cu -o mvnbench
CUDA_VISIBLE_DEVICES=12 ./mvnbench 200 0     # n=1..4 times and ndiff (bit mismatches against n=1)
CUDA_VISIBLE_DEVICES=12 ./mvnbench 100 1 3   # mvgn sweep for N=3 (RG, XC, MINB, warps)
CUDA_VISIBLE_DEVICES=12 ./mvnbench 200 2     # MUL_MAT_ID with 1..4 tokens
```

生データ: raw/ (base_*.txt = `72662e8ec`、new_*.txt = このコミット)。
