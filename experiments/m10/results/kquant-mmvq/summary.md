# mmv-nodp4a k-quant n=1 カーネルの帯域改善 (Q4_K / Q5_K / Q6_K)

ブランチ `m10/kquant-mmvq` (base: `2cd3d6a18`)。GPU 12 (Tesla M10 1 基, cc 5.0)、CUDA 12.8、`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=50`。

## 目的

Tesla M10 で Q5_K / Q6_K の n=1 matrix-vector を Q8_0 (generic MMVQ, 約 62 GB/s) と同程度の実効帯域にして、密行列の Q8_0 を Q5_K / Q6_K に置き換えても速度が落ちないようにする。Q4_K (experts) も速くする。

## 結果: test-backend-ops perf (MUL_MAT n=1)

GB/s = 重みバイト数 (m*k*bpw/8) / 時間。小さい形状は perf ループで L2 (2 MB) に乗るため実モデルより速めに出る (下の mvbench 参照)。

| type | m | k | base us | after us | base GB/s | after GB/s |
|---|---:|---:|---:|---:|---:|---:|
| q4_K | 4096 | 14336 | 643.1 | 521.9 | 51.4 | 63.3 |
| q5_K | 4096 | 14336 | 854.8 | 662.7 | 47.2 | 60.9 |
| q6_K | 4096 | 14336 | 1133.9 | 780.0 | 42.5 | 61.8 |
| q8_0 (参考) | 4096 | 14336 | 1000.7 | 1002.7 | 62.3 | 62.2 |
| q4_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 9.26 / 14.28 / 22.83 / 48.05 / 92.71 | 9.12 / 12.93 / 20.78 / 42.70 / 79.05 | 31.8 / 41.3 / 51.7 / 49.1 / 50.9 | 32.3 / 45.6 / 56.8 / 55.3 / 59.7 |
| q5_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 12.77 / 20.84 / 33.70 / 66.31 / 126.67 | 10.49 / 14.79 / 23.68 / 53.48 / 94.79 | 28.2 / 34.6 / 42.8 / 43.5 / 45.5 | 34.4 / 48.7 / 60.9 / 53.9 / 60.8 |
| q6_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 14.65 / 26.70 / 46.67 / 106.79 / 204.00 | 10.66 / 15.95 / 24.44 / 59.39 / 108.82 | 29.4 / 32.2 / 36.9 / 32.2 / 33.7 | 40.3 / 53.9 / 70.4 / 57.9 / 63.2 |
| q8_0 (参考) | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 12.28 / 17.15 / 38.61 / 77.13 / 144.91 | 12.08 / 17.10 / 38.45 / 76.80 / 144.28 | | |

MUL_MAT_ID (256 experts, 8 used, n=1):

| type | m | k | base us | after us |
|---|---:|---:|---:|---:|
| q4_K | 512 | 2048 | 108.6 | 82.1 |
| q4_K | 2048 | 512 | 114.1 | 109.8 |
| q5_K | 512 | 2048 | 159.7 | 97.8 |
| q5_K | 2048 | 512 | 175.9 | 149.4 |
| q6_K | 512 | 2048 | 149.0 (MMVQ) | 114.0 (新カーネル) |
| q6_K | 2048 | 512 | 328.3 (MMVQ) | 326.1 (MMVQ のまま) |
| q8_0 (参考) | 512 / 2048 | 2048 / 512 | 150.4 / 168.3 | 150.5 / 167.3 |

## 結果: mvbench (重みを 16 MB 超のコピーで回して L2 に乗らない条件、実モデルに近い)

`experiments/m10/results/kquant-mmvq/mvbench.cu` (カーネルヘッダを直接 include する単体ベンチ)。base = 元の `mmv-nodp4a.cuh`。

| type | m | k | base us | after us | after GB/s |
|---|---:|---:|---:|---:|---:|
| q4_K | 4096 | 14336 | 622.6 | 501.1 | 65.9 |
| q4_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 12.13 / 17.46 / 28.35 / 50.35 / 91.10 | 12.14 / 17.29 / 28.57 / 46.50 / 77.15 | 24 / 34 / 41 / 51 / 61 |
| q5_K | 4096 | 14336 | 824.3 | 643.7 | 62.7 |
| q5_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 15.60 / 24.23 / 38.71 / 64.34 / 120.89 | 14.23 / 19.57 / 33.30 / 53.40 / 92.58 | 25 / 37 / 43 / 54 / 62 |
| q6_K | 4096 | 14336 | 1089.7 | 753.4 | 63.9 |
| q6_K | 256 / 512 / 1024 / 2048 / 4096 | 2048 | 19.19 / 34.61 / 60.33 / 106.57 / 203.34 | 13.12 / 20.60 / 34.38 / 60.10 / 105.89 | 33 / 42 / 50 / 57 / 65 |
| ID q4_K | 512 x8 | 2048 | 105.9 | 78.1 | 60.5 |
| ID q5_K | 512 x8 | 2048 | 161.9 | 94.8 | 60.9 |
| ID q6_K | 512 x8 | 2048 | (MMVQ 149) | 110.2 | 62.4 |

m <= 1024 では起動と立ち上がり (~6-8 us) が支配的で、q8_0 MMVQ も同程度に低い。

## 正しさ

- `test-backend-ops -o MUL_MAT -b CUDA0 -p "type_a=q[456]_K,type_b=f32,m=[0-9]+,n=1,"`: 42 OK, 0 FAIL (新しい評価ケース m=33/2051, k=2048/6144 を含む)
- `test-backend-ops -o MUL_MAT_ID -b CUDA0`: 1608 OK, 0 FAIL (新ケース: 16 experts, m=33/256, k=2048, b=0/1, 負の id あり、を含む)
- `-p "type_a=q[456]_K"` を全 n で流すと `q6_K m=8192 n=9 k=512` の次のケースで `GGML_ASSERT(convert_func != nullptr)` (ggml-cuda.cu:2013) で abort する。base でも同じ場所で abort するので既存の問題 (このカーネルとは無関係)。そこまでのケースは全 OK。
- m=1 (出力 1 個) の評価ケースは CPU 参照との NMSE が出力ゼロ付近で大きくなり、base でも 18/60 回 FAIL する不安定なケースなので追加しなかった。
- 新旧カーネルの出力差 (mvbench の乱数データ): NMSE 1e-12 程度。

## 何を変えたか、なぜ効いたか

1. **I2F をやめて byte_perm で float 化 (bf)**: Maxwell の I2F は 1/4 レート。4-6 bit の重みを 1 バイトにまとめ (`& 0x0F0F0F0F` と qh ビットの OR)、`__byte_perm(v, 0x3F000000, 0x7k54)` で仮数部の上位に置くと 0.5 + b/256 の float になる。dot = 0.5*sum(x) + sum(b*x)/256 なので、すでに計算している sum(x) で補正する。重み 1 個あたり PRMT + FFMA の 2 命令。SASS の I2F 288 -> 32 (scale 分のみ)。Q5_K は単独で +19% (k=14336)。
2. **Q6_K の 16 バイトロード (mvg)**: Q6_K は 210 バイトブロックで 2 バイト境界にしかそろわず、`load16_unaligned` (LDG.32 x5 + funnel shift) を 2 回 + scale の 1 バイトロード x3 で 1 ブロック 13 ロード命令だった。ロード命令数がボトルネックだった (ロードを不正な aligned LDG.128 に置き換えると 991 -> 776 us、scale ロードを消すだけで 991 -> 910 us)。
   - 8 レーンのグループごとに別の行を持たせ (warp 内の 4 グループが 4 行)、ブロックを 8 個ずつ処理すると、nb % 8 == 0 なら行の先頭は 16 バイト境界、ブロック i の先頭は 2*(i % 8) バイトずれる。8 回展開したループではこのずれがコンパイル時定数になり、全ロードを 16 バイト境界の LDG.128 2 個 + 定数シフト (PRMT) にできる。scale と d も 32 バイトを 2 ロードで取り、byte_perm で取り出す。1 ブロック 6 ロード。
   - 活性は 8 ブロック分ずつ shared memory に置く (k=14336 でも使える)。4 グループが同じ活性を読むので bank conflict もない。
   - Q4_K / Q5_K も同じ mvg に乗せた (展開は 2)。k=14336 で Q4_K は旧 mv の約 600 us から約 500 us へ。
   - 行/グループ RG=2、warp/block 4、Q4_K/Q5_K は `__launch_bounds__(256, 3)` でレジスタを抑えると速い (Q6_K は抑えない方が速い)。RG=4 はコードが大きく (展開 8 x 4 行) 大きく遅くなる。
3. **MUL_MAT_ID でも mvg を使う** (`mvg_ids`, k % 2048 == 0 のとき)。Q6_K も MMVQ より速くなったので、mmvq.cu の MUL_MAT_ID 分岐で Q6_K を許可 (nb % 8 != 0 の Q6_K は launch_ids が false を返し MMVQ のまま)。
4. 旧パス (mv / mv_xs / mv_ids、k が 2048 の倍数でないとき) は rows_dot に共通化し、行数を超える行は最後の行を読む (ロードを無条件にする)。dot/dotn は decode/combine を共有し、mvn と mv の bit 一致はそのまま。

適用条件: mvg は `nb % 8 == 0` (k が 2048 の倍数) かつ W と row_stride が 16 バイト境界。それ以外は旧パス。実モデル (n_embd 2048) の密行列と gate/up experts は mvg、down experts (k=512) は旧パス。

## 試したが効かなかった/採用しなかったこと

- 旧 mv で R (行/warp) と warp/block のスイープ: R=8 は Q4_K だけ少し速い (532 us)。Q6_K は R=8 でレジスタ 168 となり遅い。mvg の方がどれよりも速い。
- 旧パスで R 行分のロードを先に全部発行する (rows_dot): k=14336 の Q5_K は速くなったが、レジスタが増えて q4_K の k=2048 は遅くなった。mvg 導入後、旧パスは k が 2048 の倍数でない場合だけ。
- mvg で活性を global から直接読む版: k=14336 で旧 mv より遅い (Q4_K 665 us)。8 ブロックずつ shared memory に置く版にした。
- 小さい m (< 2048) で Q4_K/Q5_K を旧 mv_xs に戻すヒューリスティック: L2 に乗らない条件ではむしろ遅く、やめた (mvg に統一)。
- launch bounds の min blocks (レジスタ上限) は Q4_K/Q5_K には効くが Q6_K には逆効果。
- nvprof のメトリクスは権限 (RmProfilingAdminOnly=1) で取れなかった。SASS の命令数 (cuobjdump) とスイープで判断した。

## 残り

- k=512 の down experts (nb=2) は旧 mv_ids のまま (Q4_K 110 us、Q5_K 149 us、Q6_K は MMVQ 326 us)。nb < 8 でも 16 バイトロードにするには別の配置が要る。
- m <= 1024 は起動コストが支配的 (実モデルの行スライス)。
- end-to-end は未計測 (指示どおり)。

## 再現

```bash
# server dir: ~/llama.cpp-m10-kq (rsync of the worktree)
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_CURL=OFF
cmake --build build -j 8 --target test-backend-ops
CUDA_VISIBLE_DEVICES=12 build/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p "n=1,"
CUDA_VISIBLE_DEVICES=12 build/bin/test-backend-ops perf -o MUL_MAT_ID -b CUDA0 -p "n_mats=256"
CUDA_VISIBLE_DEVICES=13 build/bin/test-backend-ops -o MUL_MAT -b CUDA0 -p "type_a=q[456]_K,type_b=f32,m=[0-9]+,n=1,"
CUDA_VISIBLE_DEVICES=13 build/bin/test-backend-ops -o MUL_MAT_ID -b CUDA0
# standalone (L2-cold) bench and sweeps
nvcc -O3 -arch=sm_50 -std=c++17 -I ggml/src/ggml-cuda experiments/m10/results/kquant-mmvq/mvbench.cu -o mvbench
CUDA_VISIBLE_DEVICES=12 ./mvbench 200      # launch() / launch_ids() at the shapes above
CUDA_VISIBLE_DEVICES=12 ./mvbench 100 2    # mvg sweep over RG and warps per block
```

## e2e A/B (2026-12-23、親セッションで計測)

llama-bench `-sm tensor -p 0 -n 128 -fa 1 -r 3`、env flat + split + NCCL_PROTO=LL、2 巡 (ビルドの順を反転)、開始前 65 C 以下。old = m10-opt build-nccl (f01ba4bf1)、kq = このブランチ (11ecdd931) の NCCL ビルド。32 本すべて exit 0。t4 = GPU 2,3,6,7、t8 = GPU 0-7。平均 t/s:

| | t4 old | t4 kq | 差 | t8 old | t8 kq | 差 |
|---|---|---|---|---|---|---|
| base | 31.49 | 33.30 | +5.8% | 34.49 | 36.16 | +4.8% |
| v2o | 34.78 | 36.64 | +5.4% | 37.31 | 39.01 | +4.5% |
| v5o | 32.13 | 34.89 | +8.6% | 34.46 | 37.18 | +7.9% |
| v6o | 26.80 | 31.24 | +16.6% | 29.38 | 33.80 | +15.0% |

生データ: ab3/、スクリプト: ab3.sh

## KLD 再確認 (kq ビルド、wikitext 40 chunks、N=8)

v5o 0.00934 / 99% 0.0873 / top1 95.93% (old 0.00916 / 0.0885 / 95.80%)、v6o 0.00692 / 0.0599 / 96.85% (old 0.00666 / 0.0615 / 96.76%)。誤差内で同じ。
