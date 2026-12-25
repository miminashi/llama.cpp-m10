# Tesla M10 (Maxwell) 向け最適化の一覧

[English](m10-optimizations.md) | 日本語

このフォークは、Tesla M10 (Maxwell、compute capability 5.0) で llama.cpp を速くするためのものです。upstream への PR は出しません。

## 結果

Qwen3.6-35B-A3B (MoE、UD-Q4_K_XL)、2026-12-25 に同じサーバで計測。生成は tg128、プロンプト処理は pp512 (`llama-bench`)。

| | 最適化前 (4 GPU、layer 分割) | 最適化後 (8 GPU、tensor 分割) | 倍率 |
|---|---:|---:|---:|
| 生成 | 11.2 t/s | **41.4 t/s** | **3.7 倍** |
| プロンプト処理 | 84 t/s | **352 t/s** | **4.2 倍** |

GPU の数も 4 から 8 に増えています。4 GPU のまま比べると、生成は 11.2 -> 36.9 t/s (3.3 倍)、プロンプト処理は 84 -> 281 t/s (3.3 倍) です。最適化前のコードを 8 GPU の tensor 分割 (NCCL) で動かすと、生成 18.3 t/s、プロンプト処理 97 t/s でした。同じ 8 GPU の tensor 分割どうしで比べると、生成は 2.3 倍、プロンプト処理は 3.6 倍です。

### 生成速度の積み上げ

```text
最適化前      4 GPU  11.2  ███████████
+ カーネル    4 GPU  18.2  ██████████████████               +62%
+ tensor 分割 4 GPU  29.4  █████████████████████████████    +61%
+ flat 集計   4 GPU  34.2  ██████████████████████████████████    +17%
+ expert 分割 4 GPU  36.9  █████████████████████████████████████    +8%  (プロンプト処理は +58%)
+ 8 GPU       8 GPU  41.4  █████████████████████████████████████████    +12%
```

**品質:** layer 分割を基準にした出力分布のずれ (mean KLD) は 0.0026、最上位 token の一致率は 98.2%、PPL の比は 1.0005 です。

### 長い文脈

文脈に 32k token が入った状態での速度です。どちらも 8 GPU の tensor 分割で、2026-12-25〜26 に交互に 3 巡計測しました。

| | attention の分担なし | 分担あり (`LLAMA_SPLIT_ATTN_REPLICAS=1`) | 倍率 |
|---|---:|---:|---:|
| 生成 | 33.8 t/s | **39.8 t/s** | **1.18 倍** |
| プロンプト処理 | 112 t/s | **229 t/s** | **2.04 倍** |

文脈が空のときの生成は 41.8 -> 41.7 t/s で、ほぼ同じです。使う GPU の組が違うので、上の表の値とは直接比べられません。分担すると K/V の複製のぶんメモリが増え、128k の文脈では GPU あたり 3.4 GB から 4.4 GB になります。

## なぜ遅かったか

| M10 の制約 | 起きていたこと | 対策 |
|---|---|---|
| int8 の内積命令 (dp4a) がない | 内積を 1 バイトずつ計算し、メモリ帯域を使い切れない | 重みをレジスタ上で fp32 に戻して計算する |
| 1 GPU が小さい (5 SM、実測 約 76 GB/s) | 1 枚では遅い | tensor 分割で、1 つの層を複数の GPU で計算する |
| カーネルの起動が重い (約 2.7 us/回) | 分割して 1 回の計算が小さくなると、起動の時間が目立つ | 起動回数を減らす |
| GPU 間の直接通信が使えない | 集計のたびにホスト経由で待つ | 小さいデータは専用の集計カーネルで処理する |

## 最適化の一覧

効果は、施策ごとの A/B の値です。計測した日も土台のコードも違うので、掛け合わせても合計にはなりません。特に書いていなければ、35B-A3B の生成速度です。「#」は [施策表](../experiments/m10/STATE.md) の番号です。

### 1. 計算カーネル

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| 0.5 | dp4a を使わない行列積と attention のカーネルを移植 ([出典](#出典)) | TinyLlama +62%、35B のプロンプト処理 +19% | `mmv-nodp4a.cuh`、`mm-nodp4a.cuh`、`fattn-dec-nodp4a.cuh` |
| 1 | 既存の量子化行列積 (MMVQ) を Maxwell 用に調整 | +29% | `mmvq.cu` |
| 16 | MoE の expert の計算にも fp32 のカーネルを使う | +10.5% | `mmv-nodp4a.cuh` |
| 64 | Q4_K / Q5_K / Q6_K の行列積を書き直し、16 バイト単位で読む | +5〜6% | `mmv-nodp4a.cuh` |
| 65 | 2〜4 token をまとめて計算 (MTP の検証用) | MTP ありで +4% | `mmv-nodp4a.cuh` |
| 62 | Q8_0 の行列積で、入力の量子化を省く | +3.6% | `mmv-nodp4a.cuh`、`mmvq.cu` |
| 69 | router の行列積を 16 バイト単位で読む | +1.6% (router を F16 にしたモデルでは +4.1%) | `mmv-nodp4a.cuh`、`mmvq.cu` |
| 66 | 長い文脈の attention で、SM あたり 2 ブロックを動かす | 16k で +11%、32k で +22% | `fattn-dec-nodp4a.cuh`、`fattn.cu` |
| 5、20 | 少数の token をまとめて処理するときの設定を調整 | 2〜8 token のプロンプト処理 +13〜28% | `mmvq.cu`、`ggml-cuda.cu` |

### 2. 起動回数と待ち時間の削減

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| 2 | CUDA graphs を Maxwell でも既定で使う | +6% | `ggml-cuda.cu` |
| 36 | MoE の同期待ちの前に、全 GPU へ計算を発行する | プロンプト処理 +51〜53% | `ggml-backend-meta.cpp` |
| 49、68 | 同じ入力を使う行列積を 1 回の起動にまとめる | +2.9% (起動 1481 -> 1189 回/token/GPU) | `fusion.cu`、`mmid.cu`、`qwen35moe.cpp` |

### 3. 複数 GPU での分担

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| 13、28 | tensor 分割を使い、NCCL を sm_50 向けにビルドする | +61% (上の積み上げの値) | コード変更なし |
| 42 | 小さいデータの集計 (AllReduce) を、ホストメモリを使う 1 段のカーネルで行う | 4 GPU で +17% (上の積み上げの値) | `allreduce.cu` |
| 46 | MoE の expert を、番号ごとに GPU へ割り当てる | 8 GPU で +8%、プロンプト処理 +79% | `llama-model.cpp`、`ggml-backend-meta.cpp` |
| 67 | shared expert も GPU 間で分割する | +5.4%、プロンプト処理 +7.5% | `llama-model.cpp` |
| LC | K/V head の複製を空いている GPU にも置き、attention を全 GPU で分担する | 32k の文脈で +18%、プロンプト処理 +104% | `llama-model.cpp`、`ggml-backend-meta.cpp`、`fattn.cu`、`allreduce.cu` |

ファイル名だけのものは `ggml/src/ggml-cuda/` にあります。`ggml-backend-meta.cpp` は `ggml/src/`、`llama-model.cpp` は `src/`、`qwen35moe.cpp` は `src/models/` です。

#### LC の仕組み: attention を全 GPU で分担する

このモデルは K/V head が 2 個しかありません。tensor 分割は K/V head を単位に割り当てるので、通常の attention の層は 8 GPU のうち 2 GPU だけが計算していました。同じ K/V を 4 GPU ずつに持たせ、仕事を 1/8 ずつに分けます。

![attention の GPU への割り当て](m10-images/fig1_placement.svg)

**プロンプト処理**では、Q と K の掛け算が時間の大半を占めます。そこで Q head を分けます。担当外の head は 0 で埋めるので、もともとある AllReduce の合計だけで結果がそろいます。

![プロンプト処理での Q head の分担](m10-images/fig2_heads.svg)

**生成**では、K/V をメモリから読む時間が大半を占めます。Q head を分けても読む量は減らないので、K/V の行を分けます。softmax には全体の最大値と分母が要るため、その 2 つだけを GPU 間で交換します。文脈が約 4096 token を超えたときに使います。

![生成での K/V の行の分担](m10-images/fig3_rows.svg)

式と、減った時間の内訳は [長い文脈のレポート](../report/2026-12-26_003211_m10_long_context.md) にあります。

## 試して採用しなかったもの

| # | 内容 | 結果 |
|---|---|---|
| 3 | Q4_0 / Q8_0 の MMVQ を fp32 の内積にする | 遅くなった (Q8_0 は後に 62 の別の方法で改善) |
| 6 | 行列積と後続の計算を融合する (fusion) | 起動は 7% 減ったが、生成は約 1% 遅くなった |
| 7 | バッチ用の量子化行列積 (MMQ) を有効にする | tensor 分割で +2.4%、layer 分割で -4.5% |
| 11 | 自前の行列積を使う列数の上限を変える | 今の 256 が妥当 |
| 18 | 全 expert を 1 回の起動で計算する | 2〜8 倍遅い |
| 27 | GPU ごとに別スレッドから発行する | 生成が 3〜5% 遅い |
| 33 | 別 GPU の小型モデルで投機デコードを重ねる | 単体の速度に届かない |
| 41 | 入力の転送を非同期にする | 差なし |

## 使い方

```bash
# ビルド (NCCL は NVCC_GENCODE=sm_50 を付けてソースからビルドしておく)
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<nccl>/include -DNCCL_LIBRARY=<nccl>/lib/libnccl.so
cmake --build build -j 16

# 実行 (8 GPU)
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./build/bin/llama-server -m <model.gguf> -ngl 99 -sm tensor -fa 1
```

| 環境変数 | 意味 | 既定 |
|---|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | 小さいデータの集計に専用カーネルを使う (3 GPU 以上) | NCCL |
| `LLAMA_SPLIT_EXPERTS=1` | expert を番号ごとに GPU へ割り当てる | 無効 |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | K/V head より GPU が多いとき、attention を全 GPU で分担する (Qwen3.5 / 3.6、均等な tensor 分割、CUDA だけ)。imatrix の作成には使えない | 無効 |
| `GGML_CUDA_NO_MMV_Q8_0=1` | 62 のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_NO_MMV_F=1` | 69 のカーネルを使わない (比較用) | 使う |

### 用途ごとの選び方

- **1 人で使う:** 8 GPU + MTP (`--spec-type draft-mtp --spec-draft-n-max 2`、MTP 版のモデルが必要)。6 種のプロンプトの平均は 46.1 t/s で、MTP なしは 41.1 t/s
- **日本語が中心:** MTP なしのほうが速い (41.3 t/s、MTP ありは 36.5 t/s)
- **2 人以上が同時に使う:** 4 GPU を 2 インスタンス。MTP は使わない

計測したモデルは主に Qwen3.6-35B-A3B です。46 と 67 は MoE だけに効きます。ほかの GPU での効果は確かめていません。

## 詳しい資料

- [最終レポート](../report/2026-12-25_173146_m10_final_report.md): 最適化前との比較、連続運転、再現方法
- [長い文脈のレポート](../report/2026-12-26_003211_m10_long_context.md): attention の分担の仕組みと計測結果
- [施策表](../experiments/m10/STATE.md): 約 70 施策の結果と判断の記録
- [施策ごとの計測結果](../experiments/m10/results/)
- [最適化前の計測と調査](../report/2026-12-13_195652_m10_maxwell_baseline.md)

## 出典

0.5 は [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT License) のパッチ `02-cuda-nodp4a.patch` を移植したものです。16、64、65、62、69、66 のカーネルは、これを土台に拡張しました。
