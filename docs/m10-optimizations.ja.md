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

文脈に 32k / 64k token が入った状態での速度です。すべて 8 GPU の tensor 分割で、隣り合う列どうしを交互に 3 巡計測しました (2026-12-25〜26)。

| | attention の分担なし | 分担あり (`LLAMA_SPLIT_ATTN_REPLICAS=1`) | さらに LP1 と LP2 |
|---|---:|---:|---:|
| 32k: プロンプト処理 | 112 t/s | 229 t/s | **288 t/s** |
| 32k: 生成 | 33.8 t/s | 39.8 t/s | **40.4 t/s** |
| 64k: プロンプト処理 | 未計測 | 160 t/s | **223 t/s** |
| 64k: 生成 | 未計測 | 37.2 t/s | **37.7 t/s** |

文脈が空のときの生成は約 42 t/s で、どの段階でもほぼ同じです。使う GPU の組が違うので、上の表の値とは直接比べられません。分担すると K/V の複製のぶんメモリが増え、128k の文脈では GPU あたり 3.4 GB から 4.4 GB になります。

### プロンプト処理 (PP1 と PP2)

`LLAMA_SPLIT_ATTN_REPLICAS=1` を付けた上の表の右端の列に、PP1 と PP2 (`LLAMA_SPLIT_EXPERT_REPLICAS=1`) を足した値です。交互に 3 巡計測しました (2026-12-27)。

| 文脈 | PP1 と PP2 の前 | 後 | 倍率 |
|---|---:|---:|---:|
| なし | 409 t/s | **554 t/s** | 1.36 倍 |
| 32k | 288 t/s | **353 t/s** | 1.22 倍 |
| 64k | 223 t/s | **261 t/s** | 1.17 倍 |

生成の速度は変わりません (99.6〜100.4%)。KLD は 0.0028 です。expert の複製のぶん、128k の文脈での VRAM は GPU あたり 4.4 GiB から 6.4 GiB になります。

### 実際に使うときの速さ (RU1〜RU6)

llama-server を MTP (K=2) 付きで動かしたときの値です。上の PP2 までの状態 (`-ub 512`) と、RU1〜RU6 を足して `-ub 1344` にした状態を、交互に 3 巡計測しました (2026-12-27)。プロンプトの列は、32k または 64k の全体を読む平均の速さです。

| 文脈 | 生成: 前 | 後 | 倍率 | プロンプト全体: 前 | 後 | 倍率 |
|---|---:|---:|---:|---:|---:|---:|
| なし | 45.7 t/s | **58.0 t/s** | 1.27 倍 | - | - | - |
| 32k | 45.6 t/s | **52.7 t/s** | 1.15 倍 | 388 t/s | **484 t/s** | 1.25 倍 |
| 64k | 40.7 t/s | **47.1 t/s** | 1.16 倍 | 322 t/s | **396 t/s** | 1.23 倍 |

KLD は文脈 512 で 0.0030、文脈 8192 で 0.0014 です。VRAM は 128k の文脈で GPU あたり 7.0 GiB から 7.6 GiB になります (`-ub` を大きくした分)。

### Qwen4-35B-A3B (Q1〜Q9)

Qwen4-35B-A3B (UD-Q4_K_XL、MTP 内蔵) を、llama-server で MTP (K=2) 付きで動かしたときの値です。RU6 までの状態 (`-ub 512`) と、Q1〜Q9 を足して `-ub 1024` にした状態を、交互に 3 巡計測しました (2026-12-30〜31)。

| 文脈 | 生成: 前 | 後 | 倍率 | プロンプト全体: 前 | 後 | 倍率 |
|---|---:|---:|---:|---:|---:|---:|
| なし | 29.2 t/s | **40.2 t/s** | 1.38 倍 (注) | - | - | - |
| 32k | 21.7 t/s | **36.7 t/s** | 1.69 倍 | 156 t/s | **247 t/s** | 1.58 倍 |
| 64k | 19.1 t/s | **39.2 t/s** | 2.06 倍 | 115 t/s | **233 t/s** | 2.03 倍 |

注: 「前」の 1 巡目が遅い状態だったため、それを除くと 1.28 倍です。遅い状態の原因は特定できていません。

KLD は文脈 512 で 0.0177 (前は 0.0175)、文脈 8192 で 0.0115 (前は 0.0114) です。Qwen4 は `-ub` を変えるだけでも 0.0099 ずれるモデルなので、Qwen3.6 の値とは比べられません。VRAM は 128k の文脈で GPU あたり 6.4 GiB から 7.6 GiB になります。Qwen3.6 の速度は変わりません (100.2〜101.0%)。

## なぜ遅かったか

| M10 の制約 | 起きていたこと | 対策 |
|---|---|---|
| int8 の内積命令 (dp4a) がない | 内積を 1 バイトずつ計算し、メモリ帯域を使い切れない | 重みをレジスタ上で fp32 に戻して計算する |
| 1 GPU が小さい (5 SM、実測 約 76 GB/s) | 1 枚では遅い | tensor 分割で、1 つの層を複数の GPU で計算する |
| カーネルの起動が重い (約 2.7 us/回) | 分割して 1 回の計算が小さくなると、起動の時間が目立つ | 起動回数を減らす |
| GPU 間の直接通信が使えない | 集計のたびにホスト経由で待つ | 小さいデータは専用の集計カーネルで処理する |

## 最適化の一覧

効果は、施策ごとの A/B の値です。計測した日も土台のコードも違うので、掛け合わせても合計にはなりません。特に書いていなければ、35B-A3B の生成速度です。「#」は [施策表](../experiments/m10/STATE.md) の番号です。選ぶと、仕組みの図に移ります。

### 1. 計算カーネル

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| [0.5](#fig-k1) | dp4a を使わない行列積と attention のカーネルを移植 ([出典](#出典)) | TinyLlama +62%、35B のプロンプト処理 +19% | `mmv-nodp4a.cuh`、`mm-nodp4a.cuh`、`fattn-dec-nodp4a.cuh` |
| [1](#fig-k4) | 既存の量子化行列積 (MMVQ) を Maxwell 用に調整 | +29% | `mmvq.cu` |
| [16](#fig-k1) | MoE の expert の計算にも fp32 のカーネルを使う | +10.5% | `mmv-nodp4a.cuh` |
| [64](#fig-k1) | Q4_K / Q5_K / Q6_K の行列積を書き直し、16 バイト単位で読む | +5〜6% | `mmv-nodp4a.cuh` |
| [65](#fig-k3) | 2〜4 token をまとめて計算 (MTP の検証用) | MTP ありで +4% | `mmv-nodp4a.cuh` |
| [62](#fig-k1) | Q8_0 の行列積で、入力の量子化を省く | +3.6% | `mmv-nodp4a.cuh`、`mmvq.cu` |
| [69](#fig-k2) | router の行列積を 16 バイト単位で読む | +1.6% (router を F16 にしたモデルでは +4.1%) | `mmv-nodp4a.cuh`、`mmvq.cu` |
| [66](#fig-k5) | 長い文脈の attention で、SM あたり 2 ブロックを動かす | 16k で +11%、32k で +22% | `fattn-dec-nodp4a.cuh`、`fattn.cu` |
| [LP1](#fig-lp1) | 長い文脈のプロンプト処理で、attention の Q と途中の合計をレジスタに置いたまま計算する | カーネル単体で 1.85 倍。プロンプト処理は LP2 と合わせて 32k で +26%、64k で +40% | `fattn-pp-nodp4a.cuh`、`fattn.cu` |
| [PP1](#fig-pp1) | プロンプト処理で、MoE の全 expert (up、gate、down、加重和) を CPU の待ちなしで、少ない起動にまとめて計算する | プロンプト処理 +18% | `mmid-nodp4a.cu`、`fusion.cu` |
| [RU1](#fig-k3) | 62 と 68 のカーネルを 2〜4 token に広げ、Q5_K の expert も複数 token で fp32 のまま計算する | 3 token の検証 38.7 -> 36.3 ms、Q5_K の分でさらに 1.2 ms | `mmv-nodp4a.cuh`、`mmvq.cu` |
| [Q1](#fig-q1) | Qwen4 の疎な attention で、選ばれた K/V の行だけを読む Maxwell 用のカーネル | Q2、Q3、Q8 と合わせて、32k の生成 20.7 -> 29.5 t/s、プロンプト 154 -> 219 t/s (1 回の計測) | `fattn-dec-nodp4a.cuh`、`fattn-pp-nodp4a.cuh`、`fattn.cu` |
| Q3 | 等間隔に並んだ索引のキーを、コピーせずにその場で読む | Q1 の欄を参照 | `qwen4exp.cpp` |
| Q4 | Q6_K の expert と、hyper-connection の Q8_0 の行列積を、短い行に合わせて調整 | Q6_K はカーネル単体で 329 -> 125 us | `mmv-nodp4a.cuh` |
| Q5 | 索引のキーを、数 token 分まとめて 1 回で採点する。行の表の順位も 1 回だけ計算する | 32k の生成 +6.4%、順位の分でさらに +2% | `lightning-indexer-nodp4a.cuh`、`top-k-mask.cu` |
| [5、20](#fig-k4) | 少数の token をまとめて処理するときの設定を調整 | 2〜8 token のプロンプト処理 +13〜28% | `mmvq.cu`、`ggml-cuda.cu` |

### 2. 起動回数と待ち時間の削減

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| [2](#fig-l1) | CUDA graphs を Maxwell でも既定で使う | +6% | `ggml-cuda.cu` |
| [36](#fig-l2) | MoE の同期待ちの前に、全 GPU へ計算を発行する | プロンプト処理 +51〜53% | `ggml-backend-meta.cpp` |
| [49、68](#fig-l3) | 同じ入力を使う行列積を 1 回の起動にまとめる | +2.9% (起動 1481 -> 1189 回/token/GPU) | `fusion.cu`、`mmid.cu`、`qwen35moe.cpp` |
| RU2 | サンプリングで、top-k に残りうる候補だけを取り出す (語彙は約 25 万) | CPU の時間 0.72 -> 0.14 ms/回 | `common/sampling.cpp` |
| [RU3](#fig-ru3) | MTP の「追いつき」を、次の下書きの 1 回目とまとめる | MTP の計算が 1 周 3 回から 2 回に | `common/speculative.cpp` |
| [RU5](#fig-ru5) | プロンプトを読む間、MTP の層は K と V だけを計算する | プロンプト処理 +2.5% | `qwen35moe.cpp`、`llama-graph.cpp` |
| [Q7](#fig-q7) | MTP の下書きの計算グラフを、token 数ごとに残して使い回す | 文脈なしの生成 +10%、メモリ +8 MiB | `llama-context.cpp` |
| Q8 | Qwen4 でも、プロンプトを読む間の MTP の層は K と V だけを計算する (RU5 と同じ)。グラフの作り直しは、文脈が 256 進むごとから 1024 ごとに減らす | Q1 の欄を参照 (作り直しの分は単独では未計測) | `qwen4exp.cpp`、`llama-kv-cache.cpp` |

### 3. 複数 GPU での分担

| # | 内容 | 効果 | 主なコード |
|---|---|---|---|
| [13、28](#fig-g1) | tensor 分割を使い、NCCL を sm_50 向けにビルドする | +61% (上の積み上げの値) | コード変更なし |
| [42](#fig-g2) | 小さいデータの集計 (AllReduce) を、ホストメモリを使う 1 段のカーネルで行う | 4 GPU で +17% (上の積み上げの値) | `allreduce.cu` |
| [46](#fig-g3) | MoE の expert を、番号ごとに GPU へ割り当てる | 8 GPU で +8%、プロンプト処理 +79% | `llama-model.cpp`、`ggml-backend-meta.cpp` |
| [67](#fig-g4) | shared expert も GPU 間で分割する | +5.4%、プロンプト処理 +7.5% | `llama-model.cpp` |
| [LC](#fig-lc) | K/V head の複製を空いている GPU にも置き、attention を全 GPU で分担する | 32k の文脈で +18%、プロンプト処理 +104% | `llama-model.cpp`、`ggml-backend-meta.cpp`、`fattn.cu`、`allreduce.cu` |
| [LP2](#fig-lp2) | attention の mask などの入力を、全 GPU に同時に送る | 32k で転送が 46.6 -> 10.1 ms、プロンプト処理 +2% | `ggml-backend-meta.cpp`、`ggml-backend.cpp` |
| [PP2](#fig-pp2) | expert の複製を隣の GPU にも置き、バッチごとに負荷をそろえる | プロンプト処理 +15% (PP1 に上乗せ) | `llama-model.cpp`、`ggml-backend-meta.cpp`、`mmid-nodp4a.cu` |
| [RU4](#fig-ru4) | flat 集計を 2 段にして、GPU が読む量を 8 枚分から 2 枚分に減らす | 3 token の検証 36.4 -> 34.3 ms | `allreduce.cu` |
| RU6 | プロンプト処理の設定: `-ub 1344`、`NCCL_PROTO=Simple` (LL は小さい転送向けで、それは flat が受け持つ) | `-ub` で約 +8%、NCCL で +10% | コード変更なし |
| [Q2](#fig-q2) | LC の K/V の複製を Qwen4 にも広げ、行の表の仕事を GPU 間で分ける | Q1 の欄を参照 | `llama-model.cpp`、`fattn.cu` |
| [Q6](#fig-q6) | PP2 の expert の複製を生成でも使い、数 token の検証の負荷をそろえる | 生成 +1% | `mmid.cu`、`mmvq.cu` |
| Q9 | Qwen4 の設定: `-ub 1024`。2048 はメモリが足りない | プロンプト +11% (32k) | コード変更なし |

ファイル名だけのものは `ggml/src/ggml-cuda/` にあります。`ggml-backend-meta.cpp` は `ggml/src/`、`llama-model.cpp` は `src/`、`qwen35moe.cpp` は `src/models/` です。

## 仕組みの図解

かっこ内の番号は、上の表の「#」です。図は考え方を示すもので、棒の長さは実際の時間とは一致しません。

### 図解: 1. 計算カーネル

<a id="fig-k1"></a>

#### fp32 で内積を計算する (0.5、16、62、64)

Maxwell には int8 の内積命令がないため、元のカーネルは 1 バイトずつ掛けていました。重みをレジスタ上で fp32 に直し、得意な積和命令で計算します。16 はこれを MoE の expert に、62 は Q8_0 に広げたものです。62 では入力の整数への変換も不要になり、その起動 (1 token あたり約 250 回/GPU) がなくなりました。64 では、fp32 への変換を型変換命令から、より軽い `byte_perm` (バイトの並べ替え) に替えました。

![fp32 で内積を計算する (0.5、16、62、64)](m10-images/k1_fp32.svg)

<a id="fig-k2"></a>

#### 16 バイト単位で読む (64、69)

同時に読めるデータの量は、おおよそ「スレッド数 x 1 回に読むバイト数」で決まります。図は 69 の F16 の例です。64 では、16 バイト境界にそろっていない Q6_K も 16 バイト単位で読めるようにしました。

![16 バイト単位で読む (64、69)](m10-images/k2_wide_load.svg)

<a id="fig-k3"></a>

#### 2〜4 token をまとめて計算する (65)

MTP は、予測した token が正しいかを 2〜4 token まとめて検証します。重みの変換は 1 回で済み、結果は 1 token ずつ計算したときと bit 単位で同じです。3 token の Q4_K の行列積 (4096 x 14336) は 1.35 ms から 0.84 ms になりました。

![2〜4 token をまとめて計算する (65)](m10-images/k3_multi_token.svg)

<a id="fig-k4"></a>

#### ブロックの形を変える (1、20)

計算式は変えず、1 ブロックのスレッド数と担当する行数だけを調整しました。図は 1 token のとき (1) です。20 は 2〜8 token 用に同じ調整をしたもので、たとえば Q4_0 と Q8_0 は 1 warp x 4 行にしました。

![ブロックの形を変える (1、20)](m10-images/k4_block_shape.svg)

<a id="fig-k6"></a>

#### MoE の少数 token を直接計算する (5)

cuBLAS は大きい行列には速い一方、準備に時間がかかります。8 token までは、準備の要らない MMVQ のほうが速いと分かりました。

![MoE の少数 token を直接計算する (5)](m10-images/k6_small_batch.svg)

<a id="fig-k5"></a>

#### SM あたり 2 ブロックを動かす (66)

M10 の 1 GPU には SM (演算ユニットのまとまり) が 5 つあります。共有メモリの使用量を減らし、1 つの SM で 2 ブロックを同時に動かします。32k の文脈の attention カーネルは 1381 us から 651 us になりました。

![SM あたり 2 ブロックを動かす (66)](m10-images/k5_two_blocks.svg)

### 図解: 2. 起動回数と待ち時間の削減

<a id="fig-l1"></a>

#### 手順を記録して再生する (2)

CUDA graphs は、カーネルの並びを記録しておき、1 回の呼び出しで全部を実行する機能です。Maxwell では既定で無効だったので、有効にしました。

![手順を記録して再生する (2)](m10-images/l1_graphs.svg)

<a id="fig-l2"></a>

#### 全 GPU に発行してから待つ (36)

プロンプト処理の MoE では、どの expert を使うかを CPU が読むため、GPU の完了を待つ箇所があります。以前はそこで残りの GPU への発行も止まり、GPU が 1 つずつ順に動いていました。

![全 GPU に発行してから待つ (36)](m10-images/l2_issue_order.svg)

<a id="fig-l3"></a>

#### 起動をまとめる (49、68)

68 は、同じ入力を使う行列積を 1 回の起動にまとめます。図は線形 attention の例です。49 は、expert の番号を GPU 内の番号に直すだけの起動を、行列積のカーネルに取り込みました (1 token あたり 120 回から 4 回)。

![起動をまとめる (49、68)](m10-images/l3_merge.svg)

<a id="fig-ru3"></a>

#### MTP の追いつきをまとめる (RU3)

検証で確定した token は、MTP の側の KV キャッシュにも入れる必要があります。これまではそのためだけに 1 回計算していました。次の下書きの 1 回目と同じバッチに入れれば、起動と待ちが 1 回減ります。

![MTP の 1 周](m10-images/r1_round.svg)

<a id="fig-ru5"></a>

#### プロンプトを読む間は K と V だけ (RU5)

![プロンプトを読む間の MTP の層](m10-images/r3_prefill.svg)

<a id="fig-q7"></a>

#### 下書きのグラフを残す (Q7)

MTP の下書きは、1 回目が 1〜3 token、2 回目が 1 token と、毎回大きさが変わります。以前は大きさが変わるたびに計算グラフを作り直していました。大きさごとに置き場を持てば、2 回目からは入力を入れ替えるだけで済みます。

![下書きの計算グラフを token 数ごとに残す](m10-images/q4_slots.svg)

### 図解: 3. 複数 GPU での分担

<a id="fig-g1"></a>

#### tensor 分割 (13、28)

生成では 1 token ずつしか進められないので、layer 分割では GPU を増やしても速くなりません。tensor 分割は 1 つの層を全 GPU で計算します。その代わり、合計 (AllReduce) が何度も必要になります。

![tensor 分割 (13、28)](m10-images/g1_tensor_split.svg)

<a id="fig-g2"></a>

#### flat 集計 (42)

生成のときに合計するデータは数 KB しかなく、転送よりも段取りの時間が目立ちます。そこで、全 GPU が読み書きできるホストメモリを使い、1 段で終わらせます。通番は、今回の値がそろったことを確かめるための番号です。

![flat 集計 (42)](m10-images/g2_flat.svg)

<a id="fig-ru4"></a>

#### 2 段の flat 集計 (RU4)

1 段の flat では、全 GPU が 8 枚分の値を読みます。MTP の検証は 3 token なので量が 3 倍になり、以前は上限を超えて NCCL に回っていました。各 GPU が 1/8 ずつ合計を受け持てば、読む量は GPU の数によらず約 2 枚分で済みます。

![2 段の flat 集計](m10-images/r2_two_phase.svg)

<a id="fig-g3"></a>

#### expert を丸ごと割り当てる (46)

expert は 256 個あり、token ごとに一部だけを使います。expert を細かく切ると、どの GPU も使う expert の全部に手を付けることになり、小さな計算が増えます。丸ごと割り当てると、計算の数が減ります。

![expert を丸ごと割り当てる (46)](m10-images/g3_experts.svg)

<a id="fig-g4"></a>

#### shared expert も分割する (67)

shared expert は、どの token でも必ず使う expert です。以前は全 GPU が同じものを持ち、同じ計算をしていました。

![shared expert も分割する (67)](m10-images/g4_shared_expert.svg)

<a id="fig-lc"></a>

#### attention を全 GPU で分担する (LC)

このモデルは K/V head が 2 個しかありません。tensor 分割は K/V head を単位に割り当てるので、通常の attention の層は 8 GPU のうち 2 GPU だけが計算していました。同じ K/V を 4 GPU ずつに持たせ、仕事を 1/8 ずつに分けます。

![attention の GPU への割り当て](m10-images/fig1_placement.svg)

**プロンプト処理**では、Q と K の掛け算が時間の大半を占めます。そこで Q head を分けます。担当外の head は 0 で埋めるので、もともとある AllReduce の合計だけで結果がそろいます。

![プロンプト処理での Q head の分担](m10-images/fig2_heads.svg)

**生成**では、K/V をメモリから読む時間が大半を占めます。Q head を分けても読む量は減らないので、K/V の行を分けます。softmax には全体の最大値と分母が要るため、その 2 つだけを GPU 間で交換します。文脈が約 4096 token を超えたときに使います。

![生成での K/V の行の分担](m10-images/fig3_rows.svg)

式と、減った時間の内訳は [長い文脈のレポート](../report/2026-12-26_003211_m10_long_context.md) にあります。

<a id="fig-q1"></a>

#### 選ばれた行だけを読む (Q1)

Qwen4 の attention は、文脈の中から関係の深い約 2,048 行だけを選んで使います。以前の Maxwell では全部の行を読み、使わない行を捨てていました。選ばれた行の番号の表を引けば、読む量は文脈の長さによらず一定になります。

![選ばれた行だけを読む attention](m10-images/q1_rows.svg)

<a id="fig-q2"></a>

#### 行の表の仕事を分ける (Q2)

![K/V の複製と行の表の分担](m10-images/q2_replicas.svg)

<a id="fig-lp1"></a>

#### attention の計算でレジスタを使い回す (LP1)

これまでは、小さい計算のたびに K と Q の両方を共有メモリから読んでいました。Q と途中の合計をレジスタに置いたままにし、K の 1 行を 8 個の query で使い回します。スコアの集計では、lane ごとに並び順をずらしておくことで、送る値と残す値を選ぶ命令をなくしました。

![レジスタでの使い回し](m10-images/n1_register_tiling.svg)

<a id="fig-pp1"></a>

#### MoE の計算を 1 回の起動にまとめる (PP1)

プロンプト処理では、どの expert に何個の token が来るかが毎回変わります。これまでは CPU がその番号を読んで、expert ごとに計算を起動していました。今は GPU が番号を数えて仕事の表を作り、up、gate、down をそれぞれ 1 回の起動で計算します。重みはレジスタ上で fp32 に戻し、最大 16 列で使い回します。

![MoE の計算を 1 回の起動にまとめる](m10-images/p1_one_launch.svg)

以前の試作 (18) は、入力を 32 行ごとに読み直していたため遅くなりました。PP1 は 1 ブロックで 512 行をまとめて計算するので、読み直しがほとんどありません。

<a id="fig-lp2"></a>

#### 入力を全 GPU に同時に送る (LP2)

attention の mask は「query の数 × 文脈の長さ」の表で、文脈が長いと数十 MB になります。1 GPU ずつ待ちながら送るのをやめ、まとめて送り始めて最後に 1 回だけ待ちます。

![mask の並列転送](m10-images/n2_parallel_upload.svg)

<a id="fig-pp2"></a>

#### expert の複製で負荷をそろえる (PP2)

expert の人気には偏りがあり、一番忙しい GPU は平均の約 2 倍の列を計算していました。ほかの GPU はその終わりを待ちます。隣の GPU の expert も持っておけば、仕事の一部を引き受けられます。

![expert の複製で負荷をそろえる](m10-images/p2_expert_copies.svg)

図の値は、計測に使ったバッチの 1 層の実際の列数から計算したものです。隣へ渡すだけでも、順に送ることで離れた GPU の空きまで使えます。一番忙しい GPU の列数は、40 層の平均で 1021 から 604 に減ります (平均は 512)。GPU あたり 2.0 GiB の VRAM を余分に使います。

<a id="fig-q6"></a>

#### 生成でも expert の複製を使う (Q6)

![expert の複製を使って仕事をそろえる](m10-images/q3_ring.svg)

PP1 と PP2 の詳細は [プロンプト処理のレポート](../report/2026-12-27_014827_m10_prompt_processing.md) にあります。LP1 と LP2 の詳細は [長い文脈のプロンプト処理のレポート](../report/2026-12-26_183424_m10_long_context_pp.md) にあります。

## 試して採用しなかったもの

| # | 内容 | 結果 |
|---|---|---|
| 3 | Q4_0 / Q8_0 の MMVQ を fp32 の内積にする | 遅くなった (Q8_0 は後に 62 の別の方法で改善) |
| 6 | 行列積と後続の計算を融合する (fusion) | 起動は 7% 減ったが、生成は約 1% 遅くなった |
| 7 | バッチ用の量子化行列積 (MMQ) を有効にする | tensor 分割で +2.4%、layer 分割で -4.5% |
| 11 | 自前の行列積を使う列数の上限を変える | 今の 256 が妥当 |
| 18 | 全 expert を 1 回の起動で計算する (最初の試作) | 2〜8 倍遅い。作り直して PP1 で採用 |
| 27 | GPU ごとに別スレッドから発行する | 生成が 3〜5% 遅い |
| 33 | 別 GPU の小型モデルで投機デコードを重ねる | 単体の速度に届かない |
| 41 | 入力の転送を非同期にする | 文脈が空のときは差なし。長い文脈では効くので、後に LP2 で採用 |
| - | Qwen4 の hyper-connection を token ごとに GPU 間で分ける (`LLAMA_SPLIT_HC`) | プロンプトは変わらず、取り消した |
| - | Q8_0 の重みを並べ替えて 16 バイト単位で読む | 効果なし。すでにメモリ帯域が上限 |
| - | 自信の低い MTP の下書きを途中で打ち切る (`--spec-draft-p-min`) | どの値でも遅い。検証の token 数が変わり、グラフの作り直しが増える |

## 使い方

```bash
# ビルド (NCCL は NVCC_GENCODE=sm_50 を付けてソースからビルドしておく)
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<nccl>/include -DNCCL_LIBRARY=<nccl>/lib/libnccl.so
cmake --build build -j 16

# 実行 (8 GPU)
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./build/bin/llama-server -m <model.gguf> -ngl 99 -sm tensor -fa 1 -b 2688 -ub 1344
```

| 環境変数 | 意味 | 既定 |
|---|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | 小さいデータの集計に専用カーネルを使う (3 GPU 以上) | NCCL |
| `LLAMA_SPLIT_EXPERTS=1` | expert を番号ごとに GPU へ割り当てる | 無効 |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | K/V head より GPU が多いとき、attention を全 GPU で分担する (Qwen3.5 / 3.6 / Qwen4、均等な tensor 分割、CUDA だけ)。imatrix の作成には使えない | 無効 |
| `LLAMA_SPLIT_EXPERT_REPLICAS=1` | expert の複製を隣の GPU にも置く (PP2)。`LLAMA_SPLIT_EXPERTS=1`、均等な tensor 分割、同じ機種の GPU 3 枚以上、Q4_K / Q5_K の expert が条件。expert の重みのメモリが 2 倍になる | 無効 |
| `GGML_CUDA_NO_MMV_Q8_0=1` | 62 のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_NO_MMV_F=1` | 69 のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_NO_MMV_N=1` | RU1 の 2〜4 token のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_FA_PP=0` | LP1 のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_MMID_BATCH=0` | PP1 のカーネルを使わない (比較用) | 使う |
| `GGML_CUDA_MMID_RING=0` | Q6 の負荷の分担を使わない (比較用) | 使う |
| `LLAMA_GRAPH_SLOTS=0` | Q7 のグラフの使い回しをしない (比較用) | 使う |

### 用途ごとの選び方

- **1 人で使う:** 8 GPU + MTP (`--spec-type draft-mtp --spec-draft-n-max 2`、MTP 版のモデルが必要)。RU1〜RU6 の前の計測で、6 種のプロンプトの平均は 46.1 t/s、MTP なしは 41.1 t/s
- **日本語が中心:** RU1〜RU6 の前は MTP なしのほうが速かった (41.3 t/s、MTP ありは 36.5 t/s)。その後は測り直していない
- **2 人以上が同時に使う:** 4 GPU を 2 インスタンス。MTP は使わない

計測したモデルは主に Qwen3.6-35B-A3B です。46 と 67 は MoE だけに効きます。ほかの GPU での効果は確かめていません。

## 詳しい資料

- [最終レポート](../report/2026-12-25_173146_m10_final_report.md): 最適化前との比較、連続運転、再現方法
- [長い文脈のレポート](../report/2026-12-26_003211_m10_long_context.md): attention の分担の仕組みと計測結果
- [長い文脈のプロンプト処理のレポート](../report/2026-12-26_183424_m10_long_context_pp.md): LP1 と LP2 の仕組みと計測結果
- [プロンプト処理のレポート](../report/2026-12-27_014827_m10_prompt_processing.md): PP1 と PP2 の仕組みと計測結果
- [実使用の速さのレポート](../report/2026-12-28_132249_m10_real_use_speed.md): RU1〜RU6 の仕組みと計測結果
- [Qwen4 のレポート](../report/2027-01-01_010402_m10_qwen4_speed.md): Q1〜Q9 の仕組みと計測結果
- [施策表](../experiments/m10/STATE.md): 約 70 施策の結果と判断の記録
- [施策ごとの計測結果](../experiments/m10/results/)
- [最適化前の計測と調査](../report/2026-12-13_195652_m10_maxwell_baseline.md)

## 出典

0.5 は [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT License) のパッチ `02-cuda-nodp4a.patch` を移植したものです。16、64、65、62、69、66 のカーネルは、これを土台に拡張しました。
