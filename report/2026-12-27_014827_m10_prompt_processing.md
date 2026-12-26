# Tesla M10 のプロンプト処理の高速化レポート (12-27 の日次報告を含む)

- **実施日時**: 2026年12月27日 01:48 (JST)。GPU を使う作業は 12月26日 22:24 から
- **実稼働時間**: 3.39 h / 72 h

## 添付ファイル

- [実装プラン](attachment/2026-12-27_014827_m10_prompt_processing/plan.md) (最初の計測計画。今回の作業の条件は PROTOCOL.md にある)
- 解説の図: [1 回の起動にまとめる](attachment/2026-12-27_014827_m10_prompt_processing/p1_one_launch.svg)、[expert の複製](attachment/2026-12-27_014827_m10_prompt_processing/p2_expert_copies.svg)
- [計測結果とスクリプト](../experiments/m10/results/prompt-pp/)

## 結果

512 token のプロンプト処理は、文脈なしで 409 t/s から 554 t/s (1.36 倍) になった。文脈 32k では 1.22 倍、64k では 1.17 倍である。ゴールの条件はすべて満たした。

| 条件 | 目標 | 基準 | 改善後 | 判定 |
|---|---|---:|---:|---|
| 文脈なしの pp512 | 500 t/s 以上 | 408.62 | **553.86** | 達成 |
| 文脈 32k の pp512 | 330 t/s 以上 | 288.42 | **352.69** | 達成 |
| 文脈 64k の pp512 | 245 t/s 以上 | 223.14 | **261.12** | 達成 |
| 文脈なしの tg128 | 基準の 99% 以上 | 42.57 | 42.63 (100.1%) | 達成 |
| 文脈 32k の tg128 | 基準の 99% 以上 | 40.61 | 40.44 (99.6%) | 達成 |
| 文脈 64k の tg128 | 基準の 99% 以上 | 37.71 | 37.87 (100.4%) | 達成 |
| mean KLD (文脈 512、40 chunks) | 0.004 以下 | 0.00290 | 0.00282 | 達成 |
| mean KLD (文脈 8192、2 chunks) | 0.004 以下 | 0.00139 | 0.00141 | 達成 |
| 全 op テストの FAIL | 増えない | 1 件 | 1 件 | 達成 |

速度は、基準と改善後を交互に 3 巡計測した平均である (1 巡につき 2 回反復)。KLD は layer 分割を基準にした値である。基準の KLD と op テストの値は、前回のゴールの最終ビルド (今回の基準と同じソース) で測ったものを使った。改善後の値は、すべて同じ最終ビルド (`2942bb3b9`) で測った。

補足:

- 4 token ずつ処理する条件の KLD は 0.00451 で、基準とまったく同じ値だった。少ない token では新しいカーネルを使わないためである
- op テストの FAIL は `SIGMOID_BACK` の 1 件で、対応ケースがないために FAIL と表示される。施策前からある。OK は基準と同じ 18370 件である。`MUL_MAT` は前回と同じく、途中の assert で止まるまでの範囲の結果である
- 今回足した MoE のテスト (21 件) は上の一覧に入らないので別に実行し、全部 OK だった

## 前提・目的

- 目的: 文脈の長さによらないプロンプト処理の時間 (512 token で約 1.26 秒) を縮める。生成は今より遅くしない
- 条件: モデルは Qwen3.6-35B-A3B UD-Q4_K_XL、8 GPU の tensor 分割、`-ub 512` に固定。詳細は [PROTOCOL.md](../experiments/m10/PROTOCOL.md) の「プロンプト処理のゴール」
- 基準: 開始時の `m10-opt` を `LLAMA_SPLIT_ATTN_REPLICAS=1` で動かしたもの
- 前回の結果: [長い文脈のプロンプト処理のレポート](2026-12-26_183424_m10_long_context_pp.md)

## 最初に内訳を測った

GPU のトレース (nvprof) で調べると、1 層約 30 ms のうち約 17 ms を MoE が占めていた。計算以外の時間も多い。

- CPU が expert の番号を読むのを待つ時間: 約 1.2 ms を 3 回
- 結果を元の順に戻す処理: 約 2.0 ms
- expert の行列積 (up、gate、down): 2.4 + 2.4 + 3.0 ms
- SWIGLU と加重和: 0.52 + 0.57 ms

## 変更 1: MoE の計算を 1 回の起動にまとめる

expert ごとに計算する token の数は、バッチごとに変わる。これまでは CPU がその番号を読み、列を expert の順に並べ替え、expert ごとに計算を起動し、結果を元の順に戻していた。

![MoE の計算を 1 回の起動にまとめる](attachment/2026-12-27_014827_m10_prompt_processing/p1_one_launch.svg)

新しい処理では、GPU が番号を数えて「どの expert の、どの列を計算するか」の表を作る。表の 1 行は最大 16 列の仕事 (タイル) で、1 回の起動ですべてのタイルを計算する。

- 1 ブロックが 512 行をまとめて計算する。以前の試作 (施策 18) は 32 行ごとに入力を読み直していて遅かった
- 重みはレジスタ上で fp32 に戻し、合計もレジスタに置く
- 4、8、16 列用の計算を使い分け、列の少ない expert での無駄を減らす
- SWIGLU は down の入力を読むときに計算する。加重和は表の位置から直接読むので、元の順に戻す処理が要らない

文脈なしの pp512 は 408.8 から 481.7 t/s になった (1 巡)。

## 変更 2: expert の重みを隣の GPU にも置く

変更 1 の後に残ったのは、GPU ごとの仕事の偏りである。expert の人気には差があり、一番忙しい GPU は 1 層あたり 1021 列を計算していた。平均は 512 列で、ほかの GPU は終わるのを待つ。偏り方はバッチと層で変わるので、固定の割り当てでは直せない。

そこで、各 GPU に隣の GPU の expert も持たせ、バッチごとに分担を決め直す。

![expert の複製で負荷をそろえる](attachment/2026-12-27_014827_m10_prompt_processing/p2_expert_copies.svg)

- 図の列数は、計測に使ったバッチの 1 層の実際の値から計算した。40 層の平均では、一番忙しい GPU の列数が 1021 から 604 に減る計算になる
- 仕事を渡す相手は隣だけだが、隣もさらにその隣へ渡せるので、離れた GPU の空きも使える
- どの GPU も同じ番号の表から同じ計算で分担を決めるので、GPU 間の相談は要らない。担当外の結果は 0 とし、もともとある AllReduce で合計する
- 8 token 以下 (生成) では、これまでどおり自分の expert だけを計算する

文脈なしの pp512 は 481.4 から 553.6 t/s になった (1 巡)。

### メモリの代償

文脈 128k で llama-server を動かしたときの使用量は、GPU あたり 4470 MiB から 6556 MiB に増えた (+2.0 GiB)。8 GB の GPU で余っていた VRAM を速度に換えた形である。もっと大きいモデルなどで VRAM が足りないときは `LLAMA_SPLIT_EXPERT_REPLICAS` を指定しなければよく、変更 1 の効果だけが残る。

## 時間の内訳の変化

文脈なしの pp512 を 1 回トレースした値 (nvprof を付けたので、実際より少し遅い)。

| | 計算 (最も遅い GPU) | AllReduce |
|---|---:|---:|
| 基準 | 1108 ms | 173 ms |
| 変更 1 | 892 ms | 186 ms |
| 変更 1 + 2 | 756 ms | 187 ms |

変更 1 の後は、各 GPU の計算が平均約 710 ms なのに、集計を待つ相手の分だけ 892 ms かかっていた。変更 2 でこの差の大半がなくなった。

## 正しさの確認

- CUDA と CPU の結果を比べるテストを足した。MoE の一連の計算が 15 件、複製で分担したときの合計が 6 件で、全部 OK。既存の `MUL_MAT_ID` 1686 件も OK
- `GGML_CUDA_MMID_BATCH=0` で新しいカーネルを切ると、6 種のプロンプトで最初の token の確率と続く 24 token の文が基準ビルドと一致した
- llama-server で、長いプロンプト、MTP、slot の保存と復元、2 並列を確認した。並列のとき片方の出力が単独のときと変わったが、同じ現象は基準ビルドにも出ている
- 別の agent によるコードレビューでは、計算の漏れや重複は見つからなかった。1 token あたり 14〜15 個の expert を使うモデルで止まる不具合が見つかり、直した。機種の違う GPU を混ぜて複製を使うと結果が壊れるおそれがあったので、起動時に止めるようにした。最終計測はこの修正の後に行った

## 使える条件

- 変更 1 は、dp4a のない NVIDIA GPU で、expert が Q4_K / Q5_K、9 token 以上のときに自動で使われる
- 変更 2 は `LLAMA_SPLIT_EXPERT_REPLICAS=1` を指定したときだけ使う。`LLAMA_SPLIT_EXPERTS=1`、均等な tensor 分割、同じ機種の GPU 3 枚以上が必要である
- 1 回に処理する token (`-ub`) が 1344 を超えると、256 expert のモデルでは分担の決め直しをしない。共有メモリに表が収まらないためである。結果は正しいが、速くならない
- 計測したモデルは Qwen3.6-35B-A3B だけである

## 残る律速

- 文脈なしの pp512 は約 0.92 秒。大半は各 GPU の計算で、AllReduce が約 0.19 秒 (上のトレースの値) を占める
- expert の列数の偏りは、一番忙しい GPU で平均の約 1.18 倍まで減った。残る大きな計算は、expert の行列積そのもの (1 層約 6.5 ms) と、Q8_0 の重みを fp32 に戻して行う普通の行列積である
- 文脈 64k では pp512 の約 1.96 秒のうち、約 1 秒が文脈の長さに比例する時間 (主に attention) である

## 環境情報

- サーバ: t120h-m10 (HPE、Tesla M10 x 4 枚 = 16 GPU、compute capability 5.0)、ファンは MaximumCooling
- 使用 GPU: 0,2,3,4,6,12,13,14 (MoE のテストは GPU 1、全 op テストは GPU 2,6,12,14)
- ドライバ 570.124.06、CUDA 12.8、NCCL 2.32.7 (sm_50 向けにビルド)
- ビルド: `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON`
- commit: 基準は開始時の `m10-opt` (`78911eb2c`)、最終 `2942bb3b9` (branch `m10/moe-batch`)
- モデル: Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf。サーバの確認は MTP 版

## 再現方法

```bash
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL
export LLAMA_SPLIT_EXPERT_REPLICAS=1   # 変更 2 (外すと変更 1 だけ)
export CUDA_VISIBLE_DEVICES=0,2,3,4,6,12,13,14

# 速度 (1 条件)
./build-nccl/bin/llama-bench -m Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -sm tensor -fa 1 -ngl 99 -p 512 -n 128 -d 0 -r 2

# KLD、交互 A/B 3 巡、サーバの確認、全 op テスト (中で results/long-ctx/ のスクリプトを呼ぶ)
bash experiments/m10/results/prompt-pp/final.sh

# MoE のテスト
CUDA_VISIBLE_DEVICES=1 ./build-nccl/bin/test-backend-ops test -b CUDA0 -o MOE_FFN,MOE_FFN_RING

# VRAM の比較
bash experiments/m10/results/prompt-pp/vram.sh
```
