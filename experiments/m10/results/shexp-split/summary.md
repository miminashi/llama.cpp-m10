# 67 shexp-split: qwen35moe の shared expert を GPU 間で分割

- 実施: 2026-12-24 18:40-19:10 JST、ブランチ `m10/shexp-split` (base: m10-opt `124dce41d`)
- 結果: **keep**。Qwen3.6-35B-A3B N=8 `-sm tensor` + expert split で **tg128 37.85 -> 39.89 t/s (+5.4%、26.42 -> 25.07 ms/token、4 組すべて B が上)**、**pp512 337.9 -> 363.4 t/s (+7.5%)**。N=4 は tg +4.1%、pp +5.8% (1 組)。
- 1 層あたりの AllReduce 回数は変わらない (subgraph 数 80/81 = 2/層、下記)。GPU あたりモデルバッファ **-111.5 MiB** (N=8)。
- 精度: decode (-ub 1) の KLD は A と同じ (0.002252 vs 0.002244)。batch (-ub 512) は 0.002719 vs 0.002907 で丸め差の範囲。MTP (draft-mtp K=2) も動作する。

## 前提・目的

- 本番は Qwen3.6-35B-A3B UD-Q4_K_XL (arch qwen35moe) を 8 GPU の `-sm tensor` (meta backend)、`GGML_CUDA_ALLREDUCE=flat`、`LLAMA_SPLIT_EXPERTS=1` で動かす。
- 以前のプロファイル (mmvq-slice-shape、62) で、qwen35moe の shared expert (`ffn_{up,gate,down}_shexp`、すべて Q8_0、n_ff_shexp = 512) は **mirrored** で、全 GPU が 1 token ごとに約 134 MB (40 層 x 3 x 512 x 2048 x 34/32 byte) を読むと分かった。これは GPU ごとの dense Q8_0 読み出しの約 1/3。
- dsv4 / glm5_next はすでに shared expert を分割している (up/gate を AXIS_1、down を AXIS_0)。同じことを qwen35moe でも行う。見込みは 134 MB x 7/8 / 80 GB/s = 約 1.5 ms/token。

## 設計

変更は `src/llama-model.cpp` の `llama_meta_device_get_split_state` のみ。

1. 分割軸: dsv4 / glm5_next の条件に `LLM_ARCH_QWEN35MOE` を加えた。up/gate は AXIS_1 (出力行)、down は AXIS_0 (K)。すべて `ffn_down_shexp` を基準テンソルにするので、3 つのスライス境界とローテーションは一致する。
2. 粒度: shexp の粒度は `lcm(blck_size, 128)` = 128 だった。n_ff_shexp = 512 を 8 GPU に分けると 128 単位では `[0,128,0,128,...]` になり、半数の GPU が空で残りが 1/4 を読む (層ごとの最大は 1/4 で、利得は 7/8 でなく 3/4)。そこで shexp だけ、`ne < n_devices * g` の間は g を半分にする (量子化ブロック 1 個まで)。Q8_0 なら N=8 で 64 行ずつ、N=4 は 128 のまま。dsv4 / glm5_next でも n_ff_shexp が小さいときだけ同じく細かくなる (n_ff_shexp >= n_devices x 128 なら変化なし)。
3. sigmoid ゲート: `ffn_gate_inp_shexp` (n_embd のベクトル) は mirrored のまま。`down_partial * sigmoid(gate)` は線形なので部分和に掛けてよい。meta backend の `get_i_delayed_branch` の `absorb_muls` が「mirrored な src[1] との MUL」を部分和側に吸収し、`get_i_delayed` の「AllReduce(a) + AllReduce(b) == AllReduce(a + b)」で `moe_out + ffn_shexp_gated` の ADD まで AllReduce を遅らせる。meta backend の変更は不要だった。
4. AllReduce 回数の確認: 一時的に `n_subgraphs` を出力するパッチ (コミットしていない) で確認。B は 4018 ノードで 80 / 81 subgraph (40 層 x 2 (attention/GDN の出力 + FFN) + 出力)。shared expert 用の AllReduce は増えていない。
5. MTP ヘッド (blk.40) も同じ規則で分割される (`ffn_gate_inp_shexp` は BF16、mirrored)。MTP グラフも同じ形 (up/gate/down -> gate MUL -> ADD) なので AllReduce は増えない。

テスト: `tests/test-backend-ops.cpp` に Q8_0 のスライス形状 (m=64 k=2048、m=2048 k=64、n = 1,2,3,4,8,16,512) を追加。GPU 12 で 14/14 OK。

## 環境情報

- サーバ: t120h-m10、GPU: Tesla M10 (cc 5.0) x 8 (0-7 を使用。N=4 は 0-3、テストは 12)、driver 570.124.06、CUDA 12.8
- A: `~/llama.cpp-m10-mss/build-nccl` (m10-opt `124dce41d` と同じコード。MTP 用に `llama-server` ターゲットだけ追加ビルド、ライブラリの md5 は不変)
- B: `~/llama.cpp-m10-shx/build-nccl` (ブランチ `m10/shexp-split`)
- ビルド: `cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so`
- 環境変数: `GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR`
- モデル: `~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`、MTP は `~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf`
- 各実行は使用 GPU が全部 65 C 以下になってから開始。watchdog `~/v2/wdpid.sh` を付けた。期間中の最高温度 83 C、ABORT なし。

## メモリ (GPU あたり、N=8、`-lv 4` の load_tensors)

| | Meta() model buffer |
|---|---:|
| A (mirrored) | 2789.18 MiB |
| B (split) | 2677.64 MiB |
| 差 | -111.5 MiB (= 134 MB x 7/8) |

## A/B (llama-bench `-sm tensor -fa 1 -ngl 99 -p 512 -n 128 -r 3`)

N=8 (GPU 0-7)、順序は A B / B A / A B / B A:

| 組 | A pp512 | B pp512 | A tg128 | B tg128 |
|---|---:|---:|---:|---:|
| r1 | 337.68 | 364.03 | 37.88 | 40.16 |
| r2 | 338.17 | 362.79 | 38.10 | 39.90 |
| r3 | 338.09 | 363.37 | 37.86 | 39.87 |
| r4 | 337.73 | 363.47 | 37.57 | 39.62 |
| 平均 | 337.92 | 363.42 (+7.5%) | 37.85 | 39.89 (+5.4%) |

tg は 26.42 -> 25.07 ms/token (-1.35 ms)。見込み 1.5 ms に近い。

N=4 (GPU 0-3)、1 組:

| | pp512 | tg128 |
|---|---:|---:|
| A | 257.72 | 34.16 |
| B | 272.54 (+5.8%) | 35.57 (+4.1%) |

N=4 は 29.27 -> 28.11 ms/token (-1.16 ms、見込み 134 MB x 3/4 / 80 GB/s = 1.26 ms)。

## 精度 (wikitext-2 test、`-c 512`、8 GPU tensor、KLD の基準は `-sm layer` N=8 の `~/sn/layer.kld`)

| 条件 | A PPL | B PPL | A mean KLD | B mean KLD | A same top p | B same top p |
|---|---:|---:|---:|---:|---:|---:|
| -ub 512、40 chunks | 5.8366 | 5.8345 | 0.002719 +- 0.000130 | 0.002907 +- 0.000147 | 98.147% | 98.118% |
| -ub 1 (decode 経路)、10 chunks | 7.0799 | 7.0863 | 0.002252 +- 0.000138 | 0.002244 +- 0.000140 | 98.039% | 98.314% |

- decode 経路は A と同等。batch 経路は KLD が 0.0002 高いが誤差幅程度で、PPL はむしろ低い。部分和を足す順序が変わった (shared expert も 8 GPU の f32 和に入る) ことによる丸め差と判断。
- 参考: 指示にあった m10-opt tensor の 0.00256 は別の chunk 数の値と思われる。同じ 40 chunks では A = 0.002719。

## MTP 確認 (llama-server、`--spec-type draft-mtp --spec-draft-n-max 2`、temperature 0、max_tokens 256)

| build | prompt | 生成 | t/s (r1 / r2) | draft / accepted |
|---|---|---:|---|---|
| A | code | 256 | 42.96 / 42.09 | 195 / 157 (80.5%) |
| B | code | 256 | 46.41 / 46.45 | 190 / 160 (84.2%) |
| A | prose | 256 | 40.33 / 40.21 | 221 / 144 (65.2%) |
| B | prose | 256 | 41.36 / 41.18 | 226 / 141 (62.4%) |
| A | tool | 52 | 44.70 / 43.39 | 38 / 32 |
| B | tool | 49 | 45.45 / 45.07 | 36 / 30 |

- B でも MTP ドラフトは正常に動き、受理率は A と同程度。各 build 内で r1 と r2 の出力は一致 (md5 同じ)。
- A と B の出力は途中から変わる (code は 153 文字目、prose は 662 文字目、tool は `"tool_call"` と `"tool"` の違い)。どちらも自然な文で、僅差の候補が丸め差で入れ替わったもの。

## 試してやめたこと

| 案 | 理由 |
|---|---|
| 粒度 128 のまま (dsv4 と同じ規則をそのまま適用) | N=8 で 4 GPU が 128 行、4 GPU が 0 行になる。層ごとの最大が 1/4 で利得が減り、0 行スライスは compute flag の特別扱いにも依存する。粒度を下げて 64 x 8 にした (128 版は計測していない) |
| meta backend に shared expert 専用の合流処理を足す | 既存の absorb_muls と分岐合流で AllReduce が 2/層 のまま。不要 |
| qwen3next など同じ形の他 arch にも広げる | 未計測なので今回は qwen35moe だけ |

## 再現方法

```bash
# ビルド (B)
rsync -a --exclude '/build*' --exclude .git ./ t120h-m10:~/llama.cpp-m10-shx/
ssh t120h-m10
cd ~/llama.cpp-m10-shx && export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so
cmake --build build-nccl -j 32 --target llama-bench llama-perplexity llama-server test-backend-ops

# テスト
CUDA_VISIBLE_DEVICES=12 build-nccl/bin/test-backend-ops -o MUL_MAT -b CUDA0 -p "type_a=q8_0,type_b=f32,m=(64|2048),n=[0-9]*,k=(64|2048),"

# A/B と KLD (run.sh = ab.sh N=8 4 組 + N=4 1 組 + ppl.sh ub512/ub1)、MTP
mkdir -p ~/shx/scripts && cp <このディレクトリ>/*.sh <このディレクトリ>/prompt_*.txt ~/shx/scripts/
cd ~/shx && nohup scripts/run.sh > run.log 2>&1 & ~/v2/wdpid.sh $! 0,1,2,3,4,5,6,7 &
cd ~/shx && nohup scripts/mtp.sh > mtp.log 2>&1 & ~/v2/wdpid.sh $! 0,1,2,3,4,5,6,7 &
```

## ファイル

- `ab.sh`、`ppl.sh`、`run.sh`、`mtp.sh`、`prompt_*.txt` (spec-mtp から複製)
- `data/ab_n8/`、`data/ab_n4/`: llama-bench jsonl
- `data/ppl/`: KLD 統計
- `data/mtp/summary.txt`: MTP の結果 (生成数、t/s、draft、accepted、出力 md5)
- `data/mem.txt`: モデルバッファサイズ
