# 49 mmid-local-ids-once / 68 same-input-fuse: decode 経路のカーネル起動を減らす

- 実施: 2026-12-24 19:10-21:41 JST、ブランチ `m10/launch-reduce` (base: m10-opt `5a6dc6e93`)
- 結果 (最終版 F、N=8 `-sm tensor`、6 組): **tg128 39.52 -> 40.65 t/s (+2.86%)**、pp512 は変化なし (+0.07%)。49 だけ (B49) は +1.07% (39.94 t/s)。
- GPU 0 の 1 token あたりのカーネル数: **1481 -> 1189 (-292、-20%)**。
- 精度: `-ub 512` は A とビット一致。`-ub 1` は PPL 7.0863 -> 7.0880、KLD 0.002244 -> 0.002257 (誤差内。F32 の beta / alpha の内積の足し順が変わるため)。MTP (draft-mtp K=2) は A と同じ出力。
- 判定: **49 は keep** (B49 は 3 回の A/B で +1.07 / +1.37 / +2.36%)。**68 は keep** (最終版は B49 に対してさらに +1.8% (40.65 / 39.94))。ただし 68 の効果の大半は線形 attention 層の qkv / z / beta / alpha の 4 本をまとめた部分 (F32 の小さい行列を含む) から来ており、shared expert の gate/up/GLU 融合と full attention の Q/K/V 融合は単独では誤差程度 (下記の分離計測)。

## 前提・目的

- 本番構成: Qwen3.6-35B-A3B UD-Q4_K_XL (qwen35moe) を 8 GPU の `-sm tensor` (meta backend)、`GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR`、CUDA graph 有効で動かす。tg は約 39.9 t/s (25 ms/token)。
- 以前の調査で、CUDA graph 内の小さいカーネル 1 本に約 2.7 us の固定費がかかり、GPU あたりの mat-vec スライス (2048x1024、2048x512、512x2048) は起動律速と分かっている。
- 49: expert split では MUL_MAT_ID ごとに `mmid_local_ids_kernel` (global expert id -> local id) を起動する。gate / up / down で 3 回、同じ ids から同じ結果を作っている。
- 68: 同じ入力ベクトルを読む mat-vec (線形 attention の qkv と z、full attention の Q / K / V、shared expert の up と gate) を 1 回の起動にまとめる。既存の CUDA fusion (`ggml_cuda_should_fuse_mul_mat_vec_q`) は `cc < GGML_CUDA_CC_VOLTA` で無効で、有効にしても汎用 MMVQ (q8_1 量子化 + dp4a エミュレーション) に行くので、Maxwell 用の mvq8 (mmv-nodp4a.cuh) より遅い。そのため nodp4a 側に専用の経路を作った。
- まず nvprof で 1 token あたりの起動数と時間を測り、効果のありそうなものだけ実装する。

## 計測 (nvprof、改修前 A、GPU 0、1 token あたり)

`nvprof --print-gpu-trace`、`llama-bench -p 0 -n 32`、最後の 16 token の平均 (prof.sh / ana.py)。nvprof 下ではホスト側が遅くなり wall は 42.5 ms/token になるので、時間は GPU 上のカーネル時間として読む。

| 候補 | 起動数/token | GPU 時間/token | 1 本あたり |
|---|---:|---:|---:|
| 49: `mmid_local_ids_kernel` (gate/up/down の 3 回 x 40 層) | 120 | 263 us | 2.2 us |
| 68a: shared expert up / gate (Q8_0、64 行) + SWIGLU (x 40 層) | 80 + 40 | 536 + 110 us | 6.7 / 2.75 us |
| 68b: 線形 attention qkv (Q8_0 1024 行) / z (Q8_0 512 行) / beta / alpha (F32 4 行ずつ) x 30 層 | 120 | 2180 us | 40.3 / 22.2 / 5.1 / 5.1 us |
| 68c: full attention Q / K / V (GPU 0 が持つ 3 層) | 9 | 494 us | 141 / 11.8 / 11.8 us |
| (参考) router `ffn_gate_inp` (F32 256 行、mirrored) | 40 | 1471 us | 36.8 us |

- 全体: 1481 カーネル/token。
- グラフのノード順 (一時的なダンプで確認): shexp の up / gate / SWIGLU は隣接している。qkv と z は隣接しておらず (z は GDN の後ろ)、beta / alpha も間に別ノードがある。Q と K / V の間にも norm などが入る。meta backend の各デバイスのグラフには CUDA backend の graph_optimize が呼ばれない (`ggml-backend-meta.cpp` の `graph_optimize = nullptr`) ので、CUDA 側で並べ替えはできない。

## 実装

### 49 (commit `a7a778276`)

- mmv-nodp4a の MUL_MAT_ID カーネル (`mv_ids`、`mvg_ids`) に `id_range {off, n}` を渡し、カーネル内で `id - off` を計算して範囲外 (と負の id) の slot は 0 を書く。`ggml_cuda_mul_mat_id` の先頭で `ggml_cuda_mul_mat_id_vec_nodp4a` を試し、通れば `ggml_cuda_mmid_local_ids` を呼ばない。条件は従来この経路に来た場合と同じ (cc < DP4A、Q4_K/Q5_K/Q6_K、`ne2 <= get_mmvq_mmid_max_batch`、scale なし、few-row MMQ でない)。
- 「1 層 1 回にまとめる (キャッシュ)」ではなく、カーネルに取り込む方を選んだ。キャッシュは層ごとに同じアドレスを別の ids が再利用するので tensor ポインタとグラフ実行ごとの無効化が要り、しかも 1 層 1 本は残る。取り込みなら 120 本中 116 本が消え、状態も持たない。
- 残る 4 本/token は Q6_K の `ffn_down_exps` (k=512 スライス、mvg の条件を満たさず汎用 MMVQ に行く層)。
- 負の offset と skip id (-1) が重なる場合、従来の `mmid_local_ids_kernel` は CPU と違う結果を出す (-1 から offset -2 を引くと 1 になる)。実運用の offset は 0 以上なので影響はないが、両方のカーネルで「元の id が負なら skip」に揃えた。
- テスト: `test_mul_mat_id_expert_split` に k=2048 (mvg_ids 経路) の Q4_K / Q5_K / Q6_K、offset 3 と -2 を追加。

### 68 (commit `ac268be46`、`f005d5d24`)

- `mvq8_body<NW, R, GLU>`: mvq8 の本体を device 関数にした。演算と順序は従来の mvq8 と同じ (ビット一致)。
- `mvq8_glu`: gate と up の行を同じスレッドで読み、`up * silu(gate)` を書く (SWIGLU のみ)。fusion.cu の既存の `{MUL_MAT, MUL_MAT, GLU}` 分岐 (メモリ範囲チェック込み) の中で、cc < DP4A かつ Q8_0 / mvq8 の形なら呼ぶ。
- `mvq8_multi`: 同じ src1 の single-vector MUL_MAT を最大 4 本、grid のブロック範囲で行列を切り替えて 1 回で起動する。Q8_0 (mvq8 の形) と 64 行以下の F32 (`mvf32_body`) を混ぜられる。fusion.cu の `ggml_cuda_try_fuse_q8_0_multi` が、間に view だけを挟む連続した MUL_MAT を集める (gate/up/GLU の組はそちらに任せる。COMPUTE フラグと async read も確認)。
- qwen35moe のグラフ (src/models/qwen35moe.cpp): qkv / z を `build_qkvz` の中で、beta / alpha をその直後に、Q / K / V を `build_qkv` の直後に `ggml_build_forward_expand` して、同じ入力の積を隣接させた。並びが変わるだけで計算は同じ。
- 初版 (`ac268be46`) は `mvq8_multi` が遅かった: 1024+512 行で 106 us (別々なら 78 us)。パラメータ構造体から取ったポインタには `__restrict__` が付かず read-only cache (LDG) を通らないため。`f005d5d24` で重みの読み込みを明示的に `__ldg` にして 75 us (別々 80 us) になった。単体の mvq8 は元から LDG で、時間は変わらない (2048x512: 23.2 -> 23.4 us)。
- テスト: `test_mul_mat_same_input` (Q8_0 / Q4_K / F32 を 2-4 本、F32 混在あり) と、shexp の形の gate/up/GLU (Q8_0、n=64 / 101、k=2048) を追加。

### 改修後 (nvprof、最終版と同じコード、GPU 0、1 token あたり)

| 候補 | 起動数 A -> 改修後 | GPU 時間 A -> 改修後 |
|---|---:|---:|
| 49 local ids | 120 -> 4 | 263 -> 11 us |
| 68a shexp gate/up/GLU | 120 -> 40 | 646 -> 463 us |
| 68b qkv / z / beta / alpha | 120 -> 30 | 2180 -> 1888 us |
| 68c Q / K / V (3 層) | 9 -> 3 | 494 -> 492 us |
| 全カーネル | 1481 -> 1189 | |

GPU 1 / 2 / 7 も 1470 / 1470 / 1481 -> 1180 / 1180 / 1189 本。

## A/B (llama-bench `-sm tensor -fa 1 -ngl 99 -p 512 -n 128 -r 3`、N=8、GPU 0-7)

各実行は使用 GPU が全部 65 C 以下になってから開始。組ごとに順序を回す。

### 最終 (A = m10-opt、B49 = 49 だけ、F = 最終版 `f005d5d24`、6 組)

| | A | B49 | F |
|---|---:|---:|---:|
| tg128 t/s (6 組の平均 +- sd) | 39.52 +- 0.32 | 39.94 +- 0.10 | **40.65 +- 0.19** |
| vs A | | +1.07% | **+2.86%** |
| ms/token | 25.305 | 25.038 | 24.602 |
| pp512 t/s | 363.32 +- 0.91 | 363.66 +- 0.70 | 363.59 +- 0.24 |

組ごとの tg (r1-r6): A 39.33 / 40.15 / 39.44 / 39.30 / 39.40 / 39.49、B49 40.05 / 39.85 / 40.02 / 40.00 / 39.92 / 39.80、F 40.57 / 40.68 / 40.99 / 40.56 / 40.62 / 40.45。F は 6 組すべてで A と B49 より速い。B49 は 6 組中 5 組で A より速い (r2 の A 40.15 は外れ値)。

分離計測の D (= F と同じコード) は +4.39% だったが、最終では +2.86%。両方の計測を合わせると、49 は +1-2.4% (約 0.3 ms/token、116 本 x 約 2.5-3 us と整合)、49+68 は +2.9-4.4% (約 0.7-1.1 ms/token) と見る。

### 分離計測 (同じ build を一時的な環境変数で切り替え、4 組)

一時的に `TMP_NOFUSE68` (68 の融合なし)、`TMP_NOORDER` (qwen35moe の並べ替えなし)、`TMP_NOF32` (multi に F32 を入れない) を入れた build で測った (コミットしたコードには残していない)。

| 構成 | 内容 | tg128 t/s | vs A |
|---|---|---:|---:|
| A | m10-opt | 39.28 +- 0.38 | |
| B49 | 49 だけ (別 build) | 40.21 +- 0.40 | +2.36% |
| L | 49 + `__ldg`、68 なし | 39.65 +- 0.24 | +0.94% |
| C | L + gate/up/GLU + 隣接する Q8_0 の multi (K/V) | 40.09 +- 0.36 | +2.08% |
| E | C + 並べ替え (qkv+z、Q+K+V) | 40.14 +- 0.06 | +2.20% |
| D | E + F32 (beta / alpha) も multi に入れる (= 最終版) | **41.00 +- 0.47** | **+4.39%** |

- pp512 はすべて A と同じ (+-0.3% 以内)。
- L と B49 は実質同じ構成 (L は単体 mvq8 に `__ldg` が入っただけで、カーネル時間は同じ) なのに 0.56 t/s 違う。このノイズ (組あたり +-0.4 t/s 程度) を考えると、L -> C (+1.1%) や C -> E (+0.1%) ははっきりしない。はっきり効いているのは D (E に対して +2.1%、4 組すべて D > E) で、beta / alpha の F32 mat-vec 2 本 (mmvf、5 us ずつ) を qkv / z と同じ起動に入れた分。
- GLU の行数 R の比較 (3 組): R=4 40.65、R=2 40.63、R=1 40.43 t/s で差はない。R=4 (mvq8 と同じ) のままにした。

### 最初の A/B (68 初版 = `__ldg` なし、4 組)

| | A | B (49) | C (49 + 68 初版) |
|---|---:|---:|---:|
| tg128 t/s | 39.38 +- 0.27 | 39.92 +- 0.16 (+1.37%) | 39.83 +- 0.08 (+1.15%) |
| pp512 t/s | 363.31 | 363.26 | 364.02 |

68 の初版は 49 に対して効果なし。`mvq8_multi` が遅かった (上記) のが原因で、`__ldg` を入れて解消した。

## 正しさ

### test-backend-ops (GPU 12)

| op | A ok / fail | F ok / fail |
|---|---:|---:|
| MUL_MAT_ID | 1674 / 0 | 1686 / 0 |
| MUL_MAT_FUSION | 2027 / 0 | 2029 / 0 |
| MUL_MAT_SAME_INPUT | (テストなし) | 13 / 0 |
| MUL_MAT (`type_a=(q8_0\|f32)`) | 495 / 0 | 495 / 0 |

- MUL_MAT_ID は A より 12 件多い (追加した expert split k=2048 のケース)。MUL_MAT_SAME_INPUT は F だけにある (A は該当なし)。
- MUL_MAT は `type_a=(q8_0|f32)` に絞った。単体の MUL_MAT は融合されないので、変更した mvq8 本体 (`__ldg`) の確認になる。

### llama-perplexity (wikitext-2 test、`-c 512 --chunks 10`、8 GPU tensor、KLD の基準は `-sm layer` N=8 の `~/sn/layer.kld`)

| | PPL | Mean KLD | Same top p |
|---|---:|---:|---:|
| A `-ub 512` | 7.081490 +- 0.350877 | 0.003080 +- 0.000297 | 98.078% |
| F `-ub 512` | 7.081490 +- 0.350877 | 0.003080 +- 0.000297 | 98.078% |
| A `-ub 1` | 7.086282 +- 0.351956 | 0.002244 +- 0.000140 | 98.314% |
| F `-ub 1` | 7.087999 +- 0.352130 | 0.002257 +- 0.000142 | 98.275% |

- `-ub 512` は A と全 chunk でビット一致 (n=1 の経路だけを変えたので当然)。
- `-ub 1` の差は誤差の範囲 (PPL +0.0017、誤差 +-0.35。KLD +0.000013、誤差 +-0.00014)。49 + 68 初版 (C、Q8_0 のみ) では `-ub 1` もビット一致だった (PPL 7.086282、KLD 0.002244)。最終版の差は、F32 の beta / alpha の内積を mvf32_body で計算する (足す順序が mmvf と違う) ことによる丸め差。

### MTP (llama-server、`--spec-type draft-mtp --spec-draft-n-max 2`、temperature 0、max_tokens 256)

| プロンプト | A t/s | F t/s | drafted / accepted (A, F とも) | 出力 md5 |
|---|---:|---:|---:|---|
| code | 46.30 | 46.48 | 190 / 160 | 同じ (da7bfdd0) |
| prose | 41.30 | 41.67 | 226 / 141 | 同じ (19388739) |
| tool | 45.70 | 45.65 | 36 / 30 | 同じ (139b6776) |

draft-mtp は A と同じ出力・同じ受理数で動く (1 回ずつ。速度の比較が目的ではない)。

- 49 は MUL_MAT_ID の複数 token 経路 (`mvg_ids<MT=true>`、verify の n=2-3) も通る。68 は n=1 だけ。

## やめたこと・やらなかったこと

| 案 | 理由 |
|---|---|
| 49 を「1 層 1 回」のキャッシュで実装 | カーネルに取り込めば 116/120 本が消え、キャッシュの無効化 (層ごとに ids のアドレスが再利用される) も要らない |
| 既存 CUDA fusion (`ggml_cuda_should_fuse_mul_mat_vec_q`) を cc < 6.1 で有効にする | 有効にすると汎用 MMVQ (q8_1 量子化 + dp4a エミュレーション) に行き、mvq8 より遅い。nodp4a 専用の経路を作った |
| CUDA backend の graph_optimize で並べ替え | meta backend のデバイスグラフには呼ばれない。モデル側で `ggml_build_forward_expand` した |
| router (`ffn_gate_inp`、F32 256 行) と `ffn_gate_inp_shexp` (F32 1 行) をまとめる | router は `build_moe_ffn` (共通コード) の中で作られ、shexp gate と隣接させるには共通コードを変える必要がある。multi の F32 は 64 行までに限ったので router は対象外。router 自体は 1.47 ms/token (mirrored、2 MB/層) と大きく、別施策 (BF16 化や分割) の候補 |
| GLU を R=1 / 2 にする | e2e で差なし |
| Q6_K の down (k=512 スライス) の local ids 4 本/token | mvg の条件を満たさず汎用 MMVQ に行く層。4 本のために MMVQ 側を変える価値はない |

## 再現方法

```bash
# ビルド (F)
rsync -a --exclude '/build*' --exclude .git ./ t120h-m10:~/llama.cpp-m10-lr/
ssh t120h-m10
cd ~/llama.cpp-m10-lr && export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so
cmake --build build-nccl -j 32 --target llama-bench llama-perplexity llama-server test-backend-ops
# B49: a7a778276 を同じ手順でビルドし、build-nccl/bin を ~/lr/bin49 にコピー (abn.sh は LD_LIBRARY_PATH で切り替える)
# 注意: rsync は mtime を保つので、ビルド中にローカルで編集したファイルは再コンパイルされないことがある (touch してからビルド)

# プロファイル (起動数と時間)
mkdir -p ~/lr/scripts && cp <このディレクトリ>/*.sh <このディレクトリ>/*.py <このディレクトリ>/prompt_*.txt ~/lr/scripts/
cd ~/lr && scripts/prof.sh ~/llama.cpp-m10-lr/build-nccl/bin D && python3 -I scripts/ana.py prof/D.csv 0 mvq8s 16

# 最終の一式 (test-backend-ops -> A/B 6 組 -> KLD ub512 / ub1 -> MTP)
cd ~/lr && nohup scripts/run.sh > run_final.log 2>&1 & ~/v2/wdpid.sh $! 0,1,2,3,4,5,6,7,12 &
python3 -I scripts/abtab.py ~/lr/ab_final

# 単体カーネル時間 (GPU 12)
scripts/micro.sh fz; GGML_CUDA_DISABLE_FUSION=1 scripts/micro.sh nofz
```

## 環境

- サーバ: t120h-m10、GPU: Tesla M10 (cc 5.0) x 8 (0-7)、テストは GPU 12。driver 570.124.06、CUDA 12.8
- A: `~/llama.cpp-m10-shx/build-nccl` (m10-opt と同じコード)
- B49: `~/lr/bin49` (`a7a778276`)
- F: `~/llama.cpp-m10-lr/build-nccl` (`f005d5d24`)
- ビルド: `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON`
- モデル: `~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`、MTP は `~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf`
- 全計測に watchdog `~/v2/wdpid.sh` を付けた。全計測で最高 70 C、watchdog は一度も発火していない (`~/v2/ABORT` なし)。

## ファイル

- `prof.sh` / `ana.py`: nvprof トレースと 1 token あたりの集計。`data/prof/` に A / B1 (49 + 68 初版) / D (最終版と同じコード) の GPU 0 の集計 (A は GPU 7 も)
- `abn.sh` / `abtab.py`: 複数構成の llama-bench A/B と表。`ab.sh` は最初の 3 構成 A/B。`data/ab/` に jsonl (ab_n8 = 最初、ab_glur = GLU の R、ab_iso = 分離計測、ab_final = 最終)
- `tbo.sh`、`ppl.sh`、`mtp.sh`、`run.sh`、`micro.sh`、`prompt_*.txt` (spec-mtp から複製)
- `data/tbo/`、`data/ppl/`、`data/mtp/`、`data/micro/`: 各結果
