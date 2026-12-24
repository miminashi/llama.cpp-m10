# 69 router-mv: MoE router (ffn_gate_inp) の mat-vec を安くする

- 実施: 2026-12-24 21:40-23:30 JST、ブランチ `m10/router-mv` (base: m10-opt `d077814cb`)、コード commit `3358cd5a6`
- 結果 (N=8 `-sm tensor`、tg128、2 回の A/B 計 8 組):
  - **C = コード変更 + router を F16 にしたモデル: 40.76 -> 42.45 t/s (+4.1%)**、8 組すべてで A より速い
  - B = コード変更だけ (元のモデル): 41.40 t/s (+1.6%)
  - pp512 はコード変更 (graph の並べ替え) で +4.2% (363.5 -> 378.8、ab_iso の 4 組、ばらつき 0.3 以内)
- 品質: KLD (layer N=8 基準) は A / B / C で誤差内。ub512 40 chunks: 0.00269 / 0.00292 / 0.00266、ub1 (decode 経路) 10 chunks: 0.00226 / 0.00229 / 0.00228。router F16 は KLD を変えない (54 と同じ結論)
- 判定: **keep** (コード)。router F16 のモデル `~/models/requant/35B-A3B-UD-rf16.gguf` (と MTP 版) を本番に使うかはユーザ判断 (元の GGUF から router 40 本だけを F16 に変えたコピー、他のテンソルはバイト一致)

## 前提・目的

- 68 (launch-reduce) の nvprof で、router `ffn_gate_inp` (F32 256 x 2048、全 GPU にミラー) の mat-vec が GPU あたり 1.47 ms/token (約 6%) 残っていた。F32 で 2 MB/層 x 40 層を毎 token 読む。
- 候補: (1) router を半分のバイト (F16/BF16) で持ち fp32 で計算する、(2) router を GPU 間で分割する、(3) F32 mat-vec カーネル自体の帯域を上げる。
- 54 (router-f16) では v2ir (router F16) が tg で差なしだった。その理由も確かめる。

## コストの内訳 (nvprof、GPU 0、1 token あたり、N=8 tg)

`prof.sh` (nvprof --print-gpu-trace、llama-bench -n 32) と `ana.py`。値は 1 token あたり (40 層)。

| 構成 | router のカーネル | 1 本 | 40 本/token | shexp gate (1 行) |
|---|---|---:|---:|---:|
| A: m10-opt、F32 router | mmvf `mul_mat_vec_f<float>` 256 block x 256 thread | 38.3 us | 1531 us | 5.65 us x 40 = 226 us |
| A16: m10-opt、F16 router | mmvf `mul_mat_vec_f<half>` | 35.1 us | 1404 us | 247 us |
| B32: 新カーネル、F32 | `mvf<0,2,4>` 64 block x 64 thread | 34.1 us | 1364 us | 226 us |
| B16: 新カーネル、F16 | `mvf<1,2,4>` | 18.6 us | 746 us | 240 us |
| 最終 F32 (router + shexp gate を 1 起動) | `mvq8_multi` 65 block | 35.1 us | 1404 us | (込み) |
| 最終 F16 (同上) | `mvq8_multi` 65 block | 20.7 us | 828 us | (込み) |

- 帯域 (L2 が冷えた実モデル): 旧 F32 55 GB/s、新 F32 61 GB/s、新 F16 56 GB/s (1 MB を 18.6 us)。旧 mmvf の F16 は 30 GB/s で、F32 とほぼ同じ時間がかかる。**54 で F16 router が速くならなかったのはこのため** (mmvf は 1 スレッドが half2 = 4 バイトずつ読むので、読み込みの並列度がバイト数と一緒に半分になる)。
- router + shexp gate の合計: A 1757 us/token -> 最終 F16 828 us/token (-0.93 ms)。
- カーネル数/token: 1189 -> 1149 (router と shexp gate を 1 起動にした分)。allreduce は 80/token のまま。

### 単体 (test-backend-ops perf、GPU 12、`micro.sh`)

perf モードは同じ重みを繰り返し読むので、2 MB 以下の行列は L2 に一部が残り実モデルより速く出る。大きい行列の値が実際の帯域。

| 形状 | A (mmvf) F32 | 新 F32 | A (mmvf) F16 | 新 F16 | 新 BF16 |
|---|---:|---:|---:|---:|---:|
| 256 x 2048 | 30.1 us | 15.1 us | 29.8 us | 9.2 us | 9.3 us |
| 2048 x 2048 | 73.4 GB/s | 74.1 GB/s | 38.9 GB/s | 72.5 GB/s | 72.6 GB/s |
| 32000 x 2048 | 75.4 GB/s | 76.0 GB/s | 39.5 GB/s | 75.5 GB/s | 75.6 GB/s |

- 読み出しの上限は 76 GB/s (施策 22)。新カーネルは F32/F16/BF16 とも上限に達する。旧 mmvf は F32 では上限近いが F16/BF16 は約半分 (候補 3 の答え: F32 の帯域は大きい行列では足りていて、小さい router では固定費が効いていた)。
- ブロック形状 (warp 数 NW x 行数 R) を 9 通り sweep した (一時的な環境変数、コミットには残していない)。単体では (2,4) (4,4) (1,4) (2,8) がほぼ同じ、(8,1) は F32 で 3 倍遅い。実モデルの F16 router で (2,4) 18.6 us、(4,4) 19.7、(1,4) 18.9、(2,8) 20.3 us。mvq8 / multi と同じ (2,4) にした。

## 実装 (commit `3358cd5a6`)

1. `mmv-nodp4a.cuh`: 68 の `mvf32_body` を重みの型で template にした `mvf_body<WT, NW, R>` (WT 0 = F32、1 = F16、2 = BF16)。lane が 1 行から 16 バイト (F32 4 個、F16/BF16 8 個) を `__ldg` で読み、レジスタで fp32 に変換して fp32 で FMA する。F32 の演算順は mvf32_body と同じ (beta/alpha の multi はビット一致のまま)。単独起動用の `mvf` と `launch_f` を追加。
2. `mmvq.cu` `ggml_cuda_mul_mat_vec_f_nodp4a`: cc < 6.1 (NVIDIA) で、F32/F16/BF16 の重み x F32 の 1 列ベクトル (2D、k が 8 の倍数、16 バイト整列) を `mvf` に回す。`ggml_cuda_mul_mat` の MMVF 判定の前で呼ぶ。`GGML_CUDA_NO_MMV_F=1` で旧経路 (MMVF)。累算は常に fp32。
3. multi (`mvq8_multi`): float 行列の型を `wt[j]` で持ち、F16/BF16 と 65 行以上の F32 も同じ起動に入れられるようにした (`ggml_cuda_mul_mat_vec_q8_0_nodp4a_ok`)。従来の「64 行以下の F32」はそのまま。
4. `qwen35moe.cpp` `build_layer_ffn`: graph の順番を、router logits と shared expert gate (同じ入力) -> shared expert (gate/up/GLU/down、sigmoid gate を掛ける) -> routed experts (`build_moe_ffn` に `probs_in = logits`) -> ADD に変えた。式は同じ。
   - 最初は shexp gate を router の直前に置いただけにしたが、入力 `cur` の最後の使用者が ffn_up になり、GLU の出力が `cur` のメモリを再利用して gate/up/GLU の融合 (メモリ範囲チェック) が 40 層中 31 層で外れた (kernel +22/token)。
   - 次に shexp 全体を MoE の前に置いたが、sigmoid gate の MUL が down の直後にないと meta backend の「2 つの PARTIAL を 1 回の AllReduce にまとめる」条件 (`get_i_delayed`) に合わず、allreduce が 80 -> 120/token に増えた。
   - 最終形は MUL を down の直後に置き (PARTIAL 側に吸収される)、routed experts が `cur` を後で使うので GLU 融合も外れない。nvprof で allreduce 80/token、GLU 融合 40/40 層、multi 40/token を確認。
5. `test-backend-ops`: perf に 1 列 float MUL_MAT (256x2048、128x4096、2048x2048、32000x2048) を追加。MUL_MAT_SAME_INPUT に router + shexp gate の形 (F32/F16/BF16 の 256 行 + F32 1 行、1 行 + F32 255 行、128+64+3 行) を追加。

### モデル (router F16)

- `router_type.py` (gguf-py): GGUF をコピーし、`blk.N.ffn_gate_inp.weight` のうち F32 のものだけを F16 (または BF16) にする。他のテンソルとメタデータはそのまま (再量子化しない)。router の最大 |w| は 0.44 で F16 の範囲に十分収まる。
- `llama-quantize --tensor-type ffn_gate_inp=f16` (54 の m10/router-f16 パッチ) は他のテンソルも再量子化してしまうので、元の UD-Q4_K_XL を保ったまま router だけ変えるにはこちらが正しい。
- 作ったファイル: `~/models/requant/35B-A3B-UD-rf16.gguf` (22.32 GB、元より 42 MB 小さい)、`~/models/requant/35B-A3B-MTP-UD-rf16.gguf` (MTP 版、本体 40 層の router を F16。nextn 層 blk.40 の router は元から BF16 なのでそのまま)。

## A/B (llama-bench `-sm tensor -fa 1 -ngl 99 -p 512 -n 128 -r 3`、N=8、GPU 0-7)

各実行は使用 GPU が全部 65 C 以下になってから開始、組ごとに順序を回した (`abn.sh`)。A = `~/llama.cpp-m10-lr/build-nccl` (m10-opt)、B/C/R = `~/llama.cpp-m10-rmv/build-nccl`。

### 1 回目 (ab_final、4 組)

| tg128 | A | B | C |
|---|---:|---:|---:|
| r1 | 40.08 | 41.13 | 42.17 |
| r2 | 40.89 | 39.98 | 42.75 |
| r3 | 41.02 | 41.74 | 42.49 |
| r4 | 40.92 | 41.77 | 42.66 |
| 平均 | 40.73 +- 0.44 | 41.16 +- 0.84 (+1.06%) | **42.52 +- 0.26 (+4.39%)** |

pp512: A 352.6 (r1 の 323 が外れ値、r2-r4 は 362.4)、B 373.2、C 375.3。

### 2 回目 (ab_iso、4 組、切り分け込み)

R = B と同じ build で `GGML_CUDA_NO_MMV_F=1` (graph の並べ替えだけ、router は旧 MMVF)、D = A の build で F16 router のモデル (モデルだけ変更 = 54 の再現)。

| | A | R (並べ替えのみ) | D (F16 モデルのみ) | B (コード) | C (コード + F16) |
|---|---:|---:|---:|---:|---:|
| tg128 t/s | 40.79 +- 0.30 | 41.15 +- 0.33 | 41.46 +- 0.34 | 41.63 +- 0.43 | **42.38 +- 0.30** |
| vs A | | +0.90% | +1.64% | +2.06% | **+3.89%** |
| ms/token | 24.52 | 24.30 | 24.12 | 24.02 | 23.60 |
| pp512 t/s | 363.47 | 378.65 | 362.52 | 378.77 | 377.72 |
| vs A | | +4.18% | -0.26% | +4.21% | +3.92% |

- 組ごとの tg (r1-r4): A 40.94/41.14/40.53/40.54、C 42.73/42.52/42.14/42.12。2 回の A/B の 8 組すべてで C > A。
- C - A = 0.92 ms/token。nvprof の router + shexp gate の短縮 (0.93 ms) と合う。
- B (コード、F32 のまま) は +1-2%: 新 F32 カーネルの短縮は 1 本 4 us (0.17 ms/token) だけで、残りは shexp gate を同じ起動に入れた分 (約 0.2 ms) と並べ替え。
- D (F16 モデルを旧 MMVF で) の +1.6% は nvprof (0.13 ms = 0.5%) より大きく、ノイズ (組あたり +-0.4 t/s) の範囲と見る。
- **pp512 +4.2% は並べ替え (R) から来ている** (R と B が同じ、D は A と同じ)。prefill で shared expert を routed experts の前に計算する順番の効果。どのカーネルが縮んだかは未調査。

## 正しさ

### test-backend-ops (GPU 12)

| op | A ok / fail | B ok / fail |
|---|---:|---:|
| MUL_MAT `type_a=(f32\|f16\|bf16)` | 988 / 0 | 988 / 0 |
| MUL_MAT_SAME_INPUT | 13 / 0 | 22 / 0 |
| MUL_MAT_FUSION | 2029 / 0 | 2029 / 0 |
| MUL_MAT (全体) | 508 OK で既知の assert (abort) | 同じ場所で同じ |

- MUL_MAT 全体の abort は A も同じ (61 の記録と同じ既知の assert)。float の型に絞った実行は全件 OK。その中に n=1 のケースが 512 件ある (新カーネルの経路)。
- B の MUL_MAT_SAME_INPUT の 9 件増は追加したケース。nvprof で F16/BF16 のケースが `mvq8_multi` 1 起動で動くことを確認した。

### llama-perplexity (wikitext-2 test、`-c 512`、8 GPU tensor、KLD 基準は `-sm layer` N=8 の `~/sn/layer.kld`)

| | PPL | Mean KLD | 99% KLD | Same top p |
|---|---:|---:|---:|---:|
| A ub512 40 chunks | 5.8364 | 0.002692 +- 0.000140 | 0.0293 | 98.38% |
| B ub512 40 chunks | 5.8327 | 0.002924 +- 0.000283 | 0.0297 | 98.26% |
| C ub512 40 chunks | 5.8344 | 0.002664 +- 0.000136 | 0.0282 | 98.04% |
| A ub1 10 chunks | 7.0880 | 0.002257 +- 0.000142 | 0.0246 | 98.28% |
| B ub1 10 chunks | 7.0829 | 0.002291 +- 0.000141 | 0.0267 | 98.24% |
| C ub1 10 chunks | 7.0854 | 0.002282 +- 0.000140 | 0.0247 | 98.28% |

- ub1 が decode 経路 (新カーネルと multi を通る)。ub512 は router が n=512 なので新カーネルは通らない (F16 重みと並べ替えの影響だけ)。
- すべて誤差の範囲。router F16 で KLD は変わらない。
- ub512 で B が A とビット一致しないのは並べ替えのため: 10 chunks で A 7.081490 (68 の A と同じ値)、B と R (`GGML_CUDA_NO_MMV_F=1`) は 7.080643 で全 chunk 一致 (KLD 0.00308 -> 0.00275)。足し順の変化による丸め差。

### MTP (llama-server `--spec-type draft-mtp --spec-draft-n-max 2`、temperature 0、max_tokens 256、1 回ずつ)

| | code t/s (drafted/accepted) | prose | tool | 出力 md5 |
|---|---:|---:|---:|---|
| A (MTP 元モデル) | 45.55 (190/160) | 40.31 (226/141) | 43.54 (36/30) | da7bfdd0 / 19388739 / 139b6776 |
| B (MTP 元モデル) | 45.25 (190/160) | 40.34 (226/141) | 43.66 (36/30) | A と同じ |
| C (MTP rf16) | 44.19 (198/156) | 38.44 (235/136) | 45.53 (38/32) | 93bc3283 / 7b69f59d / b5e4ee5c |

- B は A と同じ出力・同じ受理数。C は router の重みが変わるので greedy の出力が途中から変わる。draft-mtp は動き、受理率は code 79% (A 84%)、prose 58% (62%)、tool 84% (83%)。文章が違うので、この 1 回では速度・受理率は比べられない。

## やめたこと・やらなかったこと

| 案 | 理由 |
|---|---|
| router を GPU 間で分割 (各 GPU 32 行 + gather) | meta backend に gather はなく、PARTIAL を 0 埋めして allreduce するしかない。N=8 の flat allreduce は 1 回 25-40 us (flat-allreduce の計測) で、40 回/token 足すと 1.0-1.6 ms/token。F16 化後の router + shexp gate は 0.83 ms/token なので、分割しても得にならない |
| BF16 の router モデル | 速度は F16 と同じ (単体 9.3 us vs 9.2 us)、精度は F16 の方が上 (仮数 10 bit vs 7 bit、値域 0.44 以下なので F16 で十分)。カーネルは BF16 にも対応 |
| Q8_0 の router | 1.06 B/重みで F16 の約半分になり、残り約 0.75 ms/token のうち 0.3-0.4 ms は縮む見込みだが、量子化で router の精度が落ちる (expert 選択が変わる)。F16 で KLD 不変を確認したところで止めた。未計測 |
| `llama-quantize --tensor-type ffn_gate_inp=f16` で作る | 他のテンソルも再量子化される (UD-Q4_K_XL の値が変わる)。gguf-py でのコピーにした |
| mvf を n=2-3 (MTP verify) に広げる | 今回は n=1 だけ。verify の router は旧 MMVF のまま |

## 再現方法

```bash
# ビルド
rsync -a --exclude '/build*' --exclude .git ./ t120h-m10:~/llama.cpp-m10-rmv/
ssh t120h-m10
cd ~/llama.cpp-m10-rmv && export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-nccl -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/home/llm/nccl/build/include -DNCCL_LIBRARY=/home/llm/nccl/build/lib/libnccl.so
cmake --build build-nccl -j 32 --target llama-bench llama-perplexity llama-server test-backend-ops

# router F16 のモデル (numpy のある python を使う)
mkdir -p ~/rmv/scripts && cp <このディレクトリ>/* ~/rmv/scripts/
PYTHONPATH=~/llama.cpp-m10-rmv/gguf-py ~/pytorch_build_env/bin/python3 ~/rmv/scripts/router_type.py \
  ~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf ~/models/requant/35B-A3B-UD-rf16.gguf f16

# 単体 (GPU 12)
cd ~/rmv && GGML_CUDA_NO_MMV_F=1 scripts/micro.sh A && scripts/micro.sh B
# nvprof (GPU 0-7)
scripts/prof.sh ~/llama.cpp-m10-rmv/build-nccl/bin E32 && python3 -I scripts/ana.py prof/E32.csv 0 k_get_rows 16
# test-backend-ops
scripts/tbo.sh
# A/B + KLD (ub512 40) -> 切り分け A/B -> KLD ub1 + MTP -> ub512 10 chunks の切り分け (各スクリプトは前の PID の終了を待つ)
nohup scripts/run.sh > run.log 2>&1 & ~/v2/wdpid.sh $! 0,1,2,3,4,5,6,7 &
scripts/run2.sh <run.sh の PID>; scripts/run3.sh <run2.sh の PID>; scripts/run4.sh <run3.sh の PID>
python3 -I scripts/abtab.py ~/rmv/ab_final; python3 -I scripts/abtab.py ~/rmv/ab_iso
```

注: ana.py の marker `k_get_rows` は 1 token に 2 回出るので、ana.py の出力 ("tokens 16") は 8 token 分。上の表は 2 倍して 1 token あたりにした値。

## 環境

- サーバ: t120h-m10、GPU: Tesla M10 (cc 5.0) x 8 (0-7)、テストと単体は GPU 12。driver 570.124.06、CUDA 12.8、iLO MaximumCooling
- A: `~/llama.cpp-m10-lr/build-nccl` (m10-opt と同じコード)、B/C/R: `~/llama.cpp-m10-rmv/build-nccl` (`3358cd5a6`)
- ビルド: `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON`
- 環境変数: `GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL NCCL_DEBUG=ERROR`
- モデル: `~/models/bench/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`、`~/models/requant/35B-A3B-UD-rf16.gguf`、MTP は `~/models/bench/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf` と `~/models/requant/35B-A3B-MTP-UD-rf16.gguf`
- 全計測に watchdog `~/v2/wdpid.sh` を付けた。最高 81 C (KLD と llama-server の連続負荷中)、A/B 中は最高 71 C。watchdog は発火していない (`~/v2/ABORT` なし)

## ファイル

- `router_type.py`: router だけ F16/BF16 にした GGUF のコピー
- `micro.sh`: test-backend-ops perf の float 1 列 MUL_MAT を GB/s で表示
- `prof.sh` / `ana.py`: nvprof トレースと集計
- `tbo.sh`: test-backend-ops (A と B)
- `abn.sh` / `abtab.py` / `run.sh` / `run2.sh`: A/B と表
- `kld.sh` / `run3.sh` / `run4.sh` / `mtp.sh` / `prompt_*.txt`: PPL/KLD と MTP
- `data/`: ab_final、ab_iso (jsonl)、kld (ub512 40)、kld1 (ub1 10)、kld512c10 (ub512 10、切り分け)、micro、mtp、tbo、prof (ana.py の集計。A32/B32/A16/B16 = 単独カーネル、C32/C16 = 最初の並べ替え (GLU 融合が外れた版)、E32 = 最終、B16c* = ブロック形状の sweep)
