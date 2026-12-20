# tp-issue-threads: -sm tensor の GPU ごと発行スレッド

- 日時: 2026-12-20 (JST)
- サーバ: t120h-m10、GPU 0-7 のみ使用 (8-15 は別エージェント)
- ビルド: branch m10/tp-issue-threads (m10-opt 1b0ad0517 から)、`-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON` (NCCL 2.32.7 sm_50)
- 環境: `GGML_CUDA_ALLREDUCE=nccl NCCL_PROTO=LL NCCL_DEBUG=ERROR`、A/B は 1 バイナリで `GGML_META_ISSUE_THREADS=0/1`

## 実装

- ggml-cuda: `ggml_backend_comm_allreduce_tensor_one` (1 rank 分の NCCL allreduce、group なし)。f32 / bf16 の閾値は既存と共通の関数に
- ggml-backend-meta: comm が上を持つとき、backend ごとに常駐スレッド (rank 0 は呼び出しスレッド) で「compute_async(i) -> allreduce(i)」を回す。allreduce ごとに全スレッドのバリア
- バリアが要る理由: 無いとハングする (gdb, logs/hang2_gdb.txt)。あるスレッドが同期コピー (mul_mat_id の cudaMemcpyAsync) で自 GPU の完了待ち -> その GPU の NCCL カーネルは他 rank 待ち -> 他 rank のスレッドは cudaGraphInstantiate でドライバのロック待ち、で循環
- 併せて ggml_cuda_kernel_can_use_pdl の cache_mutex を cudaFuncGetAttributes の間は離した (最初のハングはこの mutex 経由だった)

## 結果

正しさ (wikitext-2 test, -c 512 --chunks 20, 35B-A3B): N=4 on/off とも PPL 6.6371、N=8 on/off とも 6.6320 (完全一致)。修正後の連続 8 回の llama-bench でハングなし。

llama-bench 35B-A3B (Qwen3.6-35B-A3B-UD-Q4_K_XL) / 8B (Qwen3-8B-Q4_K_M)、-fa 1 -sm tensor -p 512 -n 128 -r 3、交互 2 ラウンド:

| 構成 | 指標 | off r1 | off r2 | on r1 | on r2 | on/off (平均) |
|---|---|---|---|---|---|---|
| N=4 35B | pp512 | 112.82 | 110.83 | 141.52 | 140.71 | +26.2% |
| N=4 35B | tg128 | 27.80 | 27.83 | 25.22 | 27.68 | -4.7% |
| N=8 35B | pp512 | 117.54 | 116.87 | 116.61 | 118.32 | +0.2% |
| N=8 35B | tg128 | 31.29 | 31.25 | 30.88 | 29.81 | -3.0% |
| N=4 8B | pp512 | 210.19 | 209.88 | 208.87 | 206.15 | -1.1% |
| N=4 8B | tg128 | 27.57 | 27.52 | 26.89 | 26.00 | -4.0% |

on の tg は +-1-3 のばらつきが大きい。

nsys (tg64、logs/nsys.out): スレッドに分けても CUDA API 1 回の時間が伸びる。N=8 で cudaGraphLaunch 14.2 -> 40.1 us、cudaEventRecord 3.0 -> 6.7 us、cudaGraphInstantiate 236 -> 1817 us。ドライバ内のプロセス共通ロックで直列化されていて、発行は並列にならない (各ワーカ 12-13 ms/token、メイン 32 ms/token)。

ほか (off でも見える): cudaGraphInstantiate が毎トークン 2.5 回 / GPU (N=8 で 4.8 ms/token)、cudaStreamSynchronize が 16 回 / GPU / token。CUDA graph が毎トークン作り直されている部分があり、次の候補になる。

## 判定

revert。狙いの tg (N>4) が上がらず、tg は全構成で -3-5%。N=4 の pp512 だけ +26% (mul_mat_id の同期コピーで 1 スレッドが全 GPU の発行を止めていたのが解ける) だが、N=8 では効かない。既定は off にするか、ブランチのまま残す。

## 再現

```bash
# server: ~/llama.cpp-m10-t (rsync 済み)、スクリプトはこのディレクトリ
bash ppl.sh    # perplexity on/off
bash ab.sh     # A/B 2 ラウンド
bash nsys.sh   # nsys on/off
```
