# tp-mmid-nosync: -sm tensor の pp で MUL_MAT_ID のホスト同期が GPU を直列化する問題

- 日時: 2026-12-20 21:30 - 2026-12-21 00:05 (JST)、PAUSE で中断、2026-12-21 11:16-11:30 に ab2 を実施
- サーバ: t120h-m10、GPU 0-7 のみ (8-15 は別エージェント)
- ビルド: branch m10/tp-mmid-nosync (m10-opt efda80865 から、コードは m10-opt 718f7117e と同一)、`-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON` (NCCL 2.32.7 sm_50)、CUDA 12.8
- 環境: `GGML_CUDA_ALLREDUCE=nccl NCCL_PROTO=LL NCCL_DEBUG=ERROR`
- モデル: Qwen3.6-35B-A3B-UD-Q4_K_XL、Qwen3-8B-Q4_K_M
- サーバ上のディレクトリ: new = ~/llama.cpp-m10-t、base = ~/m10-ab-base-t (m10-opt)
- 参照: [tp-issue-threads](../tp-issue-threads/summary.md) (施策 27)

## 何が止めているか

- cc 5.0 では Q4_K / Q5_K の MUL_MAT_ID バッチ (ub 512) は MMQ も MMF も使えず、ソート経路 (ggml-cuda.cu ggml_cuda_mul_mat_id の後半) に落ちる。ここで ids を `cudaMemcpyAsync` D2H + `cudaStreamSynchronize` し、ホストで expert ごとの行数を数えてから expert ごとに ggml_cuda_mul_mat を呼ぶ (行数がホストに要る)
- meta backend (ggml_backend_meta_graph_compute) は subgraph i を GPU 0..N-1 に順に発行する。GPU j の MUL_MAT_ID の同期はその GPU のそれまでの仕事の完了を待つので、ホストは GPU j を待っている間 GPU j+1 以降に何も発行できない。1 層の MoE (gate, up, down の 3 回) ごとに GPU が順番に動く
- 根拠: 施策 27 (スレッド化) で N=4 pp +26%。今回の順序変更だけで N=4 / N=8 とも pp +37-40%、tg 不変 (下表)

## 設計 (案 b)

- ggml-backend.h: proc address 用の型 `ggml_backend_node_needs_sync_t` (node の計算でホストがストリームの完了を待つなら true)
- ggml-cuda: `ggml_backend_node_needs_sync` = MUL_MAT_ID で `ggml_cuda_mul_mat_id_needs_sync` が true (CUDA graph 無効化と同じ判定)
- ggml-backend-meta: subgraph を作り直すとき、backend ごとに同期ノードの位置を記録 (先頭ノードは除く)。発行時は同期ノードの前で区切り、区間 k を全 GPU に発行してから区間 k+1 へ進む (ggml_graph_view)。同期ノードが無い subgraph (tg など) は従来どおり cgraph_main をそのまま発行するので、tg の発行回数と CUDA graph は変わらない
- 案 a (デバイス側で行の対応を作る) は、expert ごとの行数がホストに無いと既存の per-expert 経路が使えず、施策 18 の作り直しになるので見送り
- 追加 (別 commit): ソート経路のホスト側の対応づけを O(n_expert x n_tokens x n_used) のループから counting sort (O(n_tokens x n_used)) に。並び順は同じ

## 正しさ

- test-backend-ops -o MUL_MAT_ID (GPU2): meta のみ / meta+sort とも 1520 OK、FAIL 0 (ppl1/, ppl2/ の tbo_mmid_summary.txt)
- wikitext-2 test -c 512 --chunks 20、35B-A3B:
  - tensor N=4: base 6.6371、meta 6.6371、meta+sort 6.6371 (完全一致)
  - layer N=4: base 6.6353、meta+sort 6.6353 (完全一致)
- perplexity の 1 pass 時間 (参考、1 回): tensor N=4 base -、meta 15.73 s、meta+sort 14.71 s。layer N=4 base 30.03 s、meta+sort 23.02 s (counting sort の効果と思われる、未確認)

## A/B (ab1: base = m10-opt vs new = meta のみ、commit bfa791263)

llama-bench -ngl 99 -fa 1 -r 3、交互 2 ラウンド (r1: base -> new、r2: new -> base)、各実行の前に GPU 0-7 の最高温度 <= 65 C を待つ。90 C 超えなし。

| config | test | base r1 | base r2 | new r1 | new r2 | new/base |
|---|---|---|---|---|---|---|
| tensor N=4 (GPU 0-3) | pp512 | 109.43 | 113.88 | 152.38 | 157.51 | +38.8% |
| tensor N=4 | tg128 | 27.64 | 27.96 | 27.72 | 28.01 | +0.2% |
| tensor N=8 (GPU 0-7) | pp512 | 115.24 | 118.90 | 160.72 | 166.03 | +39.6% |
| tensor N=8 | tg128 | 31.02 | 31.58 | 31.43 | 31.70 | +0.9% |
| tensor N=4 -ub 2048 | pp2048 | 140.86 | 141.22 | 193.96 | 193.08 | +37.2% |
| layer N=4 | pp512 | 98.15 | 100.34 | 98.55 | 100.62 | +0.3% |
| layer N=4 | tg128 | 16.84 | 16.90 | 16.87 | 16.92 | +0.1% |
| 1 GPU 8B (GPU2) | pp512 | 67.40 | 66.93 | 66.49 | 67.82 | -0.0% |
| 1 GPU 8B | tg128 | 9.78 | 9.67 | 9.70 | 9.77 | +0.1% |

施策 27 (スレッド) は N=4 pp +26% / N=8 pp +0% / tg -3-5% だった。今回は N=8 でも効き、tg は落ちない。

## A/B (ab2: base = m10-opt vs new = meta+sort、commit 8ba49090e)

2026-12-21 11:16-11:30 (JST)、サーバ再起動後。条件は ab1 と同じ。90 C 超えなし。

| config | test | base r1 | base r2 | new r1 | new r2 | new/base |
|---|---|---|---|---|---|---|
| tensor N=4 | pp512 | 112.48 | 112.81 | 170.38 | 170.59 | +51.4% |
| tensor N=4 | tg128 | 27.89 | 27.92 | 28.03 | 27.98 | +0.4% |
| tensor N=8 | pp512 | 118.96 | 117.91 | 181.92 | 181.27 | +53.3% |
| tensor N=8 | tg128 | 31.64 | 31.49 | 31.54 | 31.41 | -0.3% |
| layer N=4 | pp512 | 100.73 | 100.06 | 104.46 | 103.66 | +3.6% |
| layer N=4 | tg128 | 16.96 | 16.88 | 16.90 | 16.93 | -0.1% |

counting sort だけの効果: layer N=4 pp512 +3.6% (meta は layer に効かない)。tensor pp512 は meta のみ (ab1 平均 N=4 154.9、N=8 163.4) から meta+sort で 170.5 / 181.6 (+10% / +11%、ラウンドをまたいだ比較)。

## tg の cudaStreamSynchronize 16 回 / GPU / token の出どころ (案 c)

gdb で cudaStreamSynchronize の呼び出し元を数えた (tensor N=8、llama-bench -p 0 -n 24 と -n 8 の差 = 16 token、syncs1/callers_n24_minus_n8.txt)。MUL_MAT_ID とは無関係で、すべて ggml_backend_sched の入力コピー:

| 呼び出し元 | 16 token x 8 GPU の回数 | / GPU / token |
|---|---|---|
| ggml_backend_meta_synchronize <- ggml_backend_sched_copy_input | 1152 | 9 |
| ggml_backend_meta_buffer_set_tensor (同期 set) <- ggml_backend_sched_copy_input | 768 | 6 |
| ggml_backend_meta_synchronize <- ggml_backend_sched_synchronize | 128 | 1 |

ggml-backend.cpp の sched は meta backend に `fast_async_host_input` を使わない (`!ggml_backend_is_meta(...)`、upstream #30685)。そのため入力 (GGML_TENSOR_FLAG_INPUT) 1 つごとに全 GPU の同期 + GPU ごとの同期コピーになる。meta で set_tensor_async を使えるようにすれば 1 token あたり N x 15 回の同期を減らせる (新しい施策の候補)。

## 判定

keep (両 commit)。狙いの tensor pp512 は N=4 +51.4% / N=8 +53.3% (base 比)、tg と layer / 1 GPU に -3% を超える悪化なし、PPL 一致、test-backend-ops OK。counting sort 単独でも layer pp512 +3.6%、tensor pp +10% 前後。

## 再現

```bash
# server: ~/llama.cpp-m10-t (new)、~/m10-ab-base-t (base)。スクリプトはこのディレクトリ (サーバでは ~/llama.cpp-m10-t/tmmid)
DIRS="$HOME/llama.cpp-m10-t $HOME/m10-ab-base-t" bash build.sh
bash ab.sh ~/llama.cpp-m10-t/tmmid/ab1                 # A/B 2 ラウンド (t4 t8 l4 g1 t4p2k)
bash ppl.sh ~/llama.cpp-m10-t/tmmid/ppl1               # perplexity base/new + test-backend-ops
bash syncs.sh ~/llama.cpp-m10-t/tmmid/syncs1           # gdb で cudaStreamSynchronize の呼び出し元
python3 parse_syncs.py syncs1/gdb_n8.txt syncs1/gdb_n24.txt
python3 summarize_ab.py ab1
bash run2.sh                                           # meta+sort: tbo、perplexity、ab2
```
