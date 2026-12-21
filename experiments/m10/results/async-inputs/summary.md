# async-inputs: -sm tensor で meta backend の入力を非同期にアップロード

- 日時: 2026-12-21 11:40 - 12:55 (JST)
- サーバ: t120h-m10、GPU 0-7 のみ
- ビルド: branch m10/async-inputs (m10-opt ebb0c1255 から、commit 632584fdc)、ビルドオプションは tp-mmid-nosync と同じ (NCCL 2.32.7 sm_50、CUDA 12.8)
- 環境: `GGML_CUDA_ALLREDUCE=nccl NCCL_PROTO=LL NCCL_DEBUG=ERROR`
- base = m10-opt ebb0c1255 (~/m10-ab-base-t)、new = 632584fdc (~/llama.cpp-m10-t)
- 参照: [tp-mmid-nosync](../tp-mmid-nosync/summary.md) (同期の出どころ)

## 変更

- ggml-backend.cpp: sched の `fast_async_host_input` から `!ggml_backend_is_meta` の除外を外す
- ggml-backend-meta: device caps の `fast_async_host_input` を下の device の AND に。`set_tensor_async` は offset 0、連続、1 segment、PARTIAL 以外なら GPU ごとの async set、それ以外は meta の synchronize のあと同期 set に落とす (前の graph が読み終わる前に別ストリームで書かないため)
- ホスト側のデータの寿命: sched は fast path を使ったとき入力のコピーのあと split backend を 1 回 synchronize する (host_read_pending)。pageable メモリからの cudaMemcpyAsync は staging に写した時点で戻る

## 正しさ

- PPL (wikitext-2 test、-c 512 --chunks 20、tensor): N=4 6.6371、N=8 6.6320 (前回と完全一致)
- 変更は meta backend と sched の meta 経路だけなので test-backend-ops (単一 GPU) は対象外

## 同期の回数 (tensor N=8、gdb、-n 24 と -n 8 の差 = 16 token、syncs_new/callers.txt)

| 呼び出し元 | base / GPU / token | new / GPU / token |
|---|---|---|
| meta_synchronize <- sched_copy_input | 9 | 2 |
| 同期 meta set_tensor <- sched_copy_input | 6 | 0 |
| meta_synchronize <- sched_graph_compute_async | 0 | 1 |
| meta_synchronize <- sched_synchronize | 1 | 1 |
| 合計 | 16 | 4 |

## A/B (llama-bench -ngl 99 -fa 1 -r 3、交互、各実行の前に <= 65 C、90 C 超えなし)

ab/ (2 ラウンド):

| config | test | base r1 | base r2 | new r1 | new r2 | new/base |
|---|---|---|---|---|---|---|
| tensor N=4 | pp512 | 166.40 | 152.23 | 166.21 | 165.53 | +4.1% |
| tensor N=4 | tg128 | 27.74 | 24.60 | 27.72 | 27.34 | +5.2% |
| tensor N=8 | pp512 | 181.39 | 174.15 | 178.44 | 178.97 | +0.5% |
| tensor N=8 | tg128 | 31.65 | 30.99 | 31.92 | 30.16 | -0.9% |
| layer N=4 | pp512 | 102.28 | 103.40 | 102.17 | 103.94 | +0.2% |
| layer N=4 | tg128 | 16.84 | 16.87 | 16.86 | 16.90 | +0.1% |
| 8B 1 GPU | pp512 | 67.28 | 67.34 | 66.54 | 67.88 | -0.1% |
| 8B 1 GPU | tg128 | 9.78 | 9.75 | 9.69 | 9.81 | -0.1% |

tensor N=4 の base r2 (152.2 / 24.6) は外れ値 (base の他の回は 166-170 / 27.7-27.9)。確認のため tensor だけ 3 ラウンド目 (ab_r3/、base -> new):

| config | test | base | new | new/base |
|---|---|---|---|---|
| tensor N=4 | pp512 | 169.92 | 170.28 | +0.2% |
| tensor N=4 | tg128 | 27.94 | 28.08 | +0.5% |
| tensor N=8 | pp512 | 181.61 | 181.94 | +0.2% |
| tensor N=8 | tg128 | 31.52 | 31.76 | +0.8% |

外れ値を除くと tg128 の差は N=4 0.0% / +0.5%、N=8 +0.8% / -2.7% / +0.8% で、+3% に届かない。

## 判定

revert。同期は 16 -> 4 回 / GPU / token に減ったが、tg は変わらない。消えた同期はトークンの始めで GPU が空いているときのもので、1 回あたり数 us しかかからない。N=8 tg の 1 token 約 32 ms の大半は graph 起動と event record など (施策 25、37) のままと考えられる。

## 再現

```bash
# server: ~/llama.cpp-m10-t/ainp (このディレクトリのスクリプト)
DIRS="$HOME/llama.cpp-m10-t $HOME/m10-ab-base-t" bash build.sh
bash run.sh                                             # PPL N=4/8、gdb の同期回数、A/B (t4 t8 l4 g1)
ROUNDS=1 bash ab.sh ~/llama.cpp-m10-t/ainp/ab_r3 t4 t8  # 3 ラウンド目
python3 summarize_ab.py ab
```
