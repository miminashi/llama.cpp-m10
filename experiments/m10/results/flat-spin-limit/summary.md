# 57 の追加確認: flat AllReduce の待ち上限を発火させる

- 実施: 2026-12-25 JST 夕方 (soak・ladder・最終 MTP の後)
- 目的: flat AllReduce は相手 GPU の到着を volatile spin で待つ。相手が来ないとき (GPU の故障やハング) に、ハングせずにプロセスが止まることを確かめる
- 方法: m10-opt `6bdc6817c` の `ggml/src/ggml-cuda/allreduce.cu` で `GGML_CUDA_AR_FLAT_MAX_POLLS` を `1 << 24` から `1 << 10` に下げたビルド (`~/llama.cpp-m10-spin/build-nccl`) を作った。普通の実行でも、最初に遅れた GPU を待つところで上限を超える。tensor N=8 (GPU 0-7) で `llama-bench -n 32` を流し、その直後に最終ビルドで普通の tg128 を流した
- スクリプト: [run.sh](run.sh)、出力 [out/](out/)

## 結果

- 上限を超えて 13 秒で終了 (rc 134 = SIGABRT)。メッセージは `allreduce.cu:1117: flat AllReduce: GPU 0 waited too long for the other GPUs, a device failed or hangs` (GGML_ABORT)。ハングはなかった
- 終了直後、16 GPU すべてでメモリ使用量は 0 MiB に戻り、残ったプロセスはない
- 続けて最終ビルドで普通に流した tg128 N=8 は 40.65 ± 2.33 t/s (rc 0)。GPU は異常な状態のまま残らない
- 異常経路は設計どおりに動く: 1 つの GPU が上限を超えると host_err を立て、ほかの GPU の待ちも抜け、ホストは次の AllReduce の呼び出しで abort する
