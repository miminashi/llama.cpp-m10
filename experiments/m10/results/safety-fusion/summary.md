# safety-fusion: expert split の安全修正 (A) と cc 5.x の MMVQ fusion (row 6, B)、N=6 PPL (C)

- 日時: 2026-12-21 16:30 - 20:13 (JST)。サーバ電源断 2 回で中断あり。GPU 9 障害の影響を受けた 07:45 UTC 以降の run 1 件 (`check/ppl_n4_ub1_fus0_invalid_gpu9.log`) は捨てて取り直した
- サーバ: t120h-m10、GPU 0-7 (N=4 は GPU 2,3,6,7: GPU 4/5 が ub1 PPL で 91 C に達したため)
- コード: branch m10/safety-fusion。A = 038ca3c8a、B = 659d195e2 (0674450f1 で revert)。base は m10-opt cd07235f8
- ビルド: `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON -DLLAMA_BUILD_TESTS=ON`、CUDA 12.8
- モデル: Qwen3.6-35B-A3B-UD-Q4_K_XL。全 run で `GGML_CUDA_ALLREDUCE=flat NCCL_PROTO=LL LLAMA_SPLIT_EXPERTS=1`、CUDA graphs 有効 (kernel 数だけ graphs 無効)

## A: 安全修正 (keep)

- mmvf の id < 0: 既に安全 (upstream d27064223)。`channel_x >= 0` の時だけ重みを読み、fusion 経路は 0 を書く。nodp4a `mv_ids` も id < 0 で 0 行。コード変更なし、下の test で確認
- CPU: MUL_MAT_ID が expert split の op_params (14/15) で local id に変換する (`ggml_mul_mat_id_local_id`)。extra buffer の重みでは supports_op が false。これで CPU が test の参照になる
- meta backend: split 付き MUL_MAT_ID の device が CUDA/ROCm/MUSA/CPU 以外なら GGML_ABORT
- fusion.cu: gate と up の split/offset が違うと fusion しない
- flat allreduce: spin を 1024 poll ごとにホストのエラー語で確認。2^24 poll で自 rank を書いて抜ける。他の GPU もそれを見て抜け、次の呼び出しでホストが abort。故障注入では試していない
- test-backend-ops (GPU 6、CPU 参照): `test_mul_mat_id_expert_split` (F32/F16/BF16/Q4_0/Q4_K/Q5_K/Q8_0、n=1..129、offset 0/3/8) と `test_mul_mat_fusion_expert_split` (n=1..33、offset 5) を追加
  - MUL_MAT_ID 1588/1588 OK (split 70 件)、MUL_MAT_FUSION 2025/2025 OK (split 70 件、fusion env 0/1 とも)、MUL_MAT_ID_FUSION OK

## B: GGML_CUDA_MMVQ_FUSION_PRE_VOLTA=1 (revert)

nodp4a が取る K-quant 1 token の積は fusion から除外した (Q4_K/Q5_K の MUL_MAT_ID、Q4_K/Q5_K/Q6_K の MUL_MAT)。同じバイナリで env 0 (base) と 1 (new) を交互に 2 ラウンド、各 -r 3。

| config | test | base r1 | base r2 | new r1 | new r2 | new/base |
|---|---|---|---|---|---|---|
| N=4 | pp512 | 281.63 | 281.36 | 282.01 | 281.90 | +0.2% |
| N=4 | tg128 | 31.63 | 31.66 | 31.23 | 31.28 | -1.2% |
| N=8 | pp512 | 336.49 | 336.68 | 336.69 | 336.35 | -0.0% |
| N=8 | tg128 | 34.91 | 34.92 | 34.80 | 34.62 | -0.6% |
| N=4 | pp2 / pp4 / pp8 | 35.1 / 71.1 / 79.2 | 35.1 / 70.1 / 79.0 | 35.1 / 60.4 / 58.4 | 35.8 / 60.1 / 58.3 | +1.0 / -14.7 / -26.3% |
| N=8 | pp2 / pp4 / pp8 | 36.9 / 63.7 / 78.1 | 36.3 / 62.6 / 78.2 | 35.6 / 52.8 / 63.5 | 36.1 / 55.5 / 63.0 | -2.2 / -14.2 / -19.1% |

- 1 token・1 GPU あたりの kernel 数 (N=4、nvprof、(n40 - n8) / 32): 1694 -> 1574 (-120、-7.1%)。shexp (Q8_0) の gate/up/GLU が 1 kernel になり (40 層 x 3 -> 1)、quantize_q8_1 も 40 減る
- kernel は減っても、fused MMVQ が Maxwell では 3 kernel より遅い。tg は -0.6 / -1.2%。数 token では Q4_K の MUL_MAT_ID が fused MMVQ に移り、-14 から -26% と大きく遅くなる
- PPL (N=4、10 chunks) は fusion 0/1 で同じ: ub1 7.0711 / 7.0711、ub8 7.0943 / 7.0943
- 判定: revert。cc 5.x で fusion を切っている upstream の条件は正しい
- 気付いた点: `mmid_local_ids_kernel` が 1 token・1 GPU あたり 120 回走る (層ごとに gate/up/down で 3 回)。層ごとに 1 回へまとめれば 80 kernel 減らせる

## C: N=6 PPL (GPU 2-7、非 2 冪の expert 分割 256 = 43x4 + 42x2)

| ub | chunks | es0 | es1 |
|---|---|---|---|
| 512 | 20 | 6.6347 | 6.6331 |
| 8 | 10 | 7.0711 | 7.0975 |

ノイズ (+/- 0.23 / 0.35) の範囲内。N=4/N=8 の結果 (expert-axis-split/summary.md) とも合う。hang やクラッシュはなし。

## 運用

- crash: 0 (A/B の全 run が 1 回目で成功)
- 温度: 1 回目の ub1 PPL で GPU 4/5 が 91 C になり watchdog が止めた。以後は N=4 を GPU 2,3,6,7 に移し、最高 86 C
- watchdog に driver の健全性確認を追加した (nvidia-smi が 15 s 超、または power の Unknown/Error で停止)。再起動後は発火なし
- スクリプト (gitignore 対象、ローカルのみ): common.sh、check.sh、kcount.sh、ab.sh、ppl6.sh、run.sh、wd.sh、summarize_ab.py

## 再現

```
DIRS=$HOME/llama.cpp-m10-t bash ~/m10-tmmid-build.sh
bash ~/sf/run.sh   # check.sh -> kcount.sh -> ab.sh t4 t8 s4 s8 -> ppl6.sh; wd.sh を並行して起動
```
