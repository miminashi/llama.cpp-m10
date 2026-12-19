# M10 最適化実験の状態

- status: running (2026-12-19 15:53 JST 再開)
- current_base: cuda-graphs (results/cuda-graphs。Qwen3-8B/4B 込み)
- 次にやること: mmid-batch (ブランチ m10/mmid-batch aff09960f 実装済み) を bench.sh quick + ab.sh (AB_ARGS="-p 4,8 -n 0") で計測。Fable に追加施策を相談中

## 施策表

狙い: tg = token generation、pp = prompt processing。詳細は基準レポートの「考察と最適化方針」。

| # | id | 施策 | 狙い | status | 結果 |
|---|---|---|---|---|---|
| 0 | baseline | 素の状態 (m10-opt 先頭) | - | done | TinyLlama (GPU2) pp512 435.9 / tg128 36.93, Qwen3.6-35B-A3B (GPU4-7) pp512 84.8 / tg128 11.12。8B/4B は DL 中で未計測 |
| 0.5 | nodp4a-port | sacroferno/llama-cpp-nodp4a-opt の 02 パッチ (mmv/mm/fattn-dec nodp4a, Q4_K/Q5_K/Q6_K, q8_0 KV) を移植。ブランチ m10/nodp4a-port に commit 済み (テストケース未移植) | tg, pp (Q4_K), 長文 tg | keep | full 計測 (results/nodp4a-port): TinyLlama tg128 36.93 -> 59.70 (+61.7%)、pp512 +0.9%。Qwen3.6-35B-A3B pp512 84.76 -> 101.03 (+19.2%)、tg128 +0.6%。正しさテストは全部 OK。MUL_MAT_ID に最大 -13% が出たが、パッチの対象外の型でも出ており、再計測で baseline と同じ値に戻ったので測定のばらつきと判断 (MMID perf は run 間で +-10% 程度ぶれる)。FA dec (q8_0) は perf 対象ケースが無く未評価 |
| 1 | mmvq-params | MMVQ の Maxwell 用パラメータ表 (nwarps, rows_per_block) を sweep | tg | keep | 新しい表 MMVQ_PARAMETERS_MAXWELL (cc<600 の NVIDIA) で ncols_dst=1 を nwarps 2 / rows 4 にした (sweep: 4:1/4:2 既定に対し 2:4 がほぼ全型で最速か同等)。MUL_MAT n=1: q4_0 +41%、iq4_xs +39%、mxfp4 +25%、q8_0 +16.5%。Qwen3.6-35B-A3B tg128 11.19 -> 14.44 (+29.1%、MUL_MAT_ID n=1 の K 型が 337 -> 181 us)。TinyLlama は変化なし (Q4_K は nodp4a カーネルが受ける)。MUL_MAT_ID n>=8 の悪化は再計測でばらつきと確認。sweep_mmvq.sh のフックは削除済み (再 sweep するときは戻す) |
| 2 | cuda-graphs | CUDA graphs を cc 5.x で有効化 (nodp4a-port の env `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で計測できる) | tg | keep | cc 5.x で CUDA graphs を既定 ON (Pascal は env で opt-in のまま)。results/mmvq-params-full (graphs 無効の基準) 比で tg: TinyLlama +4.8%、Qwen3-8B Q4_0 +5.3% / Q4_K_M +2.8%、Qwen3-4B Q8_0 +5.4%、Qwen3.6-35B-A3B (4 GPU) +6.0%。pp +1.5-2.5% (35B は変化なし)。MUL_MAT_ID perf の悪化はこれまでと同じばらつき。途中で bench.sh の rsync が mtime を保つせいで再ビルドされない不具合を見つけて直した (235ab5353) |
| 3 | mmvq-fp32 | MMVQ の内積を FP32 FMA で行う経路 (重みを float に展開) | tg | revert | nodp4a の fp32 カーネルを Q4_0/Q8_0 に広げた (ブランチ m10/mmvq-fp32)。正しさ OK だが m=4096 k=14336 n=1 で q4_0 549 -> 753 us、q8_0 998 -> 1448 us と MMVQ (施策 1 の 2:4) より遅い。K 型は施策 0.5 で対応済み |
| 4 | fa-vec-q8 | 量子化 KV (q8_0) の FA vec を改善 | 長文 tg | keep (0.5 で移植済み) | nodp4a の FA デコードカーネル (q8_0 KV, GQA 4/8, D 128/256) を無効にした版 (ブランチ m10/fa-dec-off) と A/B。tg128@d4096 kv=q8_0: Qwen3-4B Q8_0 +17.6%、Qwen3-8B Q4_0 +15.3% / Q4_K_M +12.7%、Qwen3.6-35B-A3B +9.0%、TinyLlama (D=64 で対象外) +-0。results/fa-dec-q8-ab |
| 5 | mmid-batch | MoE の mmvq mmid 上限を Maxwell 用に引き上げ | MoE 小バッチ | todo | |
| 6 | fusion | MMVQ fusion を cc 5.x で有効化 | tg | todo | |
| 7 | mmq | MMQ を Maxwell で有効化 (pascal-older 設定) | pp (MoE) | todo | |
| 8 | dp4a-sw | ソフト DP4A の命令列の改善 | tg | todo | |

## メモ

- 2026-12-13: ユーザから [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT) を教えてもらった。02 は施策 2 (graphs, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で opt-in)、3 (mmvq-fp32 相当)、4 (fa-vec-q8 相当) を含む。移植を先に評価し、3 と 4 はその結果で要否を決める。03 (recurrent fusion) と 05 (H2D staging) も後で候補にする
- mmvq-params (施策 1) は 02 が扱わない型 (Q4_0, Q8_0, IQ など) 向けに続ける。sweep 用の一時コードは m10/mmvq-params に WIP commit 済み (`experiments/m10/sweep_mmvq.sh`)

- 1 GPU の計測は GPU2 (GPU0 は熱い)、4 GPU は GPU4-7 を使う
- 正しさテストの MUL_MAT は nvfp4 と非連続ケースを除外している (既存の不具合で abort するため。基準レポート参照)
