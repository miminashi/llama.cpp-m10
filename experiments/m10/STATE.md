# M10 最適化実験の状態

- status: paused (2026-12-19 01:23 JST、ユーザ指示。M10 は電源 OFF、ロック解放済み)
- current_base: mmvq-params (results/mmvq-params)
- 次にやること: resume.sh (電源が入らなければ AC 抜き挿し + iLO 投入をユーザに依頼) -> 8B/4B のダウンロードを再開 (`~/models/bench` で `curl -sSL --http1.1 -C - --retry 5 -o <file> <url>`。URL: https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/main/Qwen_Qwen3-8B-Q4_0.gguf , https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf , https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf) -> cuda-graphs: ブランチ m10/cuda-graphs (64727b124) は commit 済み、`bench.sh cuda-graphs` を途中で止めたので最初から計測し直す -> 8B/4B の DL 完了後に baseline2

## 施策表

狙い: tg = token generation、pp = prompt processing。詳細は基準レポートの「考察と最適化方針」。

| # | id | 施策 | 狙い | status | 結果 |
|---|---|---|---|---|---|
| 0 | baseline | 素の状態 (m10-opt 先頭) | - | done | TinyLlama (GPU2) pp512 435.9 / tg128 36.93, Qwen3.6-35B-A3B (GPU4-7) pp512 84.8 / tg128 11.12。8B/4B は DL 中で未計測 |
| 0.5 | nodp4a-port | sacroferno/llama-cpp-nodp4a-opt の 02 パッチ (mmv/mm/fattn-dec nodp4a, Q4_K/Q5_K/Q6_K, q8_0 KV) を移植。ブランチ m10/nodp4a-port に commit 済み (テストケース未移植) | tg, pp (Q4_K), 長文 tg | keep | full 計測 (results/nodp4a-port): TinyLlama tg128 36.93 -> 59.70 (+61.7%)、pp512 +0.9%。Qwen3.6-35B-A3B pp512 84.76 -> 101.03 (+19.2%)、tg128 +0.6%。正しさテストは全部 OK。MUL_MAT_ID に最大 -13% が出たが、パッチの対象外の型でも出ており、再計測で baseline と同じ値に戻ったので測定のばらつきと判断 (MMID perf は run 間で +-10% 程度ぶれる)。FA dec (q8_0) は perf 対象ケースが無く未評価 |
| 1 | mmvq-params | MMVQ の Maxwell 用パラメータ表 (nwarps, rows_per_block) を sweep | tg | keep | 新しい表 MMVQ_PARAMETERS_MAXWELL (cc<600 の NVIDIA) で ncols_dst=1 を nwarps 2 / rows 4 にした (sweep: 4:1/4:2 既定に対し 2:4 がほぼ全型で最速か同等)。MUL_MAT n=1: q4_0 +41%、iq4_xs +39%、mxfp4 +25%、q8_0 +16.5%。Qwen3.6-35B-A3B tg128 11.19 -> 14.44 (+29.1%、MUL_MAT_ID n=1 の K 型が 337 -> 181 us)。TinyLlama は変化なし (Q4_K は nodp4a カーネルが受ける)。MUL_MAT_ID n>=8 の悪化は再計測でばらつきと確認。sweep_mmvq.sh のフックは削除済み (再 sweep するときは戻す) |
| 2 | cuda-graphs | CUDA graphs を cc 5.x で有効化 (nodp4a-port の env `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で計測できる) | tg | running | |
| 3 | mmvq-fp32 | MMVQ の内積を FP32 FMA で行う経路 (重みを float に展開) | tg | todo | |
| 4 | fa-vec-q8 | 量子化 KV (q8_0) の FA vec を改善 | 長文 tg | todo | |
| 5 | mmid-batch | MoE の mmvq mmid 上限を Maxwell 用に引き上げ | MoE 小バッチ | todo | |
| 6 | fusion | MMVQ fusion を cc 5.x で有効化 | tg | todo | |
| 7 | mmq | MMQ を Maxwell で有効化 (pascal-older 設定) | pp (MoE) | todo | |
| 8 | dp4a-sw | ソフト DP4A の命令列の改善 | tg | todo | |

## メモ

- 2026-12-13: ユーザから [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT) を教えてもらった。02 は施策 2 (graphs, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で opt-in)、3 (mmvq-fp32 相当)、4 (fa-vec-q8 相当) を含む。移植を先に評価し、3 と 4 はその結果で要否を決める。03 (recurrent fusion) と 05 (H2D staging) も後で候補にする
- mmvq-params (施策 1) は 02 が扱わない型 (Q4_0, Q8_0, IQ など) 向けに続ける。sweep 用の一時コードは m10/mmvq-params に WIP commit 済み (`experiments/m10/sweep_mmvq.sh`)

- 1 GPU の計測は GPU2 (GPU0 は熱い)、4 GPU は GPU4-7 を使う
- 正しさテストの MUL_MAT は nvfp4 と非連続ケースを除外している (既存の不具合で abort するため。基準レポート参照)
