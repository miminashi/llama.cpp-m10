# M10 最適化実験の状態

- status: paused (2026-12-14 10:57 JST の再開で電源投入に失敗。iLO: Power On Fault, System Board, P12V Main/AUX Regulators (02h)、Health Critical。安全柵により resume.sh は再試行しない。ユーザによる現地対応待ち)
- current_base: baseline (FA perf は途中で打ち切り。FA を比べるときは quick で取り直す)
- 次にやること: resume.sh -> Qwen3-8B Q4_0 / Q4_K_M、Qwen3-4B Q8_0 のダウンロードを再開 (電源 OFF で止まった。`~/models/bench` で `curl -sSL --http1.1 -C - --retry 5 -o <file> <url>`。URL: https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/resolve/main/Qwen_Qwen3-8B-Q4_0.gguf , https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf , https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf) -> m10/nodp4a-port (b8d4824f1) を full で計測 (`bench.sh nodp4a-port` を worktree か checkout して実行) -> keep なら m10-opt に merge。その後 cuda-graphs (env で +4.8% を確認済み) を既定 ON にする施策へ。8B/4B の DL が終わっていれば baseline2 も取る

## 施策表

狙い: tg = token generation、pp = prompt processing。詳細は基準レポートの「考察と最適化方針」。

| # | id | 施策 | 狙い | status | 結果 |
|---|---|---|---|---|---|
| 0 | baseline | 素の状態 (m10-opt 先頭) | - | done | TinyLlama (GPU2) pp512 435.9 / tg128 36.93, Qwen3.6-35B-A3B (GPU4-7) pp512 84.8 / tg128 11.12。8B/4B は DL 中で未計測 |
| 0.5 | nodp4a-port | sacroferno/llama-cpp-nodp4a-opt の 02 パッチ (mmv/mm/fattn-dec nodp4a, Q4_K/Q5_K/Q6_K, q8_0 KV) を移植。ブランチ m10/nodp4a-port に commit 済み (テストケース未移植) | tg, pp (Q4_K), 長文 tg | provisional-keep | n=1 だけ新カーネルにした版 (b8d4824f1) で TinyLlama tg +61%、Qwen3.6-35B-A3B pp +18.5%、tg 変化なし。最初の版は n=2-8 で最大 -46% 悪化したので修正。full 計測は未実施。FA dec (q8_0, GQA 4/8) は perf の対象ケースが無く未評価。詳細 results/nodp4a-n1-targeted/summary.md |
| 1 | mmvq-params | MMVQ の Maxwell 用パラメータ表 (nwarps, rows_per_block) を sweep | tg | todo | |
| 2 | cuda-graphs | CUDA graphs を cc 5.x で有効化 (nodp4a-port の env `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で計測できる) | tg | todo | |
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
