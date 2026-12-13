# M10 最適化実験の状態

- status: paused
- current_base: baseline (未計測。最初に `bench.sh baseline` を m10-opt の先頭で回す)
- 次にやること: resume.sh -> `git switch m10-opt` -> `bench.sh baseline` -> 施策表の 1 番

## 施策表

狙い: tg = token generation、pp = prompt processing。詳細は基準レポートの「考察と最適化方針」。

| # | id | 施策 | 狙い | status | 結果 |
|---|---|---|---|---|---|
| 0 | baseline | 素の状態 (m10-opt 先頭) | - | todo | |
| 1 | mmvq-params | MMVQ の Maxwell 用パラメータ表 (nwarps, rows_per_block) を sweep | tg | todo | |
| 2 | cuda-graphs | CUDA graphs を cc 5.x で有効化 | tg | todo | |
| 3 | mmvq-fp32 | MMVQ の内積を FP32 FMA で行う経路 (重みを float に展開) | tg | todo | |
| 4 | fa-vec-q8 | 量子化 KV (q8_0) の FA vec を改善 | 長文 tg | todo | |
| 5 | mmid-batch | MoE の mmvq mmid 上限を Maxwell 用に引き上げ | MoE 小バッチ | todo | |
| 6 | fusion | MMVQ fusion を cc 5.x で有効化 | tg | todo | |
| 7 | mmq | MMQ を Maxwell で有効化 (pascal-older 設定) | pp (MoE) | todo | |
| 8 | dp4a-sw | ソフト DP4A の命令列の改善 | tg | todo | |

## メモ

- 1 GPU の計測は GPU2 (GPU0 は熱い)、4 GPU は GPU4-7 を使う
- 正しさテストの MUL_MAT は nvfp4 と非連続ケースを除外している (既存の不具合で abort するため。基準レポート参照)
