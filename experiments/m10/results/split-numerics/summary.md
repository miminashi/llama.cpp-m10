# 60 split-numerics: layer と tensor 分割の数値のずれ (KLD)

- 日時: 2026-12-24 (JST)
- 基準の logits: 最終ビルド (m10-opt 00300fbdc、`~/llama.cpp-m10-lcd/build-nccl`) の `-sm layer` N=8 (GPU 0-7)
- モデル: Qwen3.6-35B-A3B-UD-Q4_K_XL (base)、wikitext-2 test、`-c 512 --chunks 40 -fa 1`
- 環境変数: `GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL` (基準ビルド 483dccd92 は flat を知らないので自分の既定の経路で動く)
- スクリプト: `kld60.sh`

| 比較対象 (vs 最終ビルドの layer) | mean KLD | 99% KLD | max KLD | top1 一致 | PPL 比 |
|---|---|---|---|---|---|
| 基準ビルド layer | 0.00150 | 0.0176 | 0.49 | 98.76% | 1.0007 |
| 基準ビルド tensor | 0.00152 | 0.0167 | 0.50 | 98.72% | 1.0010 |
| 最終ビルド tensor | 0.00256 | 0.0283 | 1.29 | 98.16% | 1.0005 |

参考: 基準の layer の PPL は 5.8350 +/- 0.139。

- ビルドが違うだけで (layer どうし) mean KLD 0.0015 のずれがある。これが演算順序の違いによる下限の目安
- 基準ビルドの tensor は下限と同じ。分割の仕方そのものでは数値はずれない
- 最終ビルドの tensor は下限の 1.7 倍 (0.0026)、top1 一致は 0.6 ポイント低い。PPL 比は 1.0005 で誤差内。施策で入れた tensor 経路の変更 (flat allreduce、expert 分割、mvg 系カーネル、FA デコード) のどれかが少しずつずらしている。量子化 v1 の 0.0061 や v5o の 0.0092 より小さく、品質上は問題にならない大きさ
- 以前の PPL のずれ (6.6371 vs 6.6354) はこの程度の大きさ (PPL 比 0.03%)
- 残り: どの変更が効いているかの切り分け (ALLREDUCE=nccl、LLAMA_SPLIT_EXPERTS=0 で 1 回ずつ)。必要になったら行う
