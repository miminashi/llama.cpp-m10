# 55 dense-type-curve: 密層の量子化型と速度・品質

- 日時: 2026-12-23 (KLD 02:22-03:01、tg 08:04-09:37 JST)
- build: m10-opt f01ba4bf1 build-nccl、env `GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 NCCL_PROTO=LL`、`-sm tensor -fa 1`
- 元: Qwen3.6-35B-A3B-UD-Q4_K_XL (base)。base で Q8_0 の 251 テンソル (token_embd 以外) の型だけを変える。expert は元の型のまま
- imatrix: unsloth の imatrix_unsloth.gguf (v2 だけ imatrix なし)
- KLD: wikitext-2 test、`-c 512 --chunks 40`、N=8、base の logits 比
- tg: llama-bench `-p 0 -n 128 -r 3`、t4 = GPU 2,3,6,7、t8 = GPU 0-7、2 巡 (順序を反転)、開始前に全 GPU 65 C 以下

| 変種 | 密層 | output | imatrix | サイズ GB | KLD mean | KLD 99% | top1 % | PPL 比 | tg t4 | tg t8 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | Q8_0 | Q8_0 | - | 22.4 | 0 | 0 | 100 | 1 | 31.4 / 31.4 | 34.1 / 34.3 |
| v1 | (旧案) | | なし | 22.1 | 0.0061 | 0.028 | 95.3 | 1.0056 | | |
| v2 | Q4_K | Q4_K | なし | 21.4 | 0.0430 | 0.360 | 90.5 | 1.0081 | 35.8 / 35.8 | 38.1 / 38.0 |
| v2i | Q4_K | Q4_K | あり | 21.4 | 0.0267 | 0.192 | 92.0 | 1.0114 | | |
| v2ir | Q4_K、router F16 | Q4_K | あり | 21.4 | 0.0265 | 0.199 | 92.4 | 1.0111 | 35.6 / 36.0 | 38.5 / 38.0 |
| v2o | Q4_K | Q8_0 | あり | 21.7 | 0.0206 | 0.181 | 93.9 | 1.0064 | 34.8 / 34.7 | 37.6 / 37.2 |
| vmo | Q4_K、attn_v/ssm_out/ffn_down_shexp は Q8_0 | Q8_0 | あり | 21.8 | 0.0150 | 0.151 | 94.8 | 1.0067 | 33.6 / 33.6 | 36.7 / 33.8 |
| v5o | Q5_K | Q8_0 | あり | 21.8 | 0.0092 | 0.088 | 95.8 | 1.0033 | 32.2 / 32.2 | 34.8 / 34.8 |
| v6o | Q6_K | Q8_0 | あり | 22.0 | 0.0067 | 0.062 | 96.8 | 1.0010 | 26.9 / 26.9 | 29.6 / 29.7 |

## わかったこと

- imatrix で KLD が 0.043 -> 0.027。output を Q8_0 に残すと 0.021 (tg は t4 -3%、t8 -2%)
- router (ffn_gate_inp) の F16 化は KLD も tg も差がない
- Q5_K は Q8_0 (base) とほぼ同じ速さ (t4 +2.5%、t8 +1.8%)。Q6_K は Q8_0 より 14% 遅い。Maxwell には dp4a がなく、K-quant の mmvq は帯域でなく計算で決まる。Q4_K だけが速い
- vmo の t8 r2 (33.8) は外れ値の疑い (r1 36.7)
- 速さと品質の間に「両取り」の点はない。速度を取るなら v2o (+11% / +9%、KLD 0.021、top1 93.9%)、品質を取るなら base のまま
- Q6_K / Q5_K の mmvq が遅いことは、カーネル改善の候補 (62 と合わせて見る)

## 再現

```
~/v2/venv/bin/python mkrule2.py <base.gguf> r_v5o.txt q5_k '^output\.weight$'
./quant2.sh    # llama-quantize --allow-requantize --imatrix ... --tensor-type-file r_<v>.txt <base> <out> Q4_K_M 8
./kld2.sh      # kld.sh を変種ごとに (base.kld は kld.sh が作る)
./run2.sh      # tg A/B
```

## 59 kld-domain: 文章の種類ごとの KLD (20 chunks、-c 512、N=8、base の logits 比)

コーパス: code = ggml-cuda の mmvq.cu 等と llama-quant.cpp、server-context.cpp (160 KB)。ja = このフォークの実験メモ (日本語の Markdown、150 KB)。docs = docs/build.md と tools/server/README.md (英語の Markdown、160 KB)。tool call と chat の文章は未計測。

| 変種 | code KLD / 99% / top1 | ja | docs | wikitext (参考) |
|---|---|---|---|---|
| v2o | 0.0101 / 0.131 / 97.0% | 0.0267 / 0.185 / 91.7% | 0.0422 / 0.475 / 93.3% | 0.0206 / 0.181 / 93.9% |
| v5o | 0.0042 / 0.057 / 98.3% | 0.0106 / 0.080 / 95.0% | 0.0196 / 0.264 / 95.2% | 0.0092 / 0.088 / 95.8% |
| v6o | 0.0032 / 0.037 / 98.7% | 0.0077 / 0.059 / 95.9% | 0.0128 / 0.162 / 96.3% | 0.0067 / 0.062 / 96.8% |

- 順位はどの文章でも同じ (v6o < v5o < v2o)。v2o の KLD は v5o の 2.2-2.5 倍
- docs (英語の Markdown、コマンド例が多い) が最も悪く、v2o は wikitext の 2 倍。code は最もよい
