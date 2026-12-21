# expert-axis-split: -sm tensor で *_exps を expert 軸に分割 (LLAMA_SPLIT_EXPERTS=1)

- 日時: 2026-12-21 14:10 - 15:57 (JST)
- サーバ: t120h-m10、GPU 0-7
- コード: branch m10/expert-axis-split c6063b98b (m10-opt 7e1ea62b4 から)。設計と実装は design.md
- 比較: base = m10-opt 7e1ea62b4 (~/m10-ab-base-t)、new = この branch (~/llama.cpp-m10-t) で `LLAMA_SPLIT_EXPERTS=1`。両方とも `GGML_CUDA_ALLREDUCE=flat NCCL_PROTO=LL`、CUDA graphs 有効
- ビルド: `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DGGML_CUDA_NCCL=ON`、CUDA 12.8
- モデル: Qwen3.6-35B-A3B-UD-Q4_K_XL

## A/B (交互 2 ラウンド、各 -r 3、65 C 以下で開始。N=4 は GPU 4-7、N=8 は GPU 0-7)

| | test | base r1 | base r2 | new r1 | new r2 | new/base |
|---|---|---|---|---|---|---|
| N=4 | pp512 | 175.07 | 174.70 | 257.53 | 257.77 | +47.3% |
| N=4 | tg128 | 30.53 | 30.50 | 31.26 | 31.34 | +2.6% |
| N=8 | pp512 | 187.27 | 187.12 | 334.94 | 335.41 | +79.1% |
| N=8 | tg128 | 32.13 | 32.04 | 34.80 | 34.74 | +8.4% |
| N=4 | pp2 / pp4 / pp8 | 34.9 / 58.2 / 63.0 | 35.0 / 58.2 / 63.1 | 35.7 / 69.2 / 76.2 | 35.0 / 69.0 / 76.3 | +1.0 / +18.8 / +20.9% |
| N=8 | pp2 / pp4 / pp8 | 32.5 / 47.9 / 65.9 | 32.5 / 50.7 / 66.0 | 35.8 / 61.9 / 84.3 | 35.8 / 61.8 / 82.9 | +10.2 / +25.5 / +26.8% |

- 16 回の bench はすべて exit 0。CUDA error / クラッシュは base / new とも 0 回 (retry なし)。A/B 中の最高温度は 75 C
- 見積り (design.md: N=8 pp512 +30-70%、tg ±3%) より大きい。sorted path の expert ループが GPU あたり 256 -> 32 (N=8) に減って、起動とホスト側の処理も減ったためと考えられる。tg も N=8 で +8.4%: 最も重い GPU の expert 読み出しが減った分 (allreduce の回数は変わらない)

## 正しさ (wikitext、-c 512 -b 512、graphs 有効)

| | chunks | LLAMA_SPLIT_EXPERTS=0 | =1 | 差 |
|---|---|---|---|---|
| N=8 ub 512 | 20 | 6.6367 | 6.6217 | -0.015 |
| N=8 ub 8 | 20 | 6.6391 | 6.6238 | -0.015 |
| N=4 ub 512 (GPU 0-3) | 20 | 6.6355 | 6.6274 | -0.008 |
| N=4 ub 8 (GPU 4-7) | 10 | 7.0868 | 7.0943 | +0.008 |

- 差はどれも誤差 (+-0.23、10 chunks では +-0.35) の 1/15 以下で、符号もそろっていない。expert の和の一部が allreduce に移って足す順序が変わった分と見ている。ビット一致はしない (設計どおり)
- N=2 は 35B (20.8 GiB) が 2 x 8 GB に載らず、es=0 でも OOM (cudaMalloc 失敗)。検証できない
- tg512 (LLAMA_SPLIT_EXPERTS=1): N=4 31.64 t/s、N=8 35.08 t/s、ハングなし
- test-backend-ops -o MUL_MAT_ID -b CUDA0: 1518/1518 OK (既存テスト。op_params の expert 分割の経路はテストに無い)

## 温度

- PPL の連続実行で GPU 0 が 91 C に達し、watchdog が 2 回止めた (N=8 ub 8 で 1 回、N=4 ub 8 で GPU 0-3 を使ったとき 1 回)。止まった実行は捨てて再実行した。各実行の前に 65 C 以下を待つようにし、N=4 の ub 8 と A/B の N=4 は GPU 4-7 に移した。N=4 ub 512 の PPL だけは移す前の GPU 0-3 の結果

## 判断

- keep (pp512 N=8 +79% で基準の +10% を大きく超え、tg も N=4 +2.6% / N=8 +8.4%)。既定は無効 (env で有効化)。既定化するなら「-sm tensor かつ *_exps に bias / scale が無い」で自動にするのが候補

## 再現

```bash
# サーバ: ~/llama.cpp-m10-t (この branch)、~/m10-ab-base-t (m10-opt 7e1ea62b4)
mkdir -p ~/eas && cp check.sh ab.sh wd.sh run.sh ~/eas/
bash ~/eas/run.sh &       # test-backend-ops (初版のみ)、check.sh (PPL、tg512)、ab.sh
bash ~/eas/wd.sh &        # 90 C 超で停止
python3 summarize_ab.py ab
```
