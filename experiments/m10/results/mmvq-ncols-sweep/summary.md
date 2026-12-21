# mmvq-ncols-sweep (行 20) / mmid-params (行 17) の sweep

- フック: branch m10/mmvq-ncols-sweep-hook (412d18ffb)。combo id は nw-rpb-nw1-rpb1-sknw-moe
  - nw:rpb = ncols 2-8、nw1:rpb1 = ncols 1、sknw = small_k の nwarps (rows = nwarps)、moe = MUL_MAT_ID で n>1 のときの MoE カーネルの rows_per_block
- GPU 10 / 14 で交互に計測 (progress.log)。同じ設定を GPU 10 と 14 で測った差は約 1%
- 既定値: n=1 は 2:4、n=2-4 は 4:2、n=5-8 は 2:2、MoE は rows 2
- by_type_n.txt: (op, 型, n) ごとに、形状をまたいだ既定比の幾何平均の上位 3 つ。by_case.txt: ケースごとの最速設定
- MUL_MAT_ID で q8_0 の n>=5 は MMVQ の対象外 (cuBLAS 経路) なので、その列の差はばらつき (+-8%)

## 結果 (既定比の速度向上)
- MUL_MAT n=2-8
  - q4_0 / q8_0 は 1 warp x 4 rows が最速か同等: q8_0 +13..+69%、q4_0 +9..+32%
  - K 型 (q4_K / q6_K) は 1:4 にすると n>=5 で最大 -13% 悪化する。n=2-4 は 2:4 (+6..+24%)、n=5-8 は 1:2 (+1..+8%、悪化なし)
- MUL_MAT_ID n=2-8 (MoE カーネル): rows 4 で全型 +2..+28%。35B の down 形状 (k=512) は約 +20%。rows 8 は q6_K で -15% があるので採らない
- MUL_MAT_ID n=1 (行 17)
  - q4_K / q5_K は mv_ids 経路なので変化なし (+-2%)
  - k=512 (small_k) では 1 warp x 4 rows が q4_0 +133%、q6_K +112%、q8_0 +10%
  - MUL_MAT n=1 の q8_0 2048x512 も +19%。k>=2048 の n=1 は既定 2:4 のままが最速か同等

## 採った変更
- m10/mmvq-ncols-sweep f24f757e0 (行 20)
  - Maxwell の ncols 2-8: Q4_0 / Q8_0 は 1 warp x 4 rows、Q4_K / Q5_K / Q6_K は n<=4 で 2 x 4、n>=5 で 1 x 2
  - MoE カーネルの rows_per_block を Maxwell だけ 4 にした
- m10/mmid-params f94e8391a (行 17): Maxwell の ncols 1 で small_k のとき 1 warp x 4 rows
- 正しさ: test-backend-ops -o MUL_MAT (nvfp4 と非連続を除く) / -o MUL_MAT_ID は両ブランチとも rc=0 で FAIL なし (GPU 12 / 14)。MUL_MAT 2151 OK、MUL_MAT_ID 1520 OK
- 未実施: 標準ケースでの op perf の再確認と llama-bench A/B。サーバ停止 (PAUSE) で中断した。ログはサーバの ~/m10-k/verify1 にあり、回収できていない

## llama-bench A/B (2026-12-21、追記)
- A = m10-opt efda80865、B = f24f757e0。-p 2,4,8,512 -n 128 -r 3 -fa 1。1 GPU は GPU 10 / 14、35B は GPU 8-11 の 4 GPU。結果は ../mmvq-ncols-sweep-ab/summary.md
- B/A の中央値
  - Qwen3-4B Q8_0: pp2 +13.0%、pp4 +25.3%、pp8 +23.7%
  - Qwen3-8B Q4_0: pp2 +19.9%、pp4 +17.2%、pp8 +16.3%
  - Qwen3-8B Q4_K_M: pp2 +13.0%、pp4 +8.7%、pp8 +5.8%
  - TinyLlama: pp2 +15.5%、pp4 +9.3%、pp8 +10.6%
  - 35B-A3B (4 GPU): pp2 +12.5%、pp4 +20.6%、pp8 +20.0%、pp512 +2.4%
- 悪化: tg128 は -1.2% (35B) から +0.0%、pp512 は -1.4% (8B Q4_K_M) から +2.4%。-3% を超える悪化なし
- 判定: keep
- 正しさテストのログ: ../mmvq-ncols-verify/
