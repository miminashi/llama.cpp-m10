# mmid-params (行 17)

## sweep
- sweep は行 20 と同じ run で取った (branch m10/mmvq-ncols-sweep の results/mmvq-ncols-sweep)
- MUL_MAT_ID n=1 の結果
  - q4_K / q5_K は mv_ids 経路なので変化なし
  - k>=2048 の形状は既定の 2 warps x 4 rows が最速か同等
  - k=512 (small_k) は 1 warp x 4 rows が速い: q4_0 255 -> 109 us、q6_K 340 -> 160 us、q8_0 +10%
  - MUL_MAT n=1 の q8_0 2048x512 も +19%

## 変更と正しさ
- 変更: f94e8391a。Maxwell の ncols 1 で small_k のとき 1 warp x 4 rows
- 正しさ: MUL_MAT / MUL_MAT_ID ともすべて OK (test_*_r17.log)

## llama-bench A/B (mmid-params-ab/summary.md)
- 条件: A = m10-opt efda80865、-p 2,4,8,512 -n 128 -r 3
- 狙いの 35B-A3B tg128 は -0.3% で変化なし
- 35B の pp2 / pp4 / pp8 は +3.5% / +4.6% / +6.4%。ただし 4 GPU 1 組だけの計測
- dense モデルは +-1% (TinyLlama pp2 の g14 -8.9% は、行 20 の A/B でも同じケースが +4.5 から +26.5% までぶれているので、ばらつきとみる)
- 判定: revert (狙いの tg が +3% に届かない)。op 単体では大きく速いので、Q4_0 / Q6_K / Q8_0 の expert を持つ MoE モデルや 35B の小バッチ pp を狙うなら marginal として再評価してよい
