# mmq (行 7): Maxwell の MoE で MMQ を使う

- 日時: 2026-12-21 02:30 - 04:45 UTC
- サーバ: t120h-m10、GPU 8-14 のみ
- ビルド: static build-sweep (`-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=OFF`、NCCL なし)
- base は m10-opt 676167cfc (~/m10-ab-base-k)、new は branch m10/mmq (~/llama.cpp-m10-k)
- test-backend-ops には perf ケース (256 expert / 8 使用、512x2048 と 2048x512、n=16..512) を一時的に足してビルドした (commit していない)

## 変更
- 9b90fef18: ggml_cuda_should_use_mmq の `cc >= PASCAL && n_experts > 0` を `n_experts > 0` にした (MMQ は cc 5.0 で pascal_older の設定でビルドされ、動く。dp4a はソフトで模擬)
- 4f74f35bf: 型とトークン数でゲート (下の op perf から)
  - Q4_0 / Q8_0: n >= 256 または n >= 2 x n_expert
  - Q5_K / Q6_K: 128 <= n <= 2 x n_expert
  - Q4_K とそれ以外: 使わない (ソート経路のまま)

## op perf (MUL_MAT_ID、全型 MMQ の版 9b90fef18、us/run、GPU 10 / 14 の平均、op/)
- MMQ が速いのは、トークン数が多く expert あたりの列が少ないとき
  - q4_0 / q8_0 は base が dequant + cuBLAS: 256 expert n=512 で +110..+248%、32 expert n=64-128 で +53..+206%
  - 35B の形状で n=128-512: q5_K / q6_K は +11..+54%
- MMQ が遅いのは n<=64 (全型 -10..-60%) と、q4_K の大半 (mm-nodp4a の方が速い。35B の gate/up 512x2048 n=512 は 29.3 -> 37.8 ms で -23%)、q6_K の 32 expert 1792x2048 n>=256 (-17..-58%)

## 正しさ (4f74f35bf、GPU 12)
- test-backend-ops -o MUL_MAT_ID は 1518/1518 OK、-o MUL_MAT は 2149/2149 OK。graphs 既定と GGML_CUDA_DISABLE_GRAPHS=1 の両方で同じ
- perplexity (wikitext-2 test、-c 512 --chunks 20、35B-A3B、GPU 8-11、GGML_CUDA_ALLREDUCE=none)
  - tensor N=4: base 6.6358、new 6.6314
  - layer N=4: base 6.6349、new 6.6365
  - 差は +-0.07% 以内。MMQ は活性を q8_1 に量子化するので数値は変わる

## A/B (ab2/、2 周、r1 は base -> new、r2 は new -> base、毎回 GPU 8-14 が 65C 以下になってから開始)
| config | test | base r1 / r2 | new r1 / r2 | new/base |
|---|---|---|---|---|
| 35B tensor N=4 (GGML_CUDA_ALLREDUCE=none) | pp512 | 173.9 / 174.7 | 178.3 / 178.8 | +2.4% |
| 35B tensor N=4 | tg128 | 24.42 / 24.57 | 24.43 / 24.46 | -0.2% |
| 35B layer N=4 | pp512 | 106.6 / 106.3 | 101.6 / 101.7 | -4.5% |
| 35B layer N=4 | tg128 | 16.41 / 16.90 | 16.38 / 16.74 | -0.6% |
| 8B Q4_K_M 1 GPU (GPU 14) | pp512 | 69.48 / 69.40 | 69.43 / 69.36 | -0.1% |
| 8B Q4_K_M | tg128 | 10.03 / 10.02 | 10.02 / 10.02 | -0.0% |
- 最初の A/B (ab/) は crash で抜けがあるが、傾向は同じ (layer pp512 は new 101.7 / base 106.3-106.5)

判定: revert。tensor pp512 は +2.4% で +3% に届かず、layer pp512 は -4.5% と悪化した。このモデルの expert は大半が Q4_K で、Q4_K は MMQ より mm-nodp4a の方が速い。Q4_0 / Q8_0 の expert を持つ MoE (gpt-oss や Qwen3-30B の Q4_0 / Q8_0 など) では、op perf で 2-3 倍なので再評価の価値がある

## 別件: base (m10-opt) が tg 中に CUDA error で落ちる
- 35B の llama-bench で tg128 の途中に、device 3 (GPU 11) で `illegal memory access` か `illegal instruction` (ggml_backend_cuda_synchronize) が出る。base と new の両方で出る
  - ab と ab2 の 35B 実行: base は 11 回中 4 回、new は 8 回中 2 回 (unspecified launch failure も 1 回)
  - crash1 (layer、3 回ずつ): base 1/3、base + GGML_CUDA_DISABLE_GRAPHS=1 は 0/3、row 20 より前 (efda80865 + 行 17) は 0/2 (1 回は外から SIGTERM)
- 上流 issue #34526 (Maxwell + MoE + CUDA graphs で生成中に illegal memory access) と同じ症状。graphs 無効では出ていないので、CUDA graphs が関わっているとみる。row 20 との関係は試行数が少なく判断できない
- PPL と test-backend-ops では出ない
