# Tesla M10 (Maxwell) 最適化の準備: 状態確認・先行事例調査・素のベンチマーク

## Context

このフォーク (llama.cpp-m10、upstream には PR を出さない) で Tesla M10 (Maxwell, GM107) 向けの最適化を試す。最初の段階として次の 3 つを行う。
1. t120h-m10 の状態を確認する
2. Maxwell 向け最適化の先行事例を調査し、方針をレポートにまとめる
3. 素の状態 (現 HEAD `483dccd92`) のベンチマークをとり、今後の比較の基準にする

現状: t120h-m10 も t120h-p100 も電源 Off なので、ダウンロード済みモデルはまだ確認できない (ユーザから「m10/p100 にダウンロード済みで使えるモデルは？」と質問あり)。電源投入の許可は得ている。

スクリプトの場所: `S=/home/ubuntu/.local/share/claude-marketplaces/llm-server-ops/plugins/llm-server-ops/skills` (このリポジトリには `.claude/skills` がないので絶対パスで呼ぶ)。

## 並行に走らせるもの

- A (メイン): t120h-m10 の起動・状態確認 → ビルド → ベンチマーク
- B (background agent: general-purpose): 先行事例の Web 調査。結果を受け取ってからメインでレポートにまとめる
- C (background agent: Explore): ローカルの `ggml/src/ggml-cuda/` で Maxwell (cc 5.x) がどのカーネル経路を通るかを調べる

## A. t120h-m10 の状態確認 (電源投入あり)

1. `$S/gpu-server/scripts/lock.sh t120h-m10` でロックを取る
2. `$S/gpu-server/scripts/power-ctl.sh t120h-m10 on` → SSH が通るまで待つ (5 秒間隔、最大 5 分)
3. 確認項目 (読み取りのみ):
   - `nvidia-smi` (16 枚の認識、温度、電力、ECC、clock)、`nvidia-smi --query-gpu=index,name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.width.current --format=csv`
   - compute capability が 5.0 か 5.2 かを確かめる (既存ビルドスクリプトは `CMAKE_CUDA_ARCHITECTURES=52`。M10 は GM107 = 5.0 のはずなので、ここに食い違いがあれば記録する)
   - `nvidia-smi topo -m`、ドライバ / `nvcc --version`、CPU / RAM / `df -h`、`dmesg` の Xid
   - 既存 llama-server プロセスの有無 (あっても止めない)
   - ダウンロード済みモデル: `~/.cache/llama.cpp/`、`~/models/` の GGUF 一覧とサイズ
4. p100 は今回使わないので電源は入れない

## ベンチマーク対象モデルの決定

モデル一覧が出た時点でユーザに選んでもらう (AskUserQuestion)。推奨は次の 2 本立て。
- 1 GPU (8GB に収まる 7B-8B 級、Q4_0 / Q4_K_M / Q8_0 など複数量子化があれば全部): カーネル改善の主指標
- 15 GPU (Qwen3.6-35B-A3B UD-Q4_K_XL など運用中のモデル): 実運用の指標

小型モデルが無ければ、HF からの追加ダウンロードを提案する。

## A (続き). ビルドとベンチマーク

1. このリポジトリを rsync で `t120h-m10:~/llama.cpp-m10/` に送る (`build*/` と `report/` は除く)。運用中の `~/llama.cpp` には触れない
2. ビルド (既存の M10 用スクリプトと同じオプション + compute capability に合わせた arch):
   ```
   cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=<50 or 52>
   cmake --build build --config Release -j $(nproc)
   ```
3. ベンチマーク (`llama-bench`, `-r 3`, JSON/markdown 両方保存):
   - 1 GPU: `CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-bench -m <model> -ngl 99 -p 512 -n 128 -fa 0,1 -o md`
     - 追加で `-p 512,2048 -ub 512` と `-d 0,4096` (KV が積まれた状態の tg) を測る
   - 15 GPU: `CUDA_VISIBLE_DEVICES=0..14 ./build/bin/llama-bench -m <model> -ngl 99 -p 512 -n 128 -fa 1 -ub 4096 -b 4096`
   - 計測中は `nvidia-smi dmon -s pucm` を裏で取り、clock / 電力 throttle の有無を記録する
4. 補助: `test-backend-ops perf -o MUL_MAT` と `-o FLASH_ATTN_EXT` を 1 GPU で回し、op 単位の基準値を取る (最適化対象の切り分け用)
5. 終わったらロックを外す。電源は入れたままにする (次の最適化作業で使うため。不要ならユーザ判断で off)

## B. 先行事例調査 (Web)

調べる対象:
- llama.cpp 本家の Maxwell / cc < 6.1 関連の issue・PR (dp4a が無いので MMQ が使えない件、FA の vec/tile カーネル、cuBLAS fallback、`GGML_CUDA_FORCE_MMQ`/`FORCE_CUBLAS`、MMVQ の Maxwell での扱い)
- 古い GPU 向けフォーク (例: ik_llama.cpp、P40/M40 ユーザの議論、"llama.cpp maxwell" / "M40" / "Tesla M10" での事例)
- Maxwell の特性: dp4a なし、FP16 演算が遅い (sm_50/52 は fp16 math 非対応 → fp32 で計算すべき)、shared memory / L2 の制約、`__shfl_sync`、メモリ帯域 (M10 は 1 GPU あたり 83 GB/s 程度)
- 他の推論エンジン (exllama, vLLM 等) の Maxwell 対応や古い GPU 向け int8 代替手法 (dp4a の代わりに int16/fp32 での内積)

成果: 「効きそうな施策」の候補リストと優先度。

## C. ローカルコード調査 (Explore agent)

`ggml/src/ggml-cuda/` で、cc 5.x のときに選ばれる経路を確認する:
- `ggml-cuda.cu` の mul_mat 経路の選択 (`ggml_cuda_should_use_mmq`, mmvq, mmf, cuBLAS)
- `common.cuh` の `GGML_CUDA_CC_*` 定数、dp4a / fp16 の可否判定
- `fattn.cu` の FA カーネル選択 (Maxwell で tile/vec のどれになるか)

## レポート

`report/<TZ=Asia/Tokyo date +%Y-%m-%d_%H%M%S>_m10_maxwell_baseline.md` を 1 本作る (CLAUDE.md のルールに従う):
- タイトル (日本語)、実施日時 (JST、分まで)
- 添付ファイル: plan.md (このプランをコピー)、ベンチの生ログ (`report/attachment/<名前>/`)
- 前提・目的
- 環境情報 (t120h-m10 の HW、ドライバ、CUDA、commit、ビルドオプション、モデル)
- t120h-m10 の状態確認の結果
- 素のベンチマーク結果 (表)
- 現在のコードで Maxwell が通る経路 (C の結果)
- 先行事例と最適化方針 (B の結果 + 優先度つきの施策リスト)
- 再現方法 (コマンド)

レポートと添付は git で追跡する。コミットはユーザに確認してから行う。

## Verification

- `nvidia-smi` で 16 枚が見え、Xid エラーがないこと
- `llama-bench` が 1 GPU / 15 GPU とも最後まで走り、`-r 3` の標準偏差が小さいこと (throttle が無いこと)
- `test-backend-ops -m test` を 1 GPU で回し、素の状態で失敗する op が無いか確認する (今後の比較で正しさの基準にする)
- レポートの数値がログと一致していること
