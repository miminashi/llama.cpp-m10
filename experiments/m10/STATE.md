# M10 最適化実験の状態

- status: running (2026-12-19 再開。電源 1 系統のあいだは NCCL の計測を最大 8 GPU、多 GPU では nvidia-smi dmon -s p -d 1 で GPU 別電力を記録)
- current_base: mmv-nodp4a-ids (m10-opt)
- 次にやること: spec-verify-cost (31)。PoC (33) はサブエージェントが worktree の m10/spec-overlap で実装中 (GPU 4-8 を使用)

## 施策表

狙い: tg = token generation、pp = prompt processing。詳細は基準レポートの「考察と最適化方針」。

| # | id | 施策 | 狙い | status | 結果 |
|---|---|---|---|---|---|
| 0 | baseline | 素の状態 (m10-opt 先頭) | - | done | TinyLlama (GPU2) pp512 435.9 / tg128 36.93, Qwen3.6-35B-A3B (GPU4-7) pp512 84.8 / tg128 11.12。8B/4B は DL 中で未計測 |
| 0.5 | nodp4a-port | sacroferno/llama-cpp-nodp4a-opt の 02 パッチ (mmv/mm/fattn-dec nodp4a, Q4_K/Q5_K/Q6_K, q8_0 KV) を移植。ブランチ m10/nodp4a-port に commit 済み (テストケース未移植) | tg, pp (Q4_K), 長文 tg | keep | full 計測 (results/nodp4a-port): TinyLlama tg128 36.93 -> 59.70 (+61.7%)、pp512 +0.9%。Qwen3.6-35B-A3B pp512 84.76 -> 101.03 (+19.2%)、tg128 +0.6%。正しさテストは全部 OK。MUL_MAT_ID に最大 -13% が出たが、パッチの対象外の型でも出ており、再計測で baseline と同じ値に戻ったので測定のばらつきと判断 (MMID perf は run 間で +-10% 程度ぶれる)。FA dec (q8_0) は perf 対象ケースが無く未評価 |
| 1 | mmvq-params | MMVQ の Maxwell 用パラメータ表 (nwarps, rows_per_block) を sweep | tg | keep | 新しい表 MMVQ_PARAMETERS_MAXWELL (cc<600 の NVIDIA) で ncols_dst=1 を nwarps 2 / rows 4 にした (sweep: 4:1/4:2 既定に対し 2:4 がほぼ全型で最速か同等)。MUL_MAT n=1: q4_0 +41%、iq4_xs +39%、mxfp4 +25%、q8_0 +16.5%。Qwen3.6-35B-A3B tg128 11.19 -> 14.44 (+29.1%、MUL_MAT_ID n=1 の K 型が 337 -> 181 us)。TinyLlama は変化なし (Q4_K は nodp4a カーネルが受ける)。MUL_MAT_ID n>=8 の悪化は再計測でばらつきと確認。sweep_mmvq.sh のフックは削除済み (再 sweep するときは戻す) |
| 2 | cuda-graphs | CUDA graphs を cc 5.x で有効化 (nodp4a-port の env `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で計測できる) | tg | keep | cc 5.x で CUDA graphs を既定 ON (Pascal は env で opt-in のまま)。results/mmvq-params-full (graphs 無効の基準) 比で tg: TinyLlama +4.8%、Qwen3-8B Q4_0 +5.3% / Q4_K_M +2.8%、Qwen3-4B Q8_0 +5.4%、Qwen3.6-35B-A3B (4 GPU) +6.0%。pp +1.5-2.5% (35B は変化なし)。MUL_MAT_ID perf の悪化はこれまでと同じばらつき。途中で bench.sh の rsync が mtime を保つせいで再ビルドされない不具合を見つけて直した (235ab5353) |
| 3 | mmvq-fp32 | MMVQ の内積を FP32 FMA で行う経路 (重みを float に展開) | tg | revert | nodp4a の fp32 カーネルを Q4_0/Q8_0 に広げた (ブランチ m10/mmvq-fp32)。正しさ OK だが m=4096 k=14336 n=1 で q4_0 549 -> 753 us、q8_0 998 -> 1448 us と MMVQ (施策 1 の 2:4) より遅い。K 型は施策 0.5 で対応済み |
| 4 | fa-vec-q8 | 量子化 KV (q8_0) の FA vec を改善 | 長文 tg | keep (0.5 で移植済み) | nodp4a の FA デコードカーネル (q8_0 KV, GQA 4/8, D 128/256) を無効にした版 (ブランチ m10/fa-dec-off) と A/B。tg128@d4096 kv=q8_0: Qwen3-4B Q8_0 +17.6%、Qwen3-8B Q4_0 +15.3% / Q4_K_M +12.7%、Qwen3.6-35B-A3B +9.0%、TinyLlama (D=64 で対象外) +-0。results/fa-dec-q8-ab |
| 5 | mmid-batch | MoE の mmvq mmid 上限を Maxwell 用に引き上げ | MoE 小バッチ | keep | Maxwell で MUL_MAT_ID の MMVQ 上限を 8 に (MXFP4 / Q8_0 は従来値: 32 expert / m=2880 の mxfp4 n=8 が -12%、q8_0 も -5% だったため)。A/B (results/mmid-batch-ab): Qwen3.6-35B-A3B pp8 +28.4% (2 組とも +23-34%)、dense は変化なし。op perf: n=8 で q4_0 +35%、q6_K +39%、q4_K +16% など。正しさ OK |
| 14 | moe-profile | 35B-A3B tg の op 別プロファイルと 53 W 上限でのクロック確認 (Fable 案 4, 10)。診断 | MoE tg | done | 結果はメモ (2026-12-19 moe-profile) |
| 16 | mmv-nodp4a-ids | mmv-nodp4a を MUL_MAT_ID (ids、n=1) に対応させ、K 型 expert の tg を fp32 カーネルで (Fable 案、MoE tg +5-12% 推定) | MoE tg | keep | 1 トークンの MUL_MAT_ID (Q4_K / Q5_K) を mmv-nodp4a の mv_ids で計算。nb < 4 ではレーンの組を行ごとに分ける。Q6_K は MMVQ より 20% 遅いので対象外。A/B (results/mmv-nodp4a-ids-ab): Qwen3.6-35B-A3B tg128 +10.5% (2 組とも +9.4-11.7%)、他モデルは変化なし。op perf: Q4_K ids n=1 -13〜-15%。MUL_MAT_ID 1518 件 OK |
| 21 | mmv-nodp4a-sweep | mmv-nodp4a (mv_xs / mv_ids) の XS_ROWS_PER_WARP と XS_WARPS_PER_BLOCK を sweep。fp32 系は約 50 GB/s で頭打ちで、占有率 (256 スレッド + 共有メモリ) が原因の可能性 (Fable 計測後 1) | MoE tg、K 型 dense tg (+5-10% 推定) | revert | 一時フック (branch m10/mmv-nodp4a-sweep) で R x W を 15 通り sweep (GPU2、op perf)。今の R=4 / W=8 がどの形状でも最速か同等: q4_K 4096x4096 は 4,8 = 188 us に対し 2,8 = 205、4,4 = 271、1,8 = 263、4,2 = 520。mv_ids も 4,8 = 158 us が最速 (4,4 = 161、8,4 = 166)。ブロックを小さくすると遅くなり、占有率仮説は外れ。k=14336 は共有メモリに入らず mv 経路 (R=4, W=2) で、R/W に依らず約 650 us |
| 22 | bw-ceiling | 読み出し専用の帯域上限を測る (単純な読み出しカーネル)。68 GB/s 付近なら Q8_0 MMVQ のロード改善 (32 bit ロード + funnelshift) は見送り | 判断材料 | done | experiments/m10/tools/bw.cu (uint4 の __ldg 読み出し、512 MB)。GPU2 / GPU6 とも 76.1 GB/s で頭打ち (128 スレッド x 160 ブロック以上でほぼ到達)。今の到達率: Q8_0 MMVQ 63 GB/s = 83%、mmv-nodp4a Q4_K 51 GB/s = 67%、Q5_K k=14336 約 47 GB/s、Q6_K 約 42 GB/s。K 型 fp32 系の伸びしろの方が大きい |
| 23 | nodp4a-ceiling | mmv-nodp4a (K 型 fp32) が上限 76 GB/s の 67% で止まる理由を調べて詰める (命令数か、ロードの並びか)。Q4_K dense と mv_ids の両方に効く | K 型 dense tg、MoE tg | revert | Fable 計測後 2 の命令モデル (シフト系が律速) を q4_K で検証 (branch m10/nodp4a-ceiling、GPU2 op perf)。(a) シフトをマスクに置き換え x を 2 のべき乗で事前スケール: 正しさ OK、dense 4096x4096 186 -> 188 us、14336x4096 629 -> 634 (変化なし)、mv_ids 158 -> 149 (-6%、tg では約 1%)。(b) マスクしたニブルを 2^23 の仮数部に OR して引く (I2F なし): 704 us と 9% 遅く、上位ニブルが仮数部からはみ出して結果も誤り。命令モデルは外れで、fp32 方式の Q4_K は約 51 GB/s が実質の上限と判断 |
| 24 | q8-mmvq-load | Q8_0 MMVQ のロードを 32 bit 整列ロード + funnelshift にしてロード命令を減らす (今 63 GB/s、上限 76) | Q8_0 tg、35B tg (Q8_0 dense が 49%) | revert | branch m10/q8-mmvq-load。vec_dot_q8_0_q8_1 の重みを 32 bit 整列ロード 3 回 + funnelshift (Maxwell のみ)。正しさ OK。GPU2 op perf (q8_0 4096x14336): 分岐あり n=1 1003 -> 951 us (-5%) だが n=2/4/8 は +8/+37/+37% 遅い。分岐なし (w + (sh ? 2 : 1)) では n=1 -2.7%、n=2-8 は +0.5-5% 遅い。tg への効果は 1% 程度で採用基準に届かない |
| 18 | mmid-fp32-tile | 全 expert を 1 起動で処理する ids 対応カーネル (同期なし、mmid.cu の ggml_cuda_launch_mm_ids_helper を使う)。今の mm-nodp4a タイルは狭い N で遅い (BN=16 と 32 が同時間) ので、重みをレジスタで逆量子化する狭い N 専用カーネルとして作り、dense 2-32 列 (施策 10) も兼ねる。mmq (7) の結果が悪いときに着手。MoE pp の約 6 割が dense の 1/3 効率のソート経路と推定 (Fable 第 3 回) | MoE pp (+30-50% 推定) | revert | branch m10/mmid-fp32-tile。mm_ids_helper (タイル幅 8) + mvn の ids 版 (重みをレジスタで逆量子化、8 列の活性化を 4 super-block ずつ共有メモリへ) を MUL_MAT_ID のバッチ (Q4_K / Q5_K) に使い、同期なし。正しさ 1518 件 OK。速度 (GPU2、q4_K、128 expert m=768): R=4/WP=4 で n=32 5.5 -> 42.5 ms、n=512 29.6 -> 221 ms (8 倍遅い)。R=1/WP=32 で n=32 13.7 ms、n=512 66.6 ms (2.3-2.5 倍遅い)。原因は 1 タイルの活性化 (8 列 x k) を行ブロックの数 (768/32 = 24 回) だけ読み直すこと。直すには 1 ブロックが expert の全行を回るなどの作り直しが要り、工数 L。いったん保留 |
| 13 | sm-tensor | -sm tensor を 1 ボード 4 GPU で計測 (Fable 案 3)。dense (8B) が対象。A3B MoE には効かない見込み (下のメモ)。3 GPU 以上は NCCL 必須、量子化 KV 不可 | multi-GPU tg | keep (実行時オプション) | コード変更なし。GPU4-7、GGML_CUDA_ALLREDUCE=none (NCCL なしのビルド)、-fa 1 -r 3。Qwen3-8B Q4_K_M: pp512 66.9 -> 207.9、tg128 9.55 -> 25.04。Qwen3-4B Q8_0: pp512 121.2 -> 359.3、tg128 14.07 -> 27.43。Qwen3.6-35B-A3B (-r 2): pp512 89.9 -> 113.3、tg128 16.64 -> 20.55。perplexity (wikitext-2 test、-c 512 --chunks 20): 8B 10.9835 / 10.9833、35B 6.6353 / 6.6347 (layer / tensor) で一致。MoE にも効く (Fable と以前の経験に反する) |
| 25 | tp-p2p-nsys | -sm tensor: GGML_CUDA_P2P=1 を試す (同じ PLX 配下の peer copy、perplexity で確認) と、nsys の cuda_api_sum で N=4 / 15 のホスト発行の比率を測る (Fable: GPU を増やすと遅くなる主因は 1 スレッドが台数に比例した CUDA 呼び出しを発行すること) | -sm tensor | todo | |
| 28 | tp-nccl | NCCL をソースから sm_50 向けにビルドし (NVCC_GENCODE)、llama.cpp を NCCL ありで再ビルド。-sm tensor の N=4 / 8 で none 経路と速度・perplexity を比べる (ユーザ依頼) | -sm tensor | done (要注意) | NCCL v2.32.7 を NVCC_GENCODE=sm_50 でビルドでき、動いた (build-nccl、GGML_CUDA_ALLREDUCE=nccl)。35B-A3B tensor pp512 / tg128: N=4 118.7 / 26.9 (none 比 +4% / +10%)、N=8 123.1 / 26.7、N=12 120.0 / 23.4。N=15 の開始直後にサーバ本体と iLO がともに応答しなくなった (最後の iLO 値 471 W、3 秒ごと)。電源 1 系統での瞬間的な過負荷を疑う。results/sm-tensor-nccl |
| 29 | nccl-sweep | NCCL_DEBUG=INFO で転送路 (P2P / SHM) を確認し、NCCL_ALGO (Tree/Ring)、NCCL_PROTO (LL/Simple) を N=4 / 8 で sweep。電源 1 系統のあいだは N<=8 | -sm tensor | done | results/nccl-sweep。転送はボード内も含めすべて SHM/direct (P2P なし)。35B-A3B tensor pp512 / tg128 (-r 2): N=4 既定 118.9 / 26.9、LL 114.0 / 27.9、Simple 117.4 / 26.8、Ring 121.6 / 27.9、Tree 118.6 / 26.9、P2P_LEVEL=SYS 118.8 / 27.0。N=8 既定 121.3 / 26.6、**LL 118.8 / 31.5**、Simple 123.3 / 26.8、Ring 122.5 / 26.8、Tree 119.4 / 24.4、P2P_LEVEL=SYS 121.4 / 21.9。LL+Ring は N=4 103.9 / 23.4、N=8 86.5 / 25.3 と悪化。N=8 LL の PPL 5.8352 (元 5.8361)。最速は N=8 + NCCL_PROTO=LL (15 GPU layer の 16.7 に対し tg +89%) |
| 30 | mvxs-gs | dense の mv_xs に mv_ids と同じ GS (nb<4 でレーン組を行ごとに分ける) を入れる。tensor 分割で k=2048/N になると nb=2 でレーンが半分空転する。先に op perf (n=1、k=512/256、q8_0 と q4_K) で確認 | K 型 dense の tensor tg | revert | branch m10/mvxs-gs。op perf (n=1) は nb<4 で速くなった (q4_K 2048x256 22.1->10.3 us、8192x512 82.8->53.5、q5_K 2048x256 36.6->12.7)、nb>=4 は同じ。test-backend-ops 30 OK。モデル全体 (tensor N=4 NCCL、GPU 0-3、65C 以下に冷えてから交互 2 周) は差なし: UD 27.0/27.2 -> 27.1/27.0、v2 30.1/30.2 -> 30.1/30.0、8B 26.8/26.8 -> 26.7/26.7。results/mvxs-gs |
| 31 | spec-verify-cost | 投機の検証コスト c(n) = n / pp_n * tg を llama-bench -p 1,2,3,4,5,8 で測る (tensor N=4 NCCL_PROTO=LL と layer)。tensor の c(2) <= 1.4 かつ c(3) <= 1.7 なら 32 へ、c(2) >= 1.6 なら中止 (ユーザ提案、Fable 相談) | 判断材料 | todo | |
| 32 | spec-mtp | Qwen3.6-35B-A3B-MTP で --spec-type draft-mtp、K=0..3 を llama-server で計測 (code / prose / tool の 3 種 prompt、temp 0、256 token)。平均 +15% 以上で採用、+5% 未満で不採用 | tg (1 推論) | todo | 31 が go のとき |
| 33 | spec-overlap-poc | 別 GPU の小型ドラフト (Qwen3.5 0.8B 等、vocab 互換が条件) を先行させ、target の検証と重ねる PoC (PEARL 型、新 example 400-600 行)。先に 31 の c(n) と、llama-speculative-simple で小型ドラフトの受理率 a を測る。計測値は見込みの算出に使う (式 (E + p) / (c(k+1) + p))。2026-12-19 ユーザ指示で PoC は実装する (計測結果で中止しない)。最小版: greedy、1 seq、k=1-3、重ねなしとの A/B、出力が target 単体の greedy と一致すること | tg (1 推論) | todo | 31 の後。ユーザ指示で実施確定 |
| 26 | tp-star-allreduce | ggml_backend_cuda_comm_try_allreduce_butterfly に小さいテンソル用のスター型 allreduce (N-1 台から 1 台へコピー、足すカーネル 1 回、配り戻し) を実装。今の none 経路は ADD のたびにグラフ実行を通る | -sm tensor tg (+10-20% 推定) | drop | NCCL が動くので取り下げ (Fable 5 回目) |
| 27 | tp-issue-threads | meta backend の GPU ごとの発行を別スレッドに分ける (ggml-backend-meta.cpp の for j < n_backends) | -sm tensor の N>4 | todo | |
| 12 | pipeline-pp | layer split の pp を -b/-ub 縮小でパイプライン並列に。GGML_SCHED_MAX_COPIES 引き上げ (Fable 案 1, 2)。コード変更なしの計測から | multi-GPU pp | todo | |
| 7 | mmq | MMQ を Maxwell で有効化。Q4_K/Q5_K は mm-nodp4a に残す型別ゲートを付け、GGML_CUDA_DISABLE_GRAPHS=1 あり/なしの両方で正しさを確認 (上流 #34526 の sm_52 + MoE + graphs の不具合に注意)。まず MoE 限定 (mmq.cu の `cc >= PASCAL && n_experts > 0` の cc 条件を外す 1 行) で試す。ids ヘルパ経由で同期なし (Fable 深掘り 1) | MoE pp | todo | |
| 9 | mm-nodp4a-types | mm-nodp4a (9-256 列) を Q6_K / Q8_0 / Q4_0 に広げる (Fable 案 6) | MoE pp、小バッチ | todo | |
| 10 | fewcol-fp32 | 2-8 列用の fp32 カーネルを Q4_0 / Q8_0 に (Fable 案 7)。評価は -np / pp4,pp8 | 並列スロット、投機デコード | todo | |
| 11 | mmnodp4a-maxn | mm_nodp4a::MAX_N (256) の sweep (Fable 案 8) | 1 GPU pp512 | todo | |
| 17 | mmid-params | MUL_MAT_ID の形状 (m=768 x 8 expert) で MMVQ パラメータを再 sweep | MoE tg | todo | |
| 15 | mmid-nodp4a | (18 に統合予定) MUL_MAT_ID のソート経路を mm-nodp4a 版に置き換え、同期を消す (Fable 案 9、工数大) | MoE pp | todo | |
| 8 | dp4a-sw | ソフト DP4A の命令列の改善 | tg | todo | |
| 19 | lm-head | 出力層 (lm_head) の型を確認し、Q6_K なら mmv-nodp4a の Q6_K を詰める (42 -> 51 GB/s 目標)。出力層だけ Q4_K に再量子化する運用も比較 (Fable 深掘り 1) | tg (+3-6% 推定) | done | results/requant-35b。下のメモ (2026-12-19 requant) |
| 20 | mmvq-ncols-sweep | Maxwell 表の ncols_dst 2-8 (今は既定の 4/2 warps) を sweep。mmid-batch と並列スロットに効く (Fable 深掘り 2) | 小バッチ、MoE pp8 | todo | |
| 6 | fusion | MMVQ fusion を cc 5.x で有効化。ただし K 型 dense の n=1 は nodp4a 経路 (`!fusion` 条件) を失うので、cc 5.x では MUL_MAT_ID か非 K 型に限る | tg | todo | |

## メモ

- 2026-12-20 v2 (Q8_0 dense を Q4_K にした再量子化版) は NCCL tensor N=4 で pp512 119.0 / tg128 30.1 (元のモデル 118.9 / 27.0、tg +11%)。none 経路での v2 の低下 (84.6 / 21.2) は none 経路の問題だった。PPL は 5.8778 (元 5.8361、+0.7%)。NCCL tensor で運用するなら v2 の型構成が候補 (正規の量子化で作り直すのが前提)
- 2026-12-20 #30 の計測で、待機中の GPU 0/1 は 59-62C あり、続けて計測すると 86C に達して tg が 27 -> 21 に落ちた。A/B は 65C 以下に冷えるのを待って交互に行う

- 2026-12-19 Fable 5 回目 (「もうこれ以上無い」): NCCL は allreduce を ncclGroupStart / ncclAllReduce x N / ncclGroupEnd で出すので、none 経路 (N=8 で 1 回 150 前後の CUDA 呼び出し) よりホスト発行が大幅に少ない。最適 N は 4 (電力あたり) か 8 (pp +4%)、N>8 の利点は無い。15 GPU の電源断は定常電力では説明できず、ncclCommInitAll の全 rank 同時初期化や NCCL カーネルの spin による瞬間負荷と、PSU 保護停止を疑う。1 系統のあいだは NCCL を N<=8 に制限し、多 GPU では nvidia-smi dmon -s p -d 1 で GPU 別電力を 1 秒周期で記録する。iLO ログ: 2026-12-19 21:45 JST に iLO の時計がリセットされ「Server power restored」「Server reset」(全給電の喪失と自動復帰)

- 2026-12-19 requant (ユーザ依頼、Qwen3.6-35B-A3B、GPU4-7、-r 3、ppl は wikitext-2 test -c 512 --chunks 40 -sm tensor): llama-quantize --allow-requantize --tensor-type-file で全テンソルの型を明示し (同じ型はコピー)、一部だけ変更。Q8_0 から再量子化、imatrix なしなので正規の量子化より精度は悪めに出うる。pp512 / tg128 (tensor), pp512 / tg128 (layer), PPL: 元 113.2 / 24.46, 97.7 / 16.71, 5.8361。v1 (出力層だけ Q4_K) 113.4 / 25.05, 99.5 / 17.72, 5.8651 (+0.5%)。v2 (Q8_0 の dense 251 個を Q4_K) 84.6 / 21.15, 70.2 / 18.97, 5.8778。v3 (同 Q5_K、出力層は Q4_K) 83.9 / 22.35, 75.8 / 18.26, 5.8855。v1 は tg +2.4% (tensor) / +6% (layer) で ppl +0.5%。v2/v3 は dense が K 型になり pp が -25% (原因は未確認。Fable 5 回目の指摘では pp512 は N=512 > MAX_N 256 なので mm_nodp4a タイルには入らず、K 型も dequant + cuBLAS のはず。-ub 256 / 512 の比較で切り分け)、tensor の tg も落ちるので不採用。1 回目は F32 の ssm_alpha/beta (60 個) を型指定から漏らして Q4_K にしてしまい、v1 が pp 83 まで落ちた (破棄して作り直し)

- 2026-12-19 Fable (ユーザ依頼): -sm tensor が GPU を増やすほど遅くなる件。GGML_CUDA_ALLREDUCE=none は meta backend の allreduce_fallback (バタフライ、2 のべき乗でない N は足し込みと書き戻しが増える)。1 トークン 80-120 回の allreduce で、各回 GPU ごとにコピー 2-3 回と ADD グラフ 2-3 回を 1 スレッドが発行する。N=4 で 41 ms、N=15 で 70 ms/token、1 台増えるごとに約 2.6 ms 増え、ホストの発行が主因とみる。expert (n_ff_exp 512) は K 型の分割粒度 256 で 2 台にしか割れない。運用の最善は 4 GPU の tensor をボードごとに別インスタンスで動かすこと。25-27 を追加

- 2026-12-19 sm-tensor の GPU 数 ramp (Qwen3.6-35B-A3B、m10-opt 2fe5c3a97、GGML_CUDA_ALLREDUCE=none、-r 2、tools/ramp.sh で iLO 電力と GPU 温度を監視、results/sm-tensor-ramp): tensor の pp512 / tg128 / 最大電力 = 4 GPU 113.7 / 24.4 / 391 W、6: 108.3 / 22.3 / 410、8: 106.2 / 19.5 / 449、10: 105.9 / 18.8 / 486、12: 103.6 / 16.8 / 525、15: 101.4 / 14.3 / 566 W。layer は 4 GPU 100.6 / 16.6、15 GPU 99.5 / 16.7 (574 W)。tensor 4 GPU はボード 0-3 / 4-7 / 8-11 で tg 24.4 / 24.4 / 24.6 と揃う (先の 20.55 は外れ値)。35B は 4 GPU tensor が最速 (15 GPU layer 比 tg +46%、pp +14%)。GPU を増やすと allreduce が増えて遅くなる。電源 1 系統でも 15 GPU で 574 W までで、800 W に余裕あり

- 2026-12-19 Fable 計測後 1 (「深掘りの余地: なし」): 小 op の固定費は約 5% で、tg の主役は Q8_0 dense (49%) と Q5_K down (21%)。pp512 で expert 経路は約 31% (前回推定 6 割の半分) なので 18 と 7 の期待値を下げ、7 (MoE 限定 MMQ) はこのモデルでは expert が Q4_K/Q5_K なのでほぼ 0 として後ろへ。fusion (6) は mv_ids と排他で +1% 未満なので最後へ。Q8_0 dense の pp は逆量子化 + SGEMM のままが妥当 (9 はこのモデルに効かない)。GDN の pp はトークン順次カーネルで、fp32 チャンク版は工数 L なので見送り。量子化の選び直し (出力層 Q4_K、dense が K 型の GGUF、tg +5-20%) と MoE で -ub 2048 (pp +22% 実測) は運用の判断なのでユーザに報告する。mv_ids には src0 の 16 byte 整列検査を足す

- 2026-12-19 moe-profile (35B-A3B、4 GPU、m10-opt = mmid-batch 時点): 寸法は 40 層 (GDN 30 + attention 10)、256 expert / 8 使用、n_ff_exp 512、hidden 2048、vocab 248320。型: expert gate/up は Q4_K、down は Q5_K (4 層は Q6_K)、attention・GDN・shared expert・output・token_embd はすべて Q8_0、router と ssm_alpha/beta は F32。
  - tg (nsys、graphs off、1 トークン約 65 ms、約 1480 カーネル): Q8_0 dense MMVQ 49% (約 32 ms、約 2.0 GB/token で 63 GB/s)、Q5_K expert down (MMVQ ids、k=512 で small_k、1 warp 32 レーン中 8 レーンしか働かない) 21% (13.8 ms、15 GB/s)、Q4_K expert gate/up 13% (43 GB/s)、GDN 4%、F32 mul_mat_vec_f 3%、Q6_K down 2%、quantize_q8_1 1.4%、他の小 op 約 5%。CUDA graphs は効いている (252 回再利用、warmup reset 4 回)
  - pp2048 の -ub sweep: 256 = 82.0、512 = 96.8、1024 = 109.4、2048 = 117.7 t/s。expert あたりの列数で律速、MoE で -ub を下げる 12 (pipeline-pp) は逆効果なので 13 の後ろに下げた (dense 専用)
  - pp512 (nsys): cuBLAS sgemm (Q8_0 dense を dequantize して SGEMM) 31%、mm_nodp4a の expert タイル計 約 27%、GDN 6.6%、dequantize q8_0 4.5%、get_rows 3.7%、FA 2.1%
  - 判断: tg は 16 (mmv-nodp4a-ids) を最優先に繰り上げ。次の伸びしろは Q8_0 dense (49%、帯域の 76%) と MoE pp (MMQ 7)
  - 既知の問題 (施策前から): test-backend-ops -o MUL_MAT が m10-opt でも GGML_ASSERT(convert_func != nullptr) (ggml-cuda.cu:1980、cuBLAS 経路) で落ちる。nvfp4 型など。MUL_MAT の正しさ確認は落ちる箇所の手前まで (1139 件 OK) で比べる

- 2026-12-19: ユーザ許可: 計測が進んだら (特に moe-profile、MoE 限定 MMQ の結果が出たら) Fable に深掘りを再依頼してよい。Claude の判断で最大 3 回 (使用回数: 2/3、1 回目は moe-profile、2 回目は帯域上限と R/W sweep の結果で依頼)

- 2026-12-19: Fable 深掘り 2 (「深掘りの余地: なし」で調査は終了): MMQ は cc 5.0 で pascal_older 設定に落ち、48 KB の共有メモリにも収まり、コードの抜けは無い。ソフト DP4A でも MoE の Q4_0/Q8_0/Q6_K は今のソート経路の 1.3-3 倍の見込み、Q4_K は同等以下。mxfp4 (32 expert, m=2880) の n=8 退行は「expert 数が少なく行列が大きいとソート経路が列をまとめられる」ためで実在 (再計測でも -12%)。GDN 層の主要部は既に融合済み、1 トークン約 1200 カーネルと推定 (前回の 1600-2000 は過大)。moe-profile では matvec の固定費か小 op かを見る (GGML_SCHED_DEBUG=2 でノード列も取れる)

- 2026-12-19: Fable 深掘り 1: #18 は mm-nodp4a タイルの流用だと今のソート経路 +20% 程度にとどまる (BN=16/32 が共有メモリで占有率不足)。先に 1 行変更で試せる MoE 限定 MMQ (7) を 14 の直後に移した。moe-profile では -p 2048 -ub 256,512,1024,2048 の sweep も取る (ub が大きいほど速ければ MoE で -ub を下げるパイプライン案は逆効果)。fusion のゲートは「cc 5.x で MUL_MAT かつ Q4_K/Q5_K/Q6_K のときだけ融合しない」、nodp4a の適用条件を共通関数にする。lm_head (推定 tg の約 15%) を 19 として追加

- 2026-12-19: ユーザから「施策の順番の変更は Claude の判断でよい」と許可を得た。Fable 第 3 回を踏まえ 14 -> 12 -> 18 -> 16 -> 6 -> 13 -> 9 -> 10 -> 11 -> 17 -> 15 -> 7 -> 8 にした (MoE pp の伸びしろが最大、fusion は型の制限が要り利得小)

- 2026-12-19: Fable 第 3 回: (1) 35B-A3B は 256 expert / n_ff_exp 512 / 40 層と推定 (要 gguf_dump 確認)。tg 65 ms の内訳推定: expert matvec 20 ms、dense matvec 14 ms、lm_head 7-9 ms、小 op 固定費 24 ms (1 トークン 1600-2000 カーネル)。(2) fusion を単純に有効化すると K 型 dense が nodp4a を外れて退行する。(3) MUL_MAT_ID のバッチ経路は dense SGEMM の 20-47% の効率 (perf ログで確定)、pp512 の約 6 割と推定。(4) dmon で 1 GPU 連続負荷の pclk は平均約 1060 MHz、1202 MHz は出ない (電力上限 53 W)。4 GPU の 35B は約 1137 MHz。(5) moe-profile では gguf_dump、GGML_CUDA_GRAPH_DEBUG の warmup reset 回数、nsys/nvprof のカーネル数、-b/-ub sweep を測る

- 2026-12-19: Fable の追加調査 (-sm tensor と MoE): -sm tensor は expert を AXIS_1/AXIS_0 で全 GPU に薄く割り (expert 並列ではない)、層あたり 2-3 回の allreduce (1 トークン 80-150 回、レイテンシ律速) と router 等の重複起動が乗る。K 量子化の n_ff_exp=768 は最大 3 分割。35B-A3B の tg 67 ms/token のうち重み読みは約 48%、残りは起動・小 op・同期と推定され、-sm tensor では得にならない見込み。MoE には fusion (gate/up 融合と shared expert 融合が Maxwell で無効) が主要施策、次に ids 対応 nodp4a matvec、同期なし MUL_MAT_ID (MoE pp のパイプライン化の前提)。expert 並列、-ot による分散、GPU 数の増加は勧めない

- 2026-12-19: ユーザ了承で 16 mmv-nodp4a-ids を 14 moe-profile の直後に繰り上げた
- 2026-12-19: ユーザ了承のうえ順序を入れ替えた: 6 fusion -> 14 moe-profile -> 12 pipeline-pp -> 13 sm-tensor -> 7 mmq -> 8 dp4a-sw -> 9 -> 10 -> 11 -> 15。施策表は上から順に進める

- 2026-12-19: Fable に追加施策を相談。見立て: dp4a-sw は +10-15% が上限で見込み薄、mmq は dense pp に効かず MoE ソート経路の回避だけが価値 (mmid-nodp4a のほうが Maxwell 向き)、fusion は +0-3%。最大の伸びしろは複数 GPU の並列化 (pipeline-pp, sm-tensor)

- 2026-12-13: ユーザから [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT) を教えてもらった。02 は施策 2 (graphs, `GGML_CUDA_GRAPHS_PRE_VOLTA=1` で opt-in)、3 (mmvq-fp32 相当)、4 (fa-vec-q8 相当) を含む。移植を先に評価し、3 と 4 はその結果で要否を決める。03 (recurrent fusion) と 05 (H2D staging) も後で候補にする
- mmvq-params (施策 1) は 02 が扱わない型 (Q4_0, Q8_0, IQ など) 向けに続ける。sweep 用の一時コードは m10/mmvq-params に WIP commit 済み (`experiments/m10/sweep_mmvq.sh`)

- 1 GPU の計測は GPU2 (GPU0 は熱い)、4 GPU は GPU4-7 を使う
- 正しさテストの MUL_MAT は nvfp4 と非連続ケースを除外している (既存の不具合で abort するため。基準レポート参照)
