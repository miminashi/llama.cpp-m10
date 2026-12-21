# expert-axis-split: -sm tensor で *_exps を expert 軸 (axis 2) に分割する設計

- 日時: 2026-12-21 13:55 - 14:10 (JST)
- branch: m10/expert-axis-split (m10-opt 7e1ea62b4 から)
- 状態: 実装済み (この branch のコード)、GPU での検証は未実施 (GPU 0-7 は施策 44/45 が使用中)。CUDA 部分は未コンパイル (サーバの CPU を使うと 44/45 の計測を乱すため)。meta / llama-model は g++ -fsyntax-only で確認済み

## 1. 現状の分割と、その理由

### 35B-A3B (qwen35moe) で実際に起きていること

GGUF ヘッダ (Qwen3.6-35B-A3B-UD-Q4_K_XL) から:

| tensor | shape | type | 分割軸 | granularity | 分割数 |
|---|---|---|---|---|---|
| ffn_gate_exps / ffn_up_exps | [2048, 512, 256] | Q4_K | axis 1 (n_ff) | down に合わせる | 2 |
| ffn_down_exps | [512, 2048, 256] | Q5_K | axis 0 (n_ff) | lcm(256, 128) = 256 | 2 |
| ffn_*_shexp | [2048, 512] / [512, 2048] | Q8_0 | n_ff | lcm(32, 128) = 128 | 4 |
| attn_q / k / v (10 層) | n_head 16、n_head_kv 2 | Q8_0 | head | 1 kv head = 2048 列 | 2 |
| GDN qkv / gate / out (30 層) | 16 k-head | Q8_0 | head | 128 | 8 |

- `llama_meta_device_get_split_state` (src/llama-model.cpp) は *_exps を dense FFN と同じ規則で分割する: gate/up は axis 1、down は axis 0、どちらも n_ff 軸。granularity は down の量子化ブロック (Q5_K の 256) で決まる。n_ff_exp = 512 なので 2 つにしか切れず、1 層の expert FFN は 2 GPU だけが計算する (rotation で層ごとに GPU は替わる)。N=4 でも N=8 でも同じ
- down の Q5_K ブロック (行方向 256 要素) より細かくは切れないので、granularity を下げる手はない (再量子化しない限り)

### upstream がこの方式を選んだ理由 (PR #19378 と実装からの推定)

- PR 本文とコメントに expert 分割の議論は無い (`gh pr view 19378 --comments` を検索)
- meta backend は「static な graph から各 tensor の split state を推論する」設計で、状態は axis 0-3 / MIRRORED / PARTIAL / NONE だけ。expert 分割は「どの行が有効かが ids (実行時のデータ) で決まる」状態で、この枠に入らない。n_ff 分割なら dense FFN と同じ規則で、MUL_MAT_ID 用の特別扱い無しで済む
- n_ff 分割は計算量が routing に依存せず、どのデバイスも同じ量 (負荷が静的に均等)。結果も routing の偏りに依存しない
- 対象の GPU / モデルでは n_ff_exp が大きく (768-2048)、GPU 数も少ない (2-4) ので、n_ff 分割で十分に全 GPU に行き渡る想定。512 / 256 = 2 分割になるのは、量子化ブロックが大きくて GPU が多い M10 x 8 の特殊な組み合わせ
- 決定性: どちらの方式でも、決まった N、決まった allreduce なら結果は決まる。expert 分割では expert の和の一部が allreduce の中に移るので、n_ff 分割とビット一致はしない

## 2. 時間配分の見積り (新しい計測なし)

- tp-p2p-nsys は tg だけで、pp512 のプロファイルは無い。kernel は graph 内なので個別の時間も取れていない。以下は計算量と既存の A/B 値からの推定
- 1 token あたりの計算量 (重みの要素数、1 層あたり): routed expert 8 x 3 x 2048 x 512 = 25.2 M、shexp 3.1 M、router 0.5 M、GDN 33.6 M、attention 27.3 M。40 層 (GDN 30、attention 10) の合計は routed 1.007 G、shexp 0.126 G、GDN 1.008 G、attention 0.273 G、router 0.021 G、output 0.508 G
- N=8 で各層の最も忙しい GPU の量を足すと (クリティカルパス): routed 504 M (2 GPU で半分ずつ)、attention 137 M (2 GPU)、GDN 126 M (8 GPU)、output 64 M、shexp 32 M (4 GPU)、router 21 M。合計 882 M のうち **routed expert が 57%**、attention 15%、GDN 14%
- 実測との整合: flat-allreduce の A/B で pp512 は N=4 で約 170 t/s、N=8 で約 187 t/s。T = C + S/N で当てはめると C = 4.8 ms/token、S/8 = 0.53 ms/token で、N に依存しない部分が 9 割。計算量モデルでも N に依存しない部分 (routed + attention + shexp + router) は 79% で、傾向は合う (残りは allreduce と、MUL_MAT_ID の sorted path のホスト同期と expert ごとの起動)
- expert 分割後: routed のクリティカルパスは 1.007 G / N x k (k は routing の偏りによる最大 / 平均。pp512 では 4096 個の割り当てを 8 GPU に分けるので k = 1.2-1.5 程度と想定)。N=8 で 504 M -> 150-190 M
- 見込み: pp512 は N=8 で +30-70%、N=4 で +10-25%。tg はほぼ変化なし (-3 から +3%): 1 token の 8 expert が各 GPU に 0-3 個ずつ散るので、最も重い GPU の読み出しは「8 expert の半分 = 4 expert 分」から「約 3 expert 分」に減るが、tg は allreduce と起動のオーバーヘッドが主
- MUL_MAT_ID の sorted path (M10 の pp で使う、ホスト同期あり) は、GPU ごとの expert ループが 256 -> 32 (N=8) に減る。起動回数も減るので、計算量の見積り以上に効く可能性がある

## 3. 実装 (この branch、約 200 行)

有効化は環境変数 `LLAMA_SPLIT_EXPERTS=1` (既定は無効で、従来の n_ff 分割)。

1. src/llama-model.cpp (+33 行)
   - `ffn_(up|gate|down|gate_up)_exps.weight` を `GGML_BACKEND_SPLIT_AXIS_2`、granularity 1、segment 1 つで分割する。層の rotation はそのまま
   - 同じ層に `*_exps.bias` / `*_exps.scale` があるときは使わない (それらは global な expert id で引くので非対応)
2. ggml/src/ggml-backend-meta.cpp (+90 行)
   - split state: `MUL_MAT_ID(src0 = axis 2, src1 = MIRRORED)` -> PARTIAL (assume_sync では MIRRORED)。各デバイスは自分の expert の行だけ計算し、他の行は 0。gate/up の出力も down の出力も、デバイスの和が正しい値になるので PARTIAL の意味として正しい
   - `init_tensor_impl`: デバイス j の simple tensor の op_params[14] = 1、op_params[15] = その GPU の先頭 expert 番号 (デバイス順に ne[2] を積算。set_tensor もデバイス順にデータを並べるので、rotation があっても合う)
   - `get_i_delayed_branch`: 起点が expert 分割の MUL_MAT_ID なら、隣の gate/up、それらだけを読む GLU / UNARY / MUL / SCALE / VIEW、down の MUL_MAT_ID (src1 がその連鎖) までをたどる。途中の各 tensor の使用回数が連鎖内で尽きていれば down に飛び、そこから既存の処理 (重みの MUL、view + ADD による expert の和、shexp との ADD) に続ける。**allreduce の回数は今と同じ (FFN ごとに 1 回)**
   - 型が合わない場合は何もしない (node i で allreduce)。そのときも結果は正しい: gate/up の 0 行が allreduce で埋まり、全 GPU で GLU を計算して、down が PARTIAL になる。allreduce が FFN あたり 3 回に増えるだけ
3. ggml/src/ggml-impl.h (+4 行): `GGML_MUL_MAT_ID_PARAM_EXPERT_SPLIT` (14)、`GGML_MUL_MAT_ID_PARAM_EXPERT_OFFSET` (15)
4. CUDA (+75 行)
   - mmid.cu `ggml_cuda_mmid_local_ids`: op_params[14] が立っていれば、ids を pool の一時バッファへ写す小さなカーネルを起動する (local = id - offset、範囲外は -1)。一時 tensor を返す
   - id -1 は upstream d27064223 (#33618) からすべての MUL_MAT_ID 経路 (MMVQ / MMVF / MMQ / MMF / mmq-few / sorted fallback) で「その slot の出力行を 0 にする」。そのためカーネル側の変更は不要
   - 呼ぶ場所: `ggml_cuda_mul_mat_id` の先頭と、fusion.cu で ids を直接カーネルに渡す 4 か所 (shared expert 融合、gate/up/GLU 融合 2 種、bias 融合)。融合では、実際に起動するときだけ写す
   - CUDA graph: 写しは同じ stream 上のカーネルなので graph に入る。offset は op_params の定数で、per-device graph ごとに固定

規模: 7 ファイル、+196 / -9 行 (`git diff --stat`)。

## 4. リスクと未確認点

- **負荷の偏り**: routing が偏ると、最も忙しい GPU がボトルネックになる。tg では 1 token の 8 expert が 1 GPU に 3-4 個集まると、その GPU は今 (4 expert 分) と同程度。pp では平均化される。`--tensor-split` では動的な偏りは直せない
- **sorted path**: 各 GPU で ids をホストに読む同期は残る (施策 36 と同じ)。所有しない slot (-1) はホストのソートで飛ばす (既存コード)
- **meta の「嘘」の状態**: gate/up と GLU は assume_sync の目では MIRRORED と扱われるが、実際は 0 行入りのデバイスごとの値。読むのが down だけなら問題ない。eval-callback などで途中の tensor を読むと値が違う (デバッグ用途だけの問題)
- **融合**: gate/up/GLU の MMVQ 融合と shared expert 融合は、写した ids で動く。ADD_ID (expert bias) は非対応 (llama-model で除外)。scale (NVFP4 など) も除外
- **数値**: expert の和の一部が allreduce (rank 順の固定順) に移るので、PPL は従来の分割とビット一致しない。誤差の範囲で一致することを確認する必要がある
- **他のモデル**: 有効化は env のみ。gate_up_exps 融合のモデル (gate_up は 1 つの MUL_MAT_ID と 2 つの VIEW) も連鎖の判定 (VIEW) で通る想定だが未検証
- **メモリ**: expert 重みの合計は同じ。層ごとの rotation で GPU 間の偏りは今と同程度。allreduce 用の tmp は既存のまま (down の [n_embd, n_used, n_tokens] で既に最大)

## 5. 検証計画 (GPU が空いたら)

1. ビルド (~/llama.cpp-m10-t にこの branch)、test-backend-ops -o MUL_MAT_ID (id -1 のケースを含む既存テスト) が CUDA で通ること
2. 正しさ: 35B、wikitext 20 chunks、-sm tensor、N=2 / 4 / 8 で `LLAMA_SPLIT_EXPERTS=0` と `=1` の PPL を比べる (誤差内で一致すること)。ub 8 (MMVQ 経路) と ub 512 (sorted path) の両方。`GGML_META_DEBUG=1` で、allreduce の回数が FFN あたり 1 回のままであることも確認する (n_subgraphs が変わらないこと)
3. 長い tg (-n 512) でハングとクラッシュがないこと
4. A/B: base m10-opt 7e1ea62b4 vs new (`LLAMA_SPLIT_EXPERTS=1`)、交互 2 ラウンド、65 C 以下で開始、90 C で中止。tensor N=4 / N=8 の pp512 / tg128 に加え、pp2-8 (verify バッチ) も
5. keep 条件: pp512 N=8 で +10% 以上、tg -3% 以内。効いた場合は既定化 (N >= 4 かつ n_ff_exp / granularity < N のとき自動) を検討する
