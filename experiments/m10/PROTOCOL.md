# Tesla M10 最適化実験の手順書

自律的に施策を順に試すための手順。進捗と状態は [STATE.md](STATE.md) に書く。会話が要約されても続けられるように、判断に必要なことは全て STATE.md に残す。

## 対象と前提

- GPU サーバ: t120h-m10 (Tesla M10 x16, cc 5.0)。電源ユニットは 2 台 (800W x 2、2026-12-20 から)。多 GPU では段階的に増やし電力を記録する
- 基準レポート: [report/2026-12-13_195652_m10_maxwell_baseline.md](../../report/2026-12-13_195652_m10_maxwell_baseline.md)
- 作業ブランチ: `m10-opt` (施策を keep したものが積み上がる)。施策ごとに `m10/<id>` ブランチを切る

## 1 施策の流れ

1. STATE.md の施策表から、status が `todo` の一番上を選び `running` にする
2. `git switch -c m10/<id> m10-opt`
3. 実装する。変更は小さく、1 施策 1 論点にする。ggml-cuda の既存パターンに従う。cc 5.x 以外の経路は変えない (`__CUDA_ARCH__ < 600` / `cc < GGML_CUDA_CC_PASCAL` で囲む)
4. `git commit` (確認不要。CLAUDE.md の例外ルール)
5. `experiments/m10/bench.sh <id> quick` (正しさ + op perf、GPU2) と、`experiments/m10/ab.sh <id> m10-opt` (llama-bench の対比較) を実行する。時間がかかるので run_in_background で動かし、完了通知を待つ
   - ab.sh は base (git ref) と作業ツリーを同じ GPU で交互に測る (1 GPU: GPU2/6/10/14 の 4 枚、4 GPU: GPU4-7 と 12-15)。GPU ごとの比 B/A を出すので、GPU の個体差が消える
   - 引数を変えるときは `AB_ARGS="-ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 4096"` のように渡す。`AB_SKIP4=1` で 4 GPU を省く
   - ab.sh の実行中に ab.sh / remote_ab.sh を編集しない (bash が途中から読み直して壊れる)。スクラッチにコピーして実行するとよい
   - 1 ボードで GPU を 3 枚同時に回すと 90°C を超える。同時に回すのは 1 ボード 1 枚まで (4 GPU 計測は除く)
6. `python3 -I experiments/m10/summarize.py experiments/m10/results/<id> experiments/m10/results/<base>` で base と比べる。base は直前に keep した結果 (STATE.md の `current_base`)
7. 判定 (下記) して、keep なら `git switch m10-opt && git merge --ff-only m10/<id>`、`current_base` を `<id>` にする。revert ならブランチはそのまま残して `git switch m10-opt`
8. STATE.md の施策表に結果 (主な数値、keep/revert、理由 1 行) を書いて commit する
9. 次の施策へ。新しく思いついた施策は施策表に `todo` で足す。施策の順番は、計測や調査の結果に応じて Claude の判断で入れ替えてよい (ユーザ許可済み)。入れ替えたら理由を STATE.md のメモに書く

## 判定基準

- **必須**: bench.sh の exit code が 0 (ビルド成功、正しさテスト全件 OK、温度で中断していない)
- **keep**: 狙った指標が +3% 以上、かつ改善幅が base の標準偏差の 2 倍以上。ほかの指標で -3% を超える悪化が無い
  - ab.sh の結果では: 狙った指標の B/A 中央値が +3% 以上で、全 GPU で B/A > 0。ほかの指標の中央値が -3% を超えて悪化していない
  - op perf の MUL_MAT_ID は run ごとに +-10-20% ぶれる。悪化に見えたら同じケースを数回測り直して判断する
- **revert**: 上を満たさない。ただし狙った指標が +1-3% で悪化が無いものは `marginal` として記録し、まとめて再評価してよい
- 正しさテストが落ちたら、直して再計測するのは 2 回まで。だめなら revert

## 安全柵

- GPU が 90°C を超えたら remote_bench.sh が計測を止める (exit 3)。2 回続いたら施策を止めて STATE.md に記録し、ユーザに知らせる
- 電源操作は `experiments/m10/pause.sh` / `resume.sh` を使う。resume.sh が Power On Fault などで失敗したら (exit 1)、再試行せずに止めて知らせる (電源ユニット故障の前例がある)
- 他人の llama-server が動いていたら止めない。pause.sh は exit 2 で電源を落とさない
- t120h-p100 など他のサーバには触れない
- `git push`、PR、issue、外部への投稿はしない
- master ブランチには commit しない

## 日次レポート

- 2026-12-23 ユーザ指示: 作業した日は 1 日 1 本、22 時ころに CLAUDE.md のルールでレポートを書く (前回の日次レポート以降の成果)。作業しなかった日は書かない。最終レポートは別に書く

## 中断と再開

- ユーザが「中断して」と言ったら:
  1. 走っている bench を止める (run_in_background のタスクを止める)
  2. `experiments/m10/pause.sh` (ジョブ停止 -> ロック解放 -> 電源 OFF)
  3. STATE.md の `status` を `paused` にし、途中の施策と次にやることを書いて commit
  4. 「PAUSED」と報告する (これで /goal の条件が満たされて止まる)
  - 2026-12-19 ユーザ指示: 「中断してください」は GPU の走行の中断と t120h-m10 のシャットダウンだけを意味する。GPU を使わない作業 (コードを書く、レポート、Fable への相談など) は続ける。サブエージェントが GPU を使っているときは、それも止めるよう伝える
- ユーザが「再開して」と言ったら、または /goal を起動したときに STATE.md が `paused` なら:
  1. `experiments/m10/resume.sh` (電源 ON -> SSH 待ち -> ロック -> GPU 確認)
  2. STATE.md の `status` を `running` にして、書いてある「次にやること」から続ける
  3. 自律的に続けてほしいときは、ユーザが下の /goal を入力する

## /goal の文面

```
/goal experiments/m10/PROTOCOL.md に従って experiments/m10/STATE.md の施策表を上から順に試す。次のどれかを満たしたら終わり: (a) 施策表に todo が残っておらず、結果を report/ に新しいレポートとしてまとめて commit した、(b) ユーザの指示で中断し、STATE.md を paused にして「PAUSED」と報告した、(c) 安全柵に当たって止まり、理由を報告した、(d) 60 ターン経過した
```

## 長い文脈のゴール (2026-12-25 ユーザ決定、2026-12-26 達成)

- 長い文脈でのコード作業を速くする。ほかの速度は今より遅くしない。達しなければ、実稼働 72 時間 (中断中を除く) で終わる
- 実稼働時間は `experiments/m10/worktime.sh` で数える。/goal の開始時と「再開」で `start`、「中断」と終了時に `stop`。施策を 1 件終えるごとに `show` の出力を示す
- 基準値は results/deep-baseline。/goal の最初に、同じビルドを下の GPU の組で 3 巡測り直し、判定にはその値を使う
- 深い文脈の計測は GPU 2,3,5,6,7,12,13,14 (3 ボード)。32k 以上の文脈を連続処理で作ると 90 °C を超えることがあるので、休みを挟むか、保存した KV を読み込む
- このゴールの作業中に限り、`m10-opt` への commit は確認なしで `origin` に push してよい (2026-12-25 ユーザ許可)。push の前に差分に機密情報 (パスワード、トークン、内部 IP、個人情報) がないか確認する。ほかのブランチ、force push、PR・issue は引き続き確認する

```
/goal experiments/m10/PROTOCOL.md の「長い文脈のゴール」に従って最適化を続ける。モデルは Qwen3.6-35B-A3B UD-Q4_K_XL、8 GPU の tensor 分割に固定。次のどれかで終わり: (a) 基準ビルドと交互に 3 巡以上測った平均で、文脈 32k の pp512 が 200 t/s 以上かつ tg128 が 38 t/s 以上、文脈なしの pp512 と tg128 が基準の 99% 以上、layer 分割基準の mean KLD が 0.004 以下、全 op テストの FAIL が増えていないことを計測結果で示し、レポートを commit した、(b) worktime.sh の実稼働時間が 72 時間に達し、そこまでの結果と残る律速をレポートにまとめて commit した、(c) ユーザの指示で中断し、STATE.md を paused にして「PAUSED」と報告した、(d) 安全柵に当たって続けられなくなり、理由を報告した
```

## 長い文脈のゴール 2 (2026-12-26 ユーザ決定)

- **結果 (2026-12-26): 実稼働 3.87 時間で条件 (a) を達成。** report/2026-12-26_183424_m10_long_context_pp.md
- 長い文脈のプロンプト処理を速くする。生成と文脈なしの速度は今より遅くしない。達しなければ、実稼働 72 時間 (中断中を除く) で終わる
- 実稼働時間は `experiments/m10/worktime.sh` で数える (前回の記録は results/long-ctx/worktime.log に移し、0 から数え直す)。最初の「再開してください」で `start`。それまでに進める GPU を使わない作業は数えない。「中断」と終了時に `stop`、「再開」で `start`。施策を 1 件終えるごとに `show` の出力を示す
- 基準は、開始時の `m10-opt` のビルド (サーバの ~/llama.cpp-m10-lc/build-nccl と同じソース) を `LLAMA_SPLIT_ATTN_REPLICAS=1` で動かしたもの。最初に文脈 0 / 32k / 64k を測る。判定には、最終の交互計測での基準の値を使う
- GPU は 0,2,3,4,6,12,13,14 に固定。64k は前回 (別の GPU の組) 91 °C に達したので、開始温度 50 °C 以下、90 °C 超で中止を守り、休みを挟むか保存した KV を使う
- KLD は results/long-ctx/kld.sh の short (文脈 512、40 chunks) と deep (文脈 8192、2 chunks)。few (4 token ずつ) は基準ビルドと比べて悪化がないかを見る
- このゴールの作業中に限り、`m10-opt` への commit は確認なしで `origin` に push してよい (2026-12-26 ユーザ許可)。push の前に差分に機密情報 (パスワード、トークン、内部 IP、個人情報) がないか確認する。ほかのブランチ、force push、PR・issue は引き続き確認する

```
/goal experiments/m10/PROTOCOL.md の「長い文脈のゴール 2」に従って最適化を続ける。モデルは Qwen3.6-35B-A3B UD-Q4_K_XL、GPU 0,2,3,4,6,12,13,14 の 8 GPU の tensor 分割に固定。基準は開始時の m10-opt を LLAMA_SPLIT_ATTN_REPLICAS=1 で動かしたもの。次のどれかで終わり: (a) 基準と交互に 3 巡以上測った平均で、文脈 32k の pp512 が 280 t/s 以上、文脈 64k の pp512 が基準の 1.3 倍以上、文脈 32k と 64k の tg128、文脈なしの pp512 と tg128 がどれも基準の 99% 以上、layer 分割基準の mean KLD が標準条件 (文脈 512、40 chunks) と文脈 8192 の両方で 0.004 以下、全 op テストの FAIL が増えていないことを計測結果で示し、レポートを commit した、(b) worktime.sh の実稼働時間が今回の開始から 72 時間に達し、そこまでの結果と残る律速をレポートにまとめて commit した、(c) ユーザの指示で中断し、STATE.md を paused にして「PAUSED」と報告した、(d) 安全柵に当たって続けられなくなり、理由を報告した
```

## プロンプト処理のゴール (2026-12-26 ユーザ決定)

- 文脈の長さによらないプロンプト処理の時間 (pp512 の約 1.26 秒) を縮める。生成は今より遅くしない。達しなければ、実稼働 72 時間 (中断中を除く) で終わる
- 目標: pp512 が文脈なし 500 t/s、文脈 32k 330 t/s、文脈 64k 245 t/s。開始前の値は 407.6 / 288.4 / 223.5 t/s (results/long-ctx2/ab2)
- 最初に、今の構成 (8 GPU の tensor 分割、-ub 512) で pp512 の時間の内訳を測り、施策の順番を決める。MoE の expert の計算が本命と見ているが、今の構成では未計測
- 実稼働時間は `experiments/m10/worktime.sh` で数える (前回の記録は results/long-ctx2/worktime.log に移し、0 から数え直す)。最初の「再開してください」で `start`。それまでは GPU を使わない作業だけを進め、その時間は数えない。「中断」と終了時に `stop`、「再開」で `start`。施策を 1 件終えるごとに `show` の出力を示す
- 基準は、開始時の `m10-opt` のビルド (サーバの ~/llama.cpp-m10-lcd/build-nccl と同じソース) を `LLAMA_SPLIT_ATTN_REPLICAS=1` で動かしたもの。このビルドは上書きせず、新しいビルドは別のディレクトリに作る。判定には、最終の交互計測での基準の値を使う
- 判定に使う速度、KLD、op テストは、すべて最終ビルドで測る。計測の後にコードを直したら測り直す
- GPU は 0,2,3,4,6,12,13,14 に固定。開始温度 50 °C 以下、90 °C 超で中止。計測スクリプトには必ず走行ごとの冷却待ちを入れる
- KLD は results/long-ctx/kld.sh の short (文脈 512、40 chunks) と deep (文脈 8192、2 chunks)。few (4 token ずつ) は基準ビルドと比べて悪化がないかを見る
- このゴールの作業中に限り、`m10-opt` への commit は確認なしで `origin` に push してよい (2026-12-26 ユーザ許可)。push の前に差分に機密情報 (パスワード、トークン、内部 IP、個人情報) がないか確認する。ほかのブランチ、force push、PR・issue は引き続き確認する

```
/goal experiments/m10/PROTOCOL.md の「プロンプト処理のゴール」に従って最適化を続ける。モデルは Qwen3.6-35B-A3B UD-Q4_K_XL、GPU 0,2,3,4,6,12,13,14 の 8 GPU の tensor 分割、-ub 512 に固定。基準は開始時の m10-opt を LLAMA_SPLIT_ATTN_REPLICAS=1 で動かしたもの。次のどれかで終わり: (a) 基準と交互に 3 巡以上測った平均で、pp512 が文脈なしで 500 t/s 以上、文脈 32k で 330 t/s 以上、文脈 64k で 245 t/s 以上、tg128 が文脈なし・32k・64k のどれも基準の 99% 以上、layer 分割基準の mean KLD が標準条件 (文脈 512、40 chunks) と文脈 8192 の両方で 0.004 以下、全 op テストの FAIL が増えていないことを、最終ビルドの計測結果で示し、レポートを commit した、(b) worktime.sh の実稼働時間が今回の開始から 72 時間に達し、そこまでの結果と残る律速をレポートにまとめて commit した、(c) ユーザの指示で中断し、STATE.md を paused にして「PAUSED」と報告した、(d) 安全柵に当たって続けられなくなり、理由を報告した
```
