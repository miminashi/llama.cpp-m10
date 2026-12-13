# Tesla M10 最適化実験の手順書

自律的に施策を順に試すための手順。進捗と状態は [STATE.md](STATE.md) に書く。会話が要約されても続けられるように、判断に必要なことは全て STATE.md に残す。

## 対象と前提

- GPU サーバ: t120h-m10 (Tesla M10 x16, cc 5.0)。電源ユニットは 1 台 (800W) で動作中
- 基準レポート: [report/2026-12-13_195652_m10_maxwell_baseline.md](../../report/2026-12-13_195652_m10_maxwell_baseline.md)
- 作業ブランチ: `m10-opt` (施策を keep したものが積み上がる)。施策ごとに `m10/<id>` ブランチを切る

## 1 施策の流れ

1. STATE.md の施策表から、status が `todo` の一番上を選び `running` にする
2. `git switch -c m10/<id> m10-opt`
3. 実装する。変更は小さく、1 施策 1 論点にする。ggml-cuda の既存パターンに従う。cc 5.x 以外の経路は変えない (`__CUDA_ARCH__ < 600` / `cc < GGML_CUDA_CC_PASCAL` で囲む)
4. `git commit` (確認不要。CLAUDE.md の例外ルール)
5. `experiments/m10/bench.sh <id>` を実行する。時間がかかる (15-30 分) ので run_in_background で動かし、完了通知を待つ
   - まず `quick` モード (正しさ + op perf) で見込みを確かめ、見込みがあれば full を回してよい
6. `python3 -I experiments/m10/summarize.py experiments/m10/results/<id> experiments/m10/results/<base>` で base と比べる。base は直前に keep した結果 (STATE.md の `current_base`)
7. 判定 (下記) して、keep なら `git switch m10-opt && git merge --ff-only m10/<id>`、`current_base` を `<id>` にする。revert ならブランチはそのまま残して `git switch m10-opt`
8. STATE.md の施策表に結果 (主な数値、keep/revert、理由 1 行) を書いて commit する
9. 次の施策へ。新しく思いついた施策は施策表の末尾に `todo` で足す

## 判定基準

- **必須**: bench.sh の exit code が 0 (ビルド成功、正しさテスト全件 OK、温度で中断していない)
- **keep**: 狙った指標が +3% 以上、かつ改善幅が base の標準偏差の 2 倍以上。ほかの指標で -3% を超える悪化が無い
- **revert**: 上を満たさない。ただし狙った指標が +1-3% で悪化が無いものは `marginal` として記録し、まとめて再評価してよい
- 正しさテストが落ちたら、直して再計測するのは 2 回まで。だめなら revert

## 安全柵

- GPU が 90°C を超えたら remote_bench.sh が計測を止める (exit 3)。2 回続いたら施策を止めて STATE.md に記録し、ユーザに知らせる
- 電源操作は `experiments/m10/pause.sh` / `resume.sh` を使う。resume.sh が Power On Fault などで失敗したら (exit 1)、再試行せずに止めて知らせる (電源ユニット故障の前例がある)
- 他人の llama-server が動いていたら止めない。pause.sh は exit 2 で電源を落とさない
- t120h-p100 など他のサーバには触れない
- `git push`、PR、issue、外部への投稿はしない
- master ブランチには commit しない

## 中断と再開

- ユーザが「中断して」と言ったら:
  1. 走っている bench を止める (run_in_background のタスクを止める)
  2. `experiments/m10/pause.sh` (ジョブ停止 -> ロック解放 -> 電源 OFF)
  3. STATE.md の `status` を `paused` にし、途中の施策と次にやることを書いて commit
  4. 「PAUSED」と報告する (これで /goal の条件が満たされて止まる)
- ユーザが「再開して」と言ったら、または /goal を起動したときに STATE.md が `paused` なら:
  1. `experiments/m10/resume.sh` (電源 ON -> SSH 待ち -> ロック -> GPU 確認)
  2. STATE.md の `status` を `running` にして、書いてある「次にやること」から続ける
  3. 自律的に続けてほしいときは、ユーザが下の /goal を入力する

## /goal の文面

```
/goal experiments/m10/PROTOCOL.md に従って experiments/m10/STATE.md の施策表を上から順に試す。次のどれかを満たしたら終わり: (a) 施策表に todo が残っておらず、結果を report/ に新しいレポートとしてまとめて commit した、(b) ユーザの指示で中断し、STATE.md を paused にして「PAUSED」と報告した、(c) 安全柵に当たって止まり、理由を報告した、(d) 60 ターン経過した
```
