# 57 soak: 最終ビルドの連続運転 (3 時間)

- 実施: 2026-12-25 11:16-14:18 JST (K=2 11:16-12:46、K=0 12:48-14:18)。前回 (12-24 23:35 開始) は 24 分でユーザ指示により中断。その途中結果は [../soak_partial/](../soak_partial/)
- ビルド `~/llama.cpp-m10-rmv/build-nccl` (m10-opt `61117ff1b` 相当)、GPU 2,3,5,6,7,12,13,14 (3 ボード)、tensor N=8、flat + expert 分割 + NCCL LL
- モデル: Qwen3.6-35B-A3B-MTP UD-Q4_K_XL。llama-server `-c 4096 -np 1`
- 負荷: コード生成プロンプト (LRU キャッシュとテスト) を 1024 token、temp 0.6、seed = 連番。1 リクエストごとに 30 秒休む。K=2 (MTP) を 90 分、続いて K=0 (MTP なし) を 90 分
- iLO の冷却は MaximumCooling。GPU の温度・clock・電力・throttle 要因を 5 秒ごとに記録し、watchdog (`~/v2/wdpid.sh`) で 90 °C を超えたら止める設定
- スクリプト: `~/sus/run.sh` ([../../sustained/](../) の run.sh と同じ)

## 結果

| K | リクエスト | 失敗 | 平均 t/s | 標準偏差 | 最初 25% | 最後 25% | 最小 | 採択率 | GPU 最高温度 | GPU 平均温度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 (MTP) | 107 | 0 | **51.65** | 0.76 | 51.86 | 51.38 | 49.26 | 0.859 | 79 °C | 51.1 °C |
| 0 | 99 | 0 | **42.05** | 0.06 | 42.06 | 42.04 | 41.70 | - | 80 °C | 54.1 °C |

- throttle 要因は 0x0 / 0x1 (idle) / 0x2 (application clocks) だけで、熱や電力による throttle はない。1 GPU の電力は最大 38 W。
- 全 206 リクエストが 1024 token を出し切った。llama-server のエラー (ログの "abort" は tensor 分割で毎回出る common_fit_params の警告だけ)、AllReduce の abort、watchdog の発火はない。
- 3 時間で速度の低下はない (K=2 は最初と最後の差 -0.9%、K=0 は 0.05%)。
