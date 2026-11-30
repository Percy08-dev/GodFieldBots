# 試合タスク所有 Journal の採用検証

Bots の従来版 `e9b6c99` と正式版 `7d01eb3` を
それぞれの通常 Native wheel と Python ソースで検証した。固定 Simulator は
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、Gameplay v3、Journal 6、
候補 codec 2、GroupPack 1、HPO Source 13。
[wheel と Simulator の SHA-256](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/wheel-and-simulator-sha256.txt)

## 経路選択、障害、再開

- Rust 275件通過、14件 ignored。配布 wheel で対象 Python 70件通過。Ruff と差分チェックが通過。
  実際に読み込んだ Model5 W8 の設定と、保存済み設定を復元した場合の選択を確認した。
  [Rust](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/checks/rust.log) · [Python](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/checks/python-final.log)
- 固定版の共有 TestServer で、Create 前の証跡不一致、Act 応答の継続的な消失、
  writer 失敗を確認した。Act は同一原本で3回送られ、未 ACK の pending 1件を保持した。
  writer 失敗では封印を拒否し、永続出力を発行せずに予約を解放した。
  [障害試験](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/source/tests/test_rust_rollout_terminal.py)
- 8試合を同一ホストで2世代連続収集して停止し、同じ producer で第3世代まで再開した。
  3世代すべてで採用経路が選択され、各8件が自然終了した。Journal・Replay・Python 学習入力を
  完全監査した。
  [連続収集の監査](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/runs/continuous-resume-adopted/verify.json) · [再開の監査](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/runs/continuous-resume-adopted/resume/verify.json)
- 従来の producer による同じ run の再開準備が同一性照合で拒否され、run 状態が維持された。
  [producer 不一致確認](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/checks/producer-mismatch.json)

## 512試合の通常計時

WSL2、RTX 5070 Ti、Model5 W8/G0、seed 17、共有 TestServer 1ワーカー、Bots Tokio 16、
バッチ幅32、形成待ち1 ms。新規 run を従来版→採用版の順で1組実行した。
採点・Journal の個別計時は外し、通常のフェーズ観測と収集境界の記録を使用した。
収集速度の変化は **+11.5%**。

| 指標 | 従来版 | 採用版 |
| --- | ---: | ---: |
| 収集判断数/秒 | 573.89 | 639.73 |
| 収集時間（秒） | 14.33 | 12.86 |
| Pack 永続化（秒） | 13.72 | 12.16 |
| 世代公開（秒） | 36.80 | 34.75 |
| 観測ホスト PSS ピーク（GiB） | 4.02 | 3.83 |
| 記録予約ピーク（MiB） | 707.86 | 696.08 |

各試行で512自然終了、8,225モデル判断、10,469受理行動と封印済み Source 監査を確認した。
初期重みファイルの SHA-256 は両版で一致した。実行証跡付きのチェックポイントから
推論記述子と方策ラベルのダイジェストを検証し、producer に由来するラベル差を正規化して
対戦計画を照合した。試合固有の束縛を正規化した観測、行動列、候補、探索乱数、終端結果が一致した。
学習に使用した5,381判断の選択と
102,751個のトークン・索引配列が一致した。
旧 log-prob・旧 value・advantage・target の最大絶対差は `8.64e-07`。
[比較](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/comparison.json) · [学習入力照合](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/numeric-comparison.json)

初回の実機確認で、実行時の Model5 を保持する設定ラッパーが純粋な Model5 型の判定を
通らないことを検知した。保存済みの版・時間窓を読むよう修正し、正式版で上記検証を実施した。
[初回の経路記録](/mnt/gf_data/model5-actor-journal-adoption-20261130-D5GVqn/runs/continuous-resume/journal.json)
型検査はリポジトリの Native stub を使うと従来版と同じ既存4件を報告した。
