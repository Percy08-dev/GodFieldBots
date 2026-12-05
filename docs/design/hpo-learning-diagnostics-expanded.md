# HPO 学習診断の拡充設計

対象は HPO の確定 PPO 更新と HPO6 の既存 `hpo watch`。Model5 v7 compact
Eager は検証対象の一つとし、モデル、候補生成器、対戦相手の名前と世代距離に
依存しない。元の loss、勾配クリップ、Adam、GAE、座席、更新予算は既存実装が所有する。
Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7` の API v3、Journal 6、
candidate codec 2、公開カタログ schema 2 `public-ja-v4` および外部インターフェース §21.1
で採用された方策入力を使用する。

## 数値計測

- 学習中の既存 endpoint 項（方策損失・MSE・Entropy・KL・PPO clip・合計損失）と、
  既存 `clip_grad_norm_` が返す閾値適用前ノルムを使う。統計は detached にする。
  更新平均と Epoch 平均は実 endpoint で重み付けする。KL/clip の分布は、
  実 endpoint で重み付けした論理 minibatch 平均を minibatch 1 個につき 1 票とする。
  勾配縮小係数は PyTorch と同じ `min(1, limit / (norm + 1e-6))`。
- 正規化 Entropy は学習 forward の候補マスクの真の数で各 endpoint を正規化し、
  候補数 1 の意思決定を除外する。Entropy の分布は Epoch による再評価込み。
  候補数分布、Critic の旧推定値と GAE ターゲット、Advantage とステップ報酬は
  実際に選ばれた重複のない endpoint。報酬は最後の決定に terminal reward、それ以外は 0。
  raw GAE は正規化前の既存値を利用し、Native 境界で直接取得できない場合は旧推定値と
  terminal reward から同じ GAE をエピソード単位で診断用に再計算する。
  説明分散は `1 − Var(target − old_value) / Var(target)`、定義不能なら欠測。
- 学習の集計用に候補や勾配を保持しない。論理 minibatch の統計と、実 endpoint ごとに
  分位点用の正規化 Entropy 1 列程度の必要最小限を確保する。GPU→CPU は更新末尾にまとめる。
  診断用の実 endpoint バンクは最大 8,192 行とし、より幅の大きい論理 Mini-Batch は
  KL・Clip Fraction の和を分割して集計し、実 Optimizer Step の単位に戻す。
  Epoch 時間は CPU は単調時計、CUDA は stream 上の Event を既存の最終 fence 後に読む。
- 最終方策の KL と PPO clip は最終 Adam 後に、同じ選択済み endpoint 全体を eval/no-grad で
  1 回評価して同じ ratio から集計する。run 内の更新 1 と 10 の倍数で実施し、それ以外は欠測。
  新しい shuffle や候補生成を行わず、既存の実行グループ・容量上限を利用する。学習用 CUDA
  Graph と group ごとの有限性同期を計測経路から外し、有限性は更新末尾にまとめて判定する。
  計測中の入力転送は非ブロッキング指定を使う。ページ固定されていないホスト入力の
  ステージング時間は実測に含む。元の train/eval 状態と乱数を復元する。
  CUDA ピークは学習プロセスの Torch allocator のバイト数。

## Source と観測

- Native HPO6 の確定 Source の実スケジュール、対戦結果、学習席、service の accepted
  カウンタ差、決定選択を再利用する。相手別の推論数は両席がニューラルなら全行動数、
  学習席のみがニューラルならその席の収集済み判断数から求める。全体のカウンタ差との
  一致を確認できる場合に表示する。対戦相手は schedule v5 の役割、旧スケジュールでは実相手
  ラベル。v2 の設定値と利用可能な相手への再正規化値を別々に記録し、丸め後の試合割合とは
  区別する。自己対戦の勝敗は各学習席の視点で集計し、試合長は一試合一票にする。
  学習側の各選択位置は一つの相手に属し、既存 forward のスカラーを同じ分類で集計する。
- 確定更新の `metrics` に任意の版付き `learning_diagnostics` を追加し、既存の
  `diagnostics` v1 の意味・値・検証を保存する。構造は `schema_version=1`、
  `update`（タグ → 有限スカラー）、`epochs`（Epoch 順のスカラー表）、`opponents`
  （役割名 → スカラー表）。欠測値は省略する。読取側は既存の確定鎖の検証を経た後にのみ
  表示へ投影する。メトリクスは認可や次の学習への入力にならない。保存頻度と所有権は
  既存の更新記録に従う。旧記録は追加ブロックの省略を許容する。
  旧 Native HPO の schema 5 更新では、使用中の wheel が
  `card_instance_hpo_learning_diagnostics = ppo-learning-diagnostics-v1` を公開する場合に
  拡充ブロックを保存する。従来の wheel は旧診断を保存できる。Native HPO6 の schema 8 と
  Python 読取経路では、既存 wheel によるこの条件はない。
- TensorBoard は `CommittedScalarHistory` を通じ、同じ更新 step に `epoch/NN/<name>` と
  `opponent/<role>/<name>` を展開する。既存の progress、ppo、diagnostics、timing、
  evaluation タグを維持する。更新の累計は確定世代のカウンタおよび実行側の時間から取得し、
  評価秒数は同じ親の検証済み評価証跡から表示する。v2 の常駐評価では、明示された点と
  世代間隔による点を扱い、確定世代と Supervisor の park/retirement/resume の対応を確認する。
  休止後の監視再起動でも、その対応が確認できた評価から親を特定する。

通常の Entropy と PPO 側の KL、Clip Fraction、Value MSE の平均は既存タグにある。
`epoch/NN/value_loss` は `value_coefficient * value_mse`。`critic/value_mse` は収集時の
価値推定から求める。`opponent/<role>/value_mse` は学習 Forward の値を用いる。
正規化 Entropy と勾配・論理 Mini-Batch の分位点は、分布あたり 262,144 件まで全値を使う。
それを超える更新は、一定間隔の抽出で分位点を推定し `*_stride` を記録する。
平均、標準偏差、端点の最小値・最大値、候補数分布は全対象から求める。

## TensorBoard タグ

| 接頭辞 | タグの末尾 |
| --- | --- |
| `ppo/`（既存） | `policy_loss`, `value_mse`, `entropy`, `approx_kl`, `total_loss` |
| `diagnostics/`（既存） | `clip_fraction`, `explained_variance`, `pre_clip_grad_norm_mean`, `pre_clip_grad_norm_max`, `learning_rate` |
| `gradient/` | `grad_norm_std`, `grad_norm_min`, `grad_norm_p50`, `grad_norm_p95`, `gradient_clipping_rate`, `gradient_clipping_count`, `gradient_clipping_scale_mean`, `max_grad_norm`, `percentile_stride` |
| `policy/` | `approx_kl_std`, `approx_kl_p95`, `approx_kl_max`, `clip_fraction_std`, `clip_fraction_p95`, `clip_fraction_max`, `final_approx_kl`, `final_clip_fraction`, `minibatch_percentile_stride` |
| `entropy/` | `entropy_std`, `normalized_entropy_mean`, `normalized_entropy_std`, `normalized_entropy_p50`, `normalized_entropy_p95`, `normalized_entropy_percentile_stride`, `valid_action_count_mean`, `valid_action_count_p50`, `valid_action_count_p95`, `valid_action_count_max`, `single_action_count` |
| `critic/` | `value_prediction_mean`, `value_prediction_std`, `value_target_mean`, `value_target_std`, `value_mse`, `explained_variance` |
| `advantage/` | `advantage_raw_mean`, `advantage_raw_std`, `advantage_raw_min`, `advantage_raw_p05`, `advantage_raw_p50`, `advantage_raw_p95`, `advantage_raw_max`, `advantage_normalized_mean`, `advantage_normalized_std` |
| `reward/` | `reward_mean`, `reward_std` |
| `epoch/NN/` | `approx_kl`, `clip_fraction`, `grad_norm_mean`, `grad_norm_max`, `gradient_clipping_rate`, `policy_loss`, `value_loss`, `value_mse`, `entropy`, `normalized_entropy`, `total_loss`, `optimizer_steps`, `processed_samples`, `epoch_seconds` |
| `opponent/<role>/` | `configured_weight`, `resolved_weight`, `actual_games`, `actual_game_ratio`, `learner_player_count`, `used_decisions`, `used_decision_ratio`, `inference_decisions`, `wins`, `losses`, `draws`, `win_rate`, `score_rate`, `game_length_mean`, `game_length_p50`, `game_length_p95`, `reward_mean`, `reward_std`, `advantage_raw_mean`, `advantage_raw_std`, `advantage_normalized_mean`, `advantage_normalized_std`, `value_prediction_mean`, `value_prediction_std`, `value_target_mean`, `value_target_std`, `value_mse`, `explained_variance`, `entropy`, `normalized_entropy`, `valid_action_count_mean`, `approx_kl`, `clip_fraction` |
| `progress/` | `cumulative_decisions`, `cumulative_games`, `cumulative_optimizer_steps`, `game_actions`, `inference_decisions`, `used_decisions_this_update`, `processed_samples`, `optimizer_step_delta`, `effective_epochs`, `minibatch_size_actual_mean`, `minibatch_size_actual_min`, `minibatch_size_actual_max` |
| `timing/` | `collection_seconds`（既存）, `update_seconds`（既存）, `final_policy_seconds`, `cumulative_active_seconds`, `cumulative_wall_seconds` |
| `evaluation/checkpoint/`, `evaluation/final/` | `evaluation_seconds` |
| `resources/` | `peak_gpu_memory_allocated`, `peak_gpu_memory_reserved` |

## 確認

固定入力で mask/単一候補、logical minibatch の端数、複数 Epoch、閾値前ノルム、
縮小率、分散ゼロ、終端方策、二席自己対戦、世代欠損、選択上限、記録の欠測と旧表示を検証する。
基準版と同じ重み、Adam、Torch と shuffle の RNG を短時間の更新で照合する。
同サイズの固定入力で CPU 時間を比較し、CUDA が利用可能なら割当・予約ピークと更新時間も計測する。
既存の TensorBoard HTTP 経路で確定更新と過去の記録を確認する。

## 実装順序

1. 診断の数値計測と固定入力テストを追加し、元の更新の一致を確認する。
2. Source から相手・報酬の診断用情報を渡す。保存された更新と評価証跡を既存 watcher
   で投影し、後方互換性と step の重複防止を確認する。
3. 確定レコードの検証と数値の独立レビューを実施し、短時間の比較結果を記録する。
