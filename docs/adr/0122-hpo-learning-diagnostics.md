# 0122 HPO の確定更新に学習診断を追加する

- Status: Accepted
- Date: 2026-12-06
- Decision owner: root

## 背景

クリッピング、方策の移動量、Critic の誤差、対戦相手別のデータ量が平均値だけでは
追跡しづらく、HPO の探索範囲を決める材料が不足している。対戦相手 v2 は過去世代の
利用可否を更新ごとに解決し、自己対戦では同じ試合から二席を学習対象にする。
[ADR0063](0063-hpo-checkpoint-evaluation.md)、[ADR0110](0110-hpo-campaign-tensorboard.md)、
[ADR0121](0121-hpo6-training-opponents-and-live-validation.md) を拡張する。

## 決定

PPO learner は既存の勾配ノルムと loss endpoint から診断を集計する。最終方策との比較は
最終 Adam step 後、同じ選択済みロールアウトを初回と 10 更新ごとに Forward して測る。
この頻度なら、4 Epoch の通常更新で追加 Forward は平均で 40 Epoch あたり約 1 回となる。
Native Source は確定した試合、学習席と選択済み意思決定の対応を使って相手別の集計を行う。
出力は確定更新の任意の `metrics.learning_diagnostics` v1 に保存する。TensorBoard は
従来の確定レコードを読む経路でこのフィールドを表示する。

## 代替案と影響

毎更新の最終再評価は変化を細かく記録できる一方、最終方策で全学習対象を評価する分の
計算が常時発生する。学習側に独立の TensorBoard writer を置くと確定更新以外の書き込みが
増え、run の保存と表示の整合性を別途管理する必要がある。間隔を空けた再評価と確定更新の
拡張を採用し、未計測点は表示しない。モデル・プリセットの設定と方策に渡る入力は従来の
契約を維持する。既存の更新・評価レコードは追加フィールドが省略された形で読める。

[詳細設計](../design/hpo-learning-diagnostics-expanded.md) · [検証記録](../verification/hpo-learning-diagnostics-expanded.md)
