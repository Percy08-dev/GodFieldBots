# 0106 HPO6 の定期評価でヒューリスティックを選ぶ

- Status: Accepted
- Date: 2026-12-03
- Decision owner: root

複数の相手を割合で指定する方式は [ADR0107](0107-hpo-weighted-evaluation-opponents.md) を参照。

## 背景

[ADR0063](0063-hpo-checkpoint-evaluation.md) と [ADR0105](0105-grouped-v7-checkpoint-evaluation.md) の
チェックポイント評価では、固定の標準 Heuristic を使う。既存の更新型 Heuristic も評価相手として使えるようにする。

## 決定

- Native HPO6 の `[operating.checkpoint_evaluation].opponent` で `heuristic` または
  `heuristic_refresh` を選ぶ。省略時と `heuristic` の明示時は従来の標準 Heuristic の実効設定になる。
  `heuristic_refresh` は既存の version 1、攻撃閾値12を使う。
- キャンペーン内の定期評価と最終D評価は同じ相手を使う。各評価シードの席交換、スコア、
  チェックポイントの境界、最良点の選択、元の GPU 所有権と退役手順は既存の方式を使う。
- 更新型 Heuristic の識別子と設定をキャンペーン条件と評価リンク v3 に記録する。
  保存済みの評価は元の実効設定と対戦計画を突合する。従来の評価リンク v1・v2 は標準 Heuristic または
  既存の対モデル比較として読む。学習用対戦相手の指定は各学習設定に従う。
- 評価は既存の Fresh ワーカーで実行する。グループ探索 v7 では両席が同じ v7 探索器を使う。
  更新型 Heuristic が受け取る履歴と候補は行動者の可視入力に限定する。
  v7 の対象は Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、Gameplay v3、catalog schema 2、
  Journal 6、candidate-columns-v2、GroupPack 1。Simulator と Native 検索 ABI は既存の版を使う。

## 代替案と影響

途中評価と最終評価で相手を別々に選ぶと、最終評価を同じ評価パネルとして再利用できず、同じ
指標での比較も難しくなる。1キャンペーンにつき1種を選ぶ方式なら、各評価点を同じ条件で比較できる。

## 検証

実装適合レビューと独立した正当性レビューを完了した。評価相手の差し替えは両方向で拒否され、
既定値の実効設定の識別子は一致した。対象回帰試験297件、Ruff、対象 mypy が通過した。

RTX 5070 Ti、`02e5f0a` 上の本変更と ADR0101 の Native wheel で、学習 seed 17 の隔離試行を
実行した。学習は8試合を収集して1回更新し、判断数予算32に到達した。初期チェックポイントと
最終Dの各評価では2シードで席を交換し、それぞれ4試合が自然終了した。保存済みの対戦原本を開き直し、
両評価に記録された `heuristic_refresh` の識別子と設定、Journal と Replay、最良点の索引を照合した。
標準 Heuristic の旧評価記録3点も再監査した。
[対戦相手選択の実機記録](/mnt/gf_data/gfb-v7-refresh-eval-final-bb8sPq/)
