# 0081 HPO6 で評価の同時試合数を指定する

状態は Accepted。実機検証は [Model5 検証記録](../verification/position-aware-temporal-mlp.md) に記録する。

## 背景

HPO6 の native 学習は共有推論サービスで256試合を収集できる。
既存の評価は fresh worker を所有し、学習と同じ並行数を適用して
容量を判定していた。現行 A の Heuristic 評価の推定は1.26 GiB/組。
12 GiB 枠で同時8組は A–D のすべてを事前 admission できる。
Torch 割当ピークとこの worker 予算は別の値である。

## 決定

有効な HPO6 の `operating.checkpoint_evaluation` に任意の
`game_concurrency` を持たせる。指定は正の整数で学習並行数
以下とする。同じ値を checkpoint 評価、最終評価、評価の事前
admission に使う。投影する評価 run だけの `concurrency` を
変更し、総試合数、seed、席、学習並行数と worker 上限を維持する。
省略形は従来の dataclass と保存表現を使う。指定値は既存の
campaign・study・実効設定のハッシュに入る。

## 代替案と影響

学習並行数を下げると評価を通せる一方、256試合の性能比較が
変わる。評価の容量判定を緩めることには、fresh worker の
同時メモリ使用を裏づける証拠がない。評価だけに下限と上限を
検証できる値を指定し、既存の容量判定を適用する。

## 検証

過去の省略形、宣言と保存形式の往復、両評価 run への投影、
範囲外の拒否を確認する。実機では同じ評価 seed を両席で実行し、
原本と評価の receipt を突合する。
