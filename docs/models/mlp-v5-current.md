# Model5 MLP・現在フレーム W1

保存形式と旧 run の再現条件は[ニューラルモデルの保存互換性](README.md#ニューラルモデルの保存互換性)を参照してください。

[Model5 共通並列ベース](mlp-v5-position-temporal.md)の
`temporal.kind = "parallel-window-mlp"`、`window_size = 1` の構成です。
本人の現在状態、現在手札、現在までの可視区間イベントと既存の履歴集約が入力です。
時間窓の最初の Linear は `[B,1539]` → `[B,192]`。Actor は現在の全合法候補を
採点し、Critic は同じ192幅の状態表現を受け取ります。

![Model5 W1 の代表 CPU 実演算](mlp-v5-current.svg)

[SVG を拡大](mlp-v5-current.svg)

パック済みの eager CPU 学習演算。B=1、W=1、実フレーム1、E=2、C=3。
有効候補とCritic値の有限値判定をまとめる。

窓幅は重みの形状と互換性に含まれます。各 W は固定設定で個別に HPO6 を実行します。
[実行方法](../hpo.md#コマンド) · [検証](../verification/model5-equivalent-implementation.md)
