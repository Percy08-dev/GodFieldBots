# 0090 単一共有TestServerによる学習収集

- 状態: Accepted。実機検証済みの明示選択。従来プリセットの既定切替は保留
- 関連: [ADR0087](0087-testserver-startup-v2.md) · [ADR0088](0088-simulator-v3-startup-v2-adoption.md)

## 背景

seedペアをプロセス単位にした旧管理方式では、512試合の収集で256のSimulatorが同居する。
隔離比較ではそのプロセス構成が採点スレッドのCPU負荷にも影響した。Simulator
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7` は、試合枠へのseed固定、同一枠Createの
冪等性、独立したヘッダー書き込み、正常停止時の全件圧縮確定を提供する。

## 決定

Rust PPO／HPO学習収集で、1収集につき1つの管理サーバーを選べるようにする。学習計画が
seed・席交換・試合枠を決め、Nativeアクターは既存の同時実行枠でCreateとJoinを行う。
共有プロセスはWriterの終端受理と全Nativeタスク完了まで存続し、正常停止をSource確定の条件とする。
Sourceには起動証跡、物理プロセス証跡、各試合の枠receiptを残す。資格のない旧形式の混用を拒否する。

サーバー側での試合枠能力・並列Createを利用するため、公開Create順への依存やサーバープールを
導入しない。学習とは別のPython Environmentを使う評価は既存ペア管理で、同じ固定版の
Simulatorを使う。既存runの保存・再開には元の固定設定を使う。

## 設定と移行

[共有学習用の実験ベース](../../configs/experiments/hpo-rust-mlp-shared-testserver-base.toml)を
指定した新規Native HPO6、または対応するRust PPO収集で選ぶ。`shared_max_active_games` は
サーバーの容量、`shared_tokio_workers` は子Simulatorだけのワーカー数。総数とBots同時上限は
既存のPPO計画で指定する。既定モデルと既存プリセットは現行のまま使用する。

[設計と異常時の所有権](../design/single-shared-testserver.md)
[実機検証と推奨ワーカー数](../verification/single-shared-testserver.md)
