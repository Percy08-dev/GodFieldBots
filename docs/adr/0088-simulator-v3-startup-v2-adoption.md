# 0088 Simulator V3の起動スキーマv2採用

- 状態: Accepted（独立アーキテクチャレビュー済み）
- 関連: [ADR0079](0079-simulator-v3-direct-defense.md) · [ADR0087](0087-testserver-startup-v2.md)

## 背景

Simulatorの正式リビジョン `22053632b9c5f051a2c6c14408b15190d2e7a60d` は、保存設定の
`f22580c` と現行V3対戦契約の `997a0de` をマージした。起動通知v2と対戦API V3を同時に
使用できる。V3のゲームエンジン、プロトコル、カタログ内容は `997a0de` と一致する。

## 決定

新規HPO実行では新しい固定リビジョンと管理用v2設定を使う。新しいActionプロファイルを
`card-instance-simulator-v3-shared-20261129-storage` とし、PythonとNativeの承認済み
ファイル・実行ファイル・リビジョンを別のマニフェストで結びつける。変更ファイルの照合は
既存マニフェストの対象に両リビジョン間の差分ファイルを加える。構築した実行ファイルを
管理起動時と実行中の両方で既存の実行証跡に照合する。

両Actionプロファイルは `defense:direct`、V3イベント、カードの可視性、カタログと数値入力を
共有する。Nativeは既存の `WireProfile` に別の固定版を表す選択肢を加える。対戦仕様が同じ
処理では共通のV3判定を使い、バイナリ・仕様一覧・Journal／候補列の完全な契約やルール署名
が必要な処理では選択された版を使う。新しいNative能力キーで新旧の対応を判定する。

新規用の[HPOプリセット](../../configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml)、
実験ベース、Action TOMLは新しいパスに置き、出力先も別にする。
旧TOMLと承認済みマニフェストを元の場所に保持する。既存実行の再開は、元の設定入力と
記録されたSimulator・Nativeビルドを使用する。新しいNativeビルドは旧V3契約も検証できる。
新規用環境は版固定の別のPython環境へ用意する。

## 検証

新旧のリビジョン・バイナリ・仕様一覧の混用拒否、旧設定のハッシュ、Python／Nativeの
マニフェストとルール署名の一致、新版のGPU収集・Source・PPO・公開・再開を検証する。
起動・HTTP・対戦の版は実サーバーでそれぞれ確認する。

[実装後の検証記録](../verification/simulator-v3-startup-v2-adoption.md)
