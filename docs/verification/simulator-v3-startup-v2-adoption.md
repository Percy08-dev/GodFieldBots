# 公式Simulator V3と起動スキーマv2の採用検証

[ADR0088](../adr/0088-simulator-v3-startup-v2-adoption.md) ·
[新規HPOプリセット](../../configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml)

Simulator `22053632b9c5f051a2c6c14408b15190d2e7a60d` の固定チェックアウトから、
Rust 1.99.0で `cargo build --offline --locked --release --features test-support --bin gf-test-server`
を実行した。実行ファイルのSHA-256は
`cee48a58c2b54e74aaaed9c8bf7fa601b19f70e3930e6544136ace4445f4bffb`。
起動スキーマv2、HTTPログ `errors`、試合履歴・アーカイブ・スナップショット有効、
HTTP情報v1を照合した。`/v3/info` の応答は既存V3の契約と完全に一致した。
[実サーバーの応答](/mnt/gf_data/simulator-releases/2205363/live-interface.json)

## 実機検証

RTX 5070 Ti、学習seed 17。すべての収集で全試合が自然終了し、Source監査、
PPO更新、公開まで確認した。再開試験は各対象リビジョン用に作成した検証ランを用いた。

| 構成 | Simulator | 試合数 | 結果 |
| --- | --- | ---: | --- |
| Model5 W8 | `2205363` | 8＋8 | 新規実行と再開後の2回目の更新を確認 |
| Model5 W8 | `997a0de` | 8＋8 | 旧V3の実験ベースとサーバーで新規実行・再開後の2回目の更新を確認 |
| Model4（既定） | `2205363` | 8 | 1更新を確認 |
| Model5 W8 | `2205363` | 256 | 受理行動5,088件、モデル推論3,938件、収集8.73秒、公開20.89秒 |

256試合の値は1試行の動作確認である。ソースとバイナリの新旧交差拒否、Journal6の
契約とV3イベントを含む対象Rust回帰6件が成功した。対象Python回帰は250件成功、既存の
実サーバー試験4件をスキップした。独立レビューと指摘修正後の再レビューを通過した。
[実収集・再開・事前照合の集計](/mnt/gf_data/simulator-releases/2205363/validation/summary.json)
· [対象Python回帰のログ](/mnt/gf_data/simulator-releases/2205363/validation/pytest-serial.log)

## 実行環境

固定チェックアウトは `/mnt/gf_data/simulator-releases/2205363/simulator`、新規ラン向けNative
ホイールは同ディレクトリ階層の `wheels/` に保存した。同階層の `runtime/bin/python` を
新規プリセット先頭のコマンドで使う。1,000更新のプリセットは事前照合まで実行した。
[起動例](../../configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml)

旧Action TOML、実験ベース、HPOプリセット、Simulatorマニフェストが従来とバイト単位で一致する
ことを確認した。既存ランを再開する場合は、元のファイルとランが記録した実行環境を使用する。
[旧V3プリセット](../../configs/hpo/mlp-256-convergence-1000.toml)
