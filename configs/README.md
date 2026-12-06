# 設定プリセットの版管理

[版台帳](preset-releases.toml)で HPO と通常訓練を分けて管理する。版は種別・系統・整数の組で識別する。
たとえば `hpo/mlp-convergence` の版1は旧1,000更新設定、版2は Model5 W8・グループ探索 v7、
版3は同じモデルと評価編成を Rust・共有 CUDA バッチ推論で実行する設定、
版4はこの構成に Rust での保存済み原本監査を加えた設定、版5は版2のファイル名と保存先で同じ評価設定を使う構成を指す。
従来の対戦構成を使う Model5 W8 HPO は [版6](hpo/model5-w8-grouped-v7.toml) と
[版6のuv環境](uv/model5-v7/pyproject.toml) を使う。学習相手v2と縮小Eagerを使う新規実行には、
[版7](hpo/model5-w8-grouped-v7-compact-eager.toml) と[対応wheelを固定したuv環境](uv/model5-v7-opponents-v2/pyproject.toml)を使う。
現在の Native HPO 実装では、この入口から旧チェックポイントの一括整理と容量走査の改善が有効になる。
[版8](hpo/model5-w8-grouped-v7-compact-eager-v8.toml)は、登録済み版7の学習・評価設定で
新規キャンペーンを別の保存先に作る。起動には同じ uv 環境を使う。
[版9](hpo/model5-w8-grouped-v7-compact-eager-v9.toml)は、新しい保存先で試合作成と
旧ファイルの整理を並行する。並行時の writer 専用枠は8 GiB。版8と同じ uv 環境を使う。
[更新間隔の実測](../docs/verification/native-hpo-update-transition.md)
版2〜5の記録と設定は当時の Git リビジョンから参照する。
[入口の統一と過去の設定の参照先](../docs/adr/0117-model5-v7-canonical-fixed-preset.md)
プリセットの版は TOML の `schema_version`、モデルの版、Simulator リビジョンとは独立している。

| 台帳の種別 | 実行する設定 | 入口 |
| --- | --- | --- |
| `hpo` | `configs/hpo/` の `kind = "ppo-hpo"` | `gf-bots hpo run` またはその版の起動例 |
| `training` | `configs/experiments/` の通常訓練用 `kind = "experiment"` | `gf-bots train` など、その版の起動例 |

行動、モデル、前処理、訓練部品、HPOの基礎実験は各入口から参照する。実行には台帳の `entry` を
`--config` に指定する。保存済み実行を再開するときは、その実行が記録した版と実行環境を使う。

## 後継版を追加する

Native 評価に対応するモデルの新規 HPO プリセットでは、Rust の対戦ランタイムと
共有 CUDA バッチ推論を標準の評価経路にする。Eval8 を保存する場合は、対応する Native wheel と
`operating.checkpoint_evaluation.audit_workers` を指定し、保存後監査にも Rust を使う。
Model5 W8 の新規 HPO では、攻撃順序を修正した v7 を使う。旧列挙は新規実行では非推奨とし、
公開済み設定の検証には、それぞれの版の生成器と Native wheel を使う。
Python の Fresh 評価は、公開済みの旧版の実行と比較に使う。
[評価ランタイムの実測](../docs/verification/model5-v7-native-batched-evaluation.md) · [保存後監査の実測](../docs/adr/0112-rust-eval8-saved-audit.md)

1. 直前版をもとに、種別に合った既存ディレクトリへ別名で TOML を追加する。公開済みの入口と参照先は元のパスと内容を保つ。
2. 変更が必要な参照設定も新しいパスへ追加し、後継版から参照する。相対パスはその設定ファイルの位置から解決される。
3. 直前版の実行経路と機能を確認し、後継版に引き継ぐ。機能を削除する場合は、対象の系統と版、削除理由、利用者への影響と旧版の扱いを Accepted ADR に記録し、台帳の `removed_features` から参照する。
4. 台帳に同じ種別・系統の次の版を追加する。`features` には検査対象の機能、`support_files` には専用の uv 設定などローダーの参照外にある起動補助設定、`[files]` には設定の SHA-256 を記録する。複数の版が同じパスを参照する場合は一つのハッシュを共有する。
5. 実効設定と実行経路をレビューし、記録の読取りや再開の互換性を必要な対象試験で確認する。既存層の制約を変える場合は [AGENTS.md](../AGENTS.md) のアーキテクチャレビューを適用する。

## 検査する

リポジトリ直下で実行する。

```sh
uv run --no-sync python tools/check_config_presets.py --base-ref HEAD
```

作業中の変更は `HEAD`、コミット済みの変更は取り込み先の基準リビジョンを `--base-ref` に指定して
検査する。検査は既存ローダーで各入口とその参照先を読み、TestServer設定と宣言した起動補助設定を含む
入力のハッシュ、版の連続性、検査対象の機能、削除時のADR参照、および基準リビジョンからの追記を確認する。
削除の新規承認には `Accepted` が必要で、既に承認・登録済みの版では後に `Superseded` になった決定も追跡する。
機能ごとのADRの妥当性、検査に現れない利用者向けの挙動、旧実行の再開、実機の動作はレビューと検証で確認する。
[版管理の設計](../docs/adr/0108-versioned-config-presets.md)
