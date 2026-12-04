# 0113 Model5 v7 HPO の既定の入口を Rust 評価版へ更新する

- Status: Accepted
- Date: 2026-12-03
- Decision owner: root

現在の新規起動は [ADR0117](0117-model5-v7-canonical-fixed-preset.md) に従う。
[起動と監視の手順](../hpo.md#model5-v7-の新規-hpo)

## 背景と決定

Model5 W8・グループ探索 v7 の新規 HPO は、[ADR0111](0111-rust-hpo-batched-evaluation.md) の
Rust 対戦・共有 CUDA バッチ推論と、[ADR0112](0112-rust-eval8-saved-audit.md) の Rust 原本監査を使う。
既存の起動コマンドで指定される `configs/hpo/model5-w8-grouped-v7.toml` を、収束診断の版5として登録する。
版5は版2の基礎実験・保存先・HTTP ログのパスを使う。実行設定で変えるのは、評価経路の
`rust-player-batched-v1`、評価の同時16組、保存後監査の8ワーカーの3項目とする。
uv 環境は版4の `configs/uv/model5-v7-native-audit` を使う。従来の入口名と運用パスから新規実行できるように、
このファイルについて一度限り入口を変更する。

版2の TOML は、同じディレクトリの `model5-w8-grouped-v7-v2.toml` に元のバイト列を保管する。
ハッシュは `9189ea16ccae689dcf9d5f15b871060ccd45e460340dd2efdc1b266097a7aaf0`。
移動を認めるのはこのハッシュの版2と、従来の入口を引き継ぐ版5の組み合わせに限る。
承認する版5のハッシュは `ac1248f74d2e06d7b480f5a95b1117dc1ef9cb8be499da26ae10c67934404e3a`。
版2の機能、参照設定、起動補助ファイルは従来の台帳情報を使う。移動後の版2と版5には通常の固定検査を適用する。

## 実行条件

この移行時の新規実行は、版5のファイルと `configs/uv/model5-v7-native-audit` を組み合わせた。
`/mnt/gf_data/ppo-hpo/model5-w8-grouped-v7` を再利用する際は、稼働している run がないことを確認して旧記録を退避する。
版4のパスを記録した既存実行を再開するときは版4のファイルを指定する。
版2の保存記録は元の絶対パスと TOML のハッシュを照合する。元の入力が必要な場合は、
移行前の Git リビジョン `d7d377553f32dd90eab21be1ea8810b3a0b61134` を記録されたチェックアウト位置で使う。
この移行後の版2を再現する場合は、当時の Git リビジョンで `model5-w8-grouped-v7-v2.toml` を指定する。

## 検証

移行前の Git リビジョンを基準に、HPO 25版、通常訓練19版、95ファイルの固定内容を照合した。
版2の元のバイト列と、版5で変わる実行設定が上の3項目だけであることを確認した。
版5のパスから CLI の `hpo validate` と実ファイルシステムの保存先検査を通し、対象128試験が成功した。
