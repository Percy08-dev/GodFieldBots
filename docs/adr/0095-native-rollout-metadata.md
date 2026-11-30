# 0095 Native PPO の rollout に判断値を一度だけ保存する

- Status: Accepted
- Date: 2026-12-01
- Decision owner: root

## 背景

[ADR0094](0094-neural-pt-persistence.md) で Native PPO の学習入力は PT に移行した。
Native の `rollout.json` には、PT にも入る選択・旧 log-prob・旧 value と、位置から
導出できる配列キーが残った。W8 の対照計測1組目の JSON は256試合で4,610,468バイト、
512試合で9,441,109バイトだった。
[対照計測の記録](../verification/neural-pt-persistence.md#256試合と512試合の対照計測)

## 設計

- Rust の学習入力を `_RustTrainingRollout` から保存する経路を対象とする。Model5 の
  Native HPO6 を含むこの経路は、通常 PPO に schema 9、HPO に schema 10 を書く。
  対応する旧 PT schema 7・8 は既存どおり監査・診断で読み取る。既存 run の再開には
  記録済み producer の照合を使う。
- 新しい JSON から各試合の `selections`、各フレームの `payload_key`、`token_prefix`、
  `event_token_prefix`、各 event block の `key` を外す。JSON は試合・フレーム・区間順、
  Source のハッシュ・公開入力の束縛、閉じ方と結果、HPO の更新対象選択と更新レシピを保持する。
  PT は既存の配列キー、形状、dtype、保存順と値を維持する。既存の連続テンソルから別のコピーを作らずに書く。
- 完全監査では試合番号、フレーム位置、event block の開始位置から PT のキーを導出する。
  `Selection` は PT の `selected`、`old_logprob`、`old_value` と、既存の JSON の
  `policy_version`、`table_hash` を使って復元する。保存前の Rust 側の行照合が、選択値と
  FP32 スコアの f64 への拡張値を Journal とビット単位で一致させている。
  Source 対応ダイジェスト、配列の型・形状・所属、トークン再生成、GAE と学習対象順の検査を引き継ぐ。
  旧 schema の読み込みでは、JSON と PT の照合を引き続き行う。
  [行照合](../../native/src/player_runtime/training.rs#L442)
- 保存・再開監査の制御側は新旧の数字 schema を明示的に受理する。完全監査は既存の
  1回の PT 取得から再構築する。Model5 の診断ツールも順序からトークンキーを導出する。
  schema 3〜6 の構造化保存、チェックポイント、ハッシュ設定、Simulator と方策入力契約は
  現行の契約を使う。競合・保存失敗、ファイル同一性の責任は既存の所有側にある。
- JSON の実際のバイト数と既存のフレーム再構築用予約を使う。保存時に新しいテンソルや
  1行ずつの JSON オブジェクト群を追加しない。

## 代替案と検証

判断レコード全体を PT に移す案は元のスコアと選択を二重に保持する。
Journal の再読で埋める案は通常の取得や診断に別の I/O を追加する。
既存の PT 配列と検証済みの識別情報から復元すれば、それぞれの追加コストを省ける。

対象 schema の書き込み・読み込み、新旧の Source 照合、配列長や Source の対応が崩れた
場合の拒否と診断ツールの互換性を検査した。W8 実データに対する JSON の削減量と、
検証に用いた Simulator の版と schema は検証記録に記載する。
[検証記録](../verification/neural-pt-persistence.md#native-rollout-の重複保存削減)
