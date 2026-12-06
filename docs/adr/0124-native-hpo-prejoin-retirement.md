# 0124 Native HPO の試合作成と旧チェックポイント整理を重ねる

状態は Accepted。対象は学習相手v2を使う明示選択の Native HPO6。

## 背景

[ADR0123](0123-native-hpo-update-transition-durability.md) の一括整理と容量走査を
使い、次の収集 writer の枠を両方式で8 GiBに固定して比較した。
前の PPO 数値更新から次の全256試合の終局まで、4回の中央値は
6.2264秒から5.9294秒になった。収集確定までは6.9252秒から6.5205秒。
初回モデル応答は3.602秒から3.617秒だった。初回応答は補助指標とし、
採否は学習から次の収集までの同じ起点で比較する。
[前回の生記録](../verification/native-hpo-update-transition.md)

## 決定

新しい HPO6 の設定 `operating.prejoin_retirement_workspace_bytes` を指定した
実行で、新世代を確定し前の Source とキャッシュを整理した後、次の試合の
Create と不要ファイルの整理を重ねる。試合タスクと Journal の受け渡しには
[ADR0101](0101-overlap-journal-and-shared-create.md) の Native prejoin を使う。
前のファイルの削除は実際の親の所有スレッドで行う。Join の解放には親の
整理と Journal の登録が両方成功していることが必要。

writer 専用枠を採用するには、同じ Source 帳簿に親の予約も収まることが
必要。容量が不足する場合や、対象外の収集、評価、休止、終了の区間は
直列で整理する。既存の停止判定は削除予定分を見込まず、整理した実容量で
確認する。Create 投入後の失敗は元の prejoin の終了処理を使い、
試合の再投入や途中の学習データの確定には進まない。

新規キャンペーン用の[プリセット版9](../../configs/hpo/model5-w8-grouped-v7-compact-eager-v9.toml)は、
登録済み版8の学習・評価設定と8 GiBの専用 writer 枠を使う。公開済み設定の
入力内容、保存済み設定を読む条件、Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、
旧ファイルごとの保存済み書式は維持する。

## 代替案

現在の Source 予算を全て writer に渡す構成で並行させるには、使用開始前の
writer に一時的な予算を与えて後で増やす変更が必要になる。検証済みの
専用枠を採用対象に指定する方が、既存 writer の所有関係と無指定時の
設定を保持できる。

## 検証

設計と実装の適合・正しさを独立レビューした。版9の起動、CUDA での
Create、整理と Join の順序、失敗時の終了、保存ハッシュと休止・再開を確認した。
以前の同一枠対照で測った短縮は、配布経路の単独 run では再現を確認していない。
[検証記録](../verification/native-hpo-update-transition.md)
[設計](../superpowers/specs/2026-12-06-native-hpo-prejoin-retirement-design.md)
