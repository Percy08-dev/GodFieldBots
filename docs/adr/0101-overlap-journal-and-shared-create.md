# 0101 v7のJournal登録と試合作成を並行する

- Status: Accepted
- Date: 2026-12-02
- Decision owner: root

## 背景

[ADR0100](0100-actor-journal-cohort-registration.md) の一括登録後に、現行の試合タスクは共有Simulatorとの
接続確認、カタログ取得、Create、Create後の確認、両席のJoinを順に進める。各試合のCreateに必要な
試合枠とseedは登録前に確定している。隔離試作では512試合の初回判断返却が1.777秒から1.477秒になり、
2組の行動、候補、両席のヘッダー、終局結果が一致した。
[試作の計測](/mnt/gf_data/model5-v7-journal-overlap-20261202/paired-summary.json)

## 決定

- 正式v7の単独Native HPO6で、既存の試合タスク・同時数を使ってCreateまでをJournal登録と並行する。
  各試合は同じHTTPクライアントで既存の接続確認、カタログ取得、Createとその後の確認を進める。
  試合ID・試合枠の受領証跡は元の試合タスクが保持する。
- 元の計画に従ってJournalを一括登録する。全記録器と試合仕様を照合し、各試合への割り当てが
  成功した時点でJoinを解放する。解放時にmailboxの元の所有者、取消、最短期限を照合する。
  先に作成された試合は自分のJournalと解放通知を待つ。
- Join前に処理が失敗した試合は診断として扱う。IDが判明している未Join試合は元の試合タスクで
  回収を試み、未確定のCreateは残りの後始末期限内で共有TestServerの正常停止に委ねる。元の起動・
  登録スレッドは後始末前に終了を確認する。期限切れや停止の未確認を含む失敗した収集は、
  学習用Sourceの資格を得ない。
- 一括登録と試合開始の並行に対応するNative wheelを起動前に識別する。v7の行動設定、Journal 6、
  candidate-columns-v2、GroupPack 1、HPO Source 13、Native HPO rollout 10の契約を使う。
  保存済みrunの再開には従来どおり当該runを作成した実行元を使う。

## 検証条件

後続Journalの不一致、割り当て途中の失敗、取消と期限切れでJoinが解放されないことを確認する。
公開範囲、ヘッダーと候補列、Source監査、旧wheelの拒否と同一producerでの再開を照合する。
512試合で既存版と初回返却・収集時間・出力を比較し、採用後に256・512試合の時系列を記録する。
[製品wheelの検証](../verification/overlap-journal-and-shared-create.md)
