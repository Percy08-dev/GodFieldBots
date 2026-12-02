# 0100 v7の試合タスク用Journalを収集単位で登録する

- Status: Accepted
- Date: 2026-12-02
- Decision owner: root

## 背景

512試合の試作計測では、Journal登録の中央値は0.544秒だった。登録JSONは計14.71 MBで、
512回のRust呼び出しで同じルールとSimulatorの実行証跡を繰り返し渡していた。Rustの
詳細計時では解析が43.6 ms、解析後のヘッダー組み立てと記録器の作成が333.9 msだった。
試合タスク所有Journalでは、各席の探索乱数は試合タスクが保持している。
[試作の比較](/mnt/gf_data/model5-v7-journal-optimization-20261202/startup-summary.json) ·
[解析時間の内訳](/mnt/gf_data/model5-v7-journal-parse-20261202/registration-parse.json)

## 決定

- [ADR0099](0099-grouped-discard-defense-equivalence.md)の単独Native v7で、試合タスク所有Journalの
  全試合を一括登録する。run、収集バッチ、ルール、分類、実行証跡は一度渡し、Rustで共有する。
  試合ごとの計画照合と各席のヘッダーを維持する。計画ハッシュの対象外である実行証跡は
  コピー前に除く。
- すべての記録器を準備してから登録する。登録確定と試合への割り当てを、元のmailboxの
  所有者・取消・期限に従わせる。取消が先に成立した場合は登録成功を通知しない。
  すでに登録したコホートの回収には既存の後始末を使う。
- Journal writer内の検索乱数表現は、旧経路で照合に必要となった時点で同じseedから生成する。
  試合タスクは、実際の探索に使った乱数状態を従来のJournal形式で記録する。
- 行動設定に `public-card-instance-grouped-v7` を使う。起動時に一括登録対応wheelを識別し、
  保存済みのrunはそのrunを生成した実行環境との照合を通して再開する。Journal 6、
  candidate-columns-v2、GroupPack 1、HPO Source 13、Native HPO rollout 10の契約を使う。

## 検証条件

固定入力で両席のヘッダー、乱数表現、候補列を照合し、無効な登録と取消競合で部分登録を残さないことを
確認する。旧wheelの起動拒否、新wheelでの新規実行・再開、異なるproducerでの再開拒否を
確認する。512試合では登録の短縮と行動・候補・終局結果の一致を測る。
[製品wheelの検証](../verification/actor-journal-cohort-registration.md)
