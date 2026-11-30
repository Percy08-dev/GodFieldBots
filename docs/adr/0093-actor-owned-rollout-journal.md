# 0093 対象の HPO6 収集で試合タスク所有の Journal を使う

- Status: Accepted
- Date: 2026-11-30
- Decision owner: root
- Review: 設計と通常経路への移植をアーキテクチャ担当が確認
- Implementation: [設計](../design/actor-owned-rollout-journal.md)

## 背景

[ADR0075](0075-rust-rollout-journal.md) の Native Journal は、各 Act の前後で
mailbox を経由して原本を受理する。[ADR0090](0090-single-shared-testserver.md)
の単一共有 TestServer で Model5 W8 を使った隔離 PoC では、試合タスクに Journal を
移すと512試合の FIFO 受付率が中央値で20.9%、収集速度が9.5%増えた。
[PoC の計測と監査](/mnt/gf_data/model5-actor-journal-20261130-1zct6y/report.md)

## 決定

試合タスクへの所有権割当を引き継ぐ [ADR0096](0096-actor-journal-terminal-encoding.md) で、原本と候補列の符号化時点を試合終端に移した。

HPO6 の Model5 W8、Bots Tokio、固定版 `2e8435e` の単一共有 TestServer を選択済みで、
既存 Native Journal の耐久保存と一括投入の条件を満たす収集に適用する。
収集担当が保存済み run の設定と実際の収集計画から選択し、Native ライター作成時に
渡す。対象外の Native Journal は ADR0075 の受理経路を使う。

一括登録済みの Journal を Native scheduler が実行証跡と照合して試合タスクへ渡す。
試合タスクが Act 前の pending と Act 後の ACK を検証する。終端原本と Journal を
一つの mailbox 項目で Native ライターへ渡す。ライターは既存の終端・Replay・学習入力
検証を実行し、終端パケットを Python の永続化担当へ渡す。全体の受付順は監査時に
元のグローバル ID で復元する。障害時は Native の所有終了を確認してから記録資源を解放する。

## 代替案と影響

全収集で mailbox 受理を使い続ける案では、検証済みの構成でも行動ごとの受理待ちが
生じる。PoC の環境変数を採用スイッチにする案では、同一の保存済み設定から選択を
再現できない。今回の選択は run の有効設定と producer に結び付く。既存 run は
元の Python コード・Native ビルド・Simulator と保存済み期限で再開する。
Journal 6、候補 codec 2、GroupPack 1、HPO Source 13 とポリシー情報境界は維持する。
適用範囲を広げる際は、追加構成での所有権、数値対応と収集性能を確認する。

## 検証

通常 wheel の選択境界、固定版共有 TestServer の応答消失と writer 失敗、
小規模な連続更新と同一 producer での再開、512試合の従来 wheel 対照が通過した。
[採用検証](../verification/actor-owned-rollout-journal.md)
