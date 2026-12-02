# 試合タスク所有の Native Journal

## 対象

ADR0075 の Native Journal は、収集ごとに受理経路を選ぶ。最初の採用範囲は ADR0090 の
単一共有 TestServer を明示選択済みの HPO6、Model5 の8フレーム窓、Bots の Tokio
スケジューラー。既存の Native Journal 条件をすべて満たす収集に限る。条件には権限の
ある Native PPO Source、tmpfs から耐久保存先への一括書き込み、全試合が Bots の
同時実行上限内に収まることを含む。対象外の Native Journal は既存の mailbox 経路を
使う。検証環境は Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、
Gameplay v3、Journal 6、候補 codec 2、GroupPack 1、HPO Source 13。

収集側の `RustPlayerCollector` が既存の物理保存判定と、run に記録されたモデル・
スケジューラー・Simulator 設定から採用を決める。`RustPlayerStorage` は収集ごとに
決定を private Native writer 作成に渡す。Native は選択を登録完了から終端受領まで
保持する。PoC の環境変数、FIFO トレース、actor 詳細計時を通常版から外す。公開設定や
保存形式の拡張を要しない。採用版で作成した run を同一 producer で再開すると、
同じ保存済み設定と各収集計画から選択が再現される。従来ビルドで作った run の再開は
既存の runtime binding と期限を使用する。

[ADR0100](../adr/0100-actor-journal-cohort-registration.md) のv7一括登録では、共通宣言と
Simulator実行証跡を収集単位で渡す。試合ごとの設定は元の計画と照合する。Rustが全件の
記録器を準備してから、mailboxの所有状態と期限に従ってコホートを登録する。Journal用の
初期探索乱数表現は旧形式の照合で必要になった時点に生成する。v7の起動は一括登録に
対応するNative wheelを使う。

[ADR0101](../adr/0101-overlap-journal-and-shared-create.md) のv7では、既存の試合タスクが接続確認から
Create後の確認までを先行する。Journalの一括登録と、元の仕様との全件照合・割り当てが終わると
Joinを解放する。Join前に失敗した場合は元の試合タスクと共有TestServerが、残りの後始末期限内で
Createの回収を試みる。

## データの所有と障害処理

PoC `91d6222` の所有権移譲と既存の検証器を使う。既存の一括バインド完了後、
Native scheduler が全試合の run、trial、episode、実行証跡と期限を照合して各
試合タスクへ Journal を一度だけ渡す。pending は Act の前、ACK は次の行動の前に
検証する。封じた状態は終端原本と同じ mailbox 項目に移る。Native writer だけが
元の登録と照合して一度取り出し、既存の終端・Replay・学習入力検証を行う。
既存の終端パケットを Python の永続化担当へ渡し、監査用の受理記録は drain 終了後に
全体の ID 順で返す。Simulator の情報境界は外部インターフェース §21.1 に従う。
生存する原本・Journal のバッファは既存の記録予算、検証作業は既存の workspace を使う。

失敗時は既存の区分、取消、実行期限と後始末期限を使う。Act 応答が届かない場合は
受理した pending を異常終了証跡で保持する。検証不能や writer 失敗では受付を閉じ、
Native の試合タスクと mailbox 項目から所有がなくなるまで予約と一時領域を維持する。
確定済みの自然終了、正常停止、永続化監査の条件は既存の Source 公開境界で確認する。

## 確認手順

- 保存済み構成に基づく選択について、対象と各境界の非対象をテストする。元の所有権、
  記録比較と取消のテストを移し、固定版共有 TestServer で Act 応答消失と writer 失敗を
  注入して回収、未 ACK の証拠、Source の非公開を確認する。
- 通常の配布 wheel と入口で、少数試合の一括収集を同じ host で2回連続実施して停止し、
  同一ビルドと保存済み設定で再開する。各世代の自然終了、Source、Journal、Replay と
  Python 学習入力を独立に監査する。既存の producer 照合も回帰確認する。
- 同じ RTX 5070 Ti、seed 17、W8/G0、共有 TestServer 1ワーカー、512試合、Bots Tokio 16、
  バッチ幅32・形成1msで、配布 wheel と `e9b6c99` の従来 wheel を fresh で比較する。
  512自然終了、8,225モデル判断、10,469受理行動と軌跡・数値を照合する。
  収集判断/秒、公開時間、観測 PSS、記録予約ピークを保存する。PoC の FIFO 改善の
  証拠は既存の3組を参照する。通常計測に FIFO トレースは使わない。
