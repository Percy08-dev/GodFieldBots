# 正規収集の単一共有TestServer

**実装前設計。** Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7` の
Shared TestServer契約に接続する。旧seedペア構成の基準と今回の移行目的は
[隔離検証](../verification/model5-simulator-process-topology.md)を参照。

## 契約と所有権

```mermaid
flowchart LR
    P[固定済み収集計画と席交換] --> O[収集単位のプロセス所有者]
    O --> S[単一Shared TestServer]
    O --> W[既存のNative実行とSource書き込み]
    W --> C[既存の同時試合枠]
    C --> A[試合枠の冪等Create]
    A --> J[各ゲームのJoinと対戦]
    J --> R[両席Replay・Delete・終端記録]
    R --> X[全Nativeタスクの完了]
    X --> Z[共有サーバーの正常停止・圧縮確定]
    Z --> Q[既存のSource確定・監査]
```

- Pythonの収集所有者が全EpisodeGroupから同じseedと順序のseed plan v1を作る。
  `slot_id` は一意な既存episode ID。planは正規JSONとし、その実バイトのSHA-256を照合する。
  管理トークンとseed planは収集作業領域の専用ディレクトリ内に権限0600で作成する。
  authは管理HTTP専用。Source、方策、ログ、例外、TOML、チェックポイントには保持しない。
- `ManagedServer` の既存リース、子プロセス開始、終了待ち、強制停止と掃除の所有権を利用する。
  共有の起動引数・info検証・子Tokio設定を追加する。共有infoはschema 1の別のJSONオブジェクト。
  ループバック、instance ID、plan digest、枠数、容量、実効設定を確認し、起動情報と認証済み
  `/debug/v1/test-server/shared/info` の一致を確認する。旧起動v1/v2は既存のreaderを維持する。
- 試合枠と受理済みGameIdはNative actorが結ぶ。既存の同時試合Semaphoreの内側で、管理
  `PUT /debug/v1/test-server/shared/slots/{slot_id}` にinstance headerと正しいseed fingerprintを渡す。
  201/200のclosed receiptを照合し、202は同じ枠を期限内に待機する。応答消失・一時的容量不足・
  再試行可能な永続化エラーは、同じinstance・枠・fingerprintと既存の絶対期限を維持して再試行する。
  違う枠の再割当とHTTP POSTによる代替Createは行わない。Join以降は既存のV3ゲーム進行。
  トークンはNativeへ私有ファイルの参照で渡し、ゲームや方策の入出力から分離する。
- アクターの既存の全件登録とSemaphoreを使い、独立したゲームのCreate・Joinを進める。
  共有モードでは総数が同時数を超えても、全件をSourceに事前登録してからゲームをキューへ送る。
  共有分岐では既存のどちらの終端搬送でも全件事前登録する。Native Journalを選ぶ既存条件と、
  旧構成で全件を同時枠に収める条件は保持する。
  サーバー設定は共有最大同時枠とTokioワーカー数、試合総数とBots側同時上限は既存の収集計画。
  実際のNative同時枠が共有枠を超えないよう開始前に照合する。共有枠はplan総数を上限とする。
  1収集につき1プロセスで、サーバー間の振り分けを設けない。
- Writerの記録受理とNativeへのACKは対戦と並行して続ける。サーバーは全試合のReplay、
  終端書き込み・ACKとNativeタスクの完了確認後に終了させる。
  Shared TestServerの終了コード0は全作成ゲームの完全圧縮記録とHTTPログflushの確認を含む。
  この状態を既存のSource確定と学習適格性の前提にする。標準Replay取得と既存の監査を保持する。
  共有HTTP診断は収集単位の1ストリームとし、全終端行の件数を突き合わせる。
- 失敗・取り消し時は元の子・接続・Writer・GPU容量の所有者が既存の絶対cleanup期限で清算する。
  不確実なCreateでは同一インスタンス内の同一枠だけを参照する。共有プロセスを再起動して同じ
  収集を継続せず、既存の失敗・再開規約を適用する。ログ・保存・停止の証拠が欠けるデータは不適格。

## 互換性と適用範囲

新しいSimulator固定版を既存のV3ゲーム入力契約に登録し、ビルド・spec inventory・実行inodeを
既存のreceiptで照合する。公開V3のAction・Observation・候補・Replayの版は既存どおり。
新しい選択用サーバー設定は既存設定と区別し、採用前は明示選択する。従来の正式runは自身の
設定と旧版receiptを使って監査・再開する。論理ペア、保存のepisode形式、Native Sourceと学習契約は維持。
manifestの論理グループ配列に1つの共有startup／停止receiptを反映する。
共有という明示的証拠、単一instance、完全な計画に対してのみ同じ物理receiptの参照を許可する。
Nativeが検証した各試合のclosed Create receipt（枠ID、created、GameId）を論理グループに結び付ける。
監査では保存済みschedule、seedと共有容量からseed planを再構築し、起動のplan digestに照合する。
全枠について終端記録とReplayに使ったGameIdの一致・一意性を確認する。receiptへの認証情報の記録は不要。
既存のRustMatchPump経路を使う通常PPOとHPOの学習収集を対象とする。HPO評価・最終評価は
独立したPython Environmentの入口を使うため、その席交換ペア管理と起動証跡を保持する。
評価で使われるSimulatorバイナリは学習親の固定版と同じとし、学習と評価のSourceは別々に検証する。

## 検証と採用

型・認証・期限・Create再試行・収集単位の正常停止を検証する。最初に新しい固定版で小さい実機試行を
通し、Source監査・再開を確認する。Model5 W8、同じ重み・seed、正規保存で256／512試合を測る。
単一プロセス内で1／2／4／8／16ワーカーを予備比較し、有望条件を反復する。512の実同時試合数を
別計時で確認し、通常性能とCUPTI・PMUを分離する。同一リビジョンの旧構成を性能対照に使える。
通常設定の切替は正当性・復旧・性能の検証後に判断する。
