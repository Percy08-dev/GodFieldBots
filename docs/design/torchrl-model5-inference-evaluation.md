# TorchRL による Model5 推論サービスの隔離検証

## 対象

単一共有 TestServer を使う Rust Native 収集の Model5 W8 CUDA 推論を対象とする。TorchRL の公式 API で要求の受付、バッチ形成、搬送、返却を任せられる範囲と、その費用を調べる。推論結果が行動と履歴を前に進める条件は、既存の Native の受理に従う。比較の設計では既存の Model5 数値処理、PPO、HPO、Native Source、保存と監査を使う。

対象の実行経路は [ADR0059](../adr/0059-rust-player-cuda-batch-inference.md)、[ADR0086](../adr/0086-model5-parallel-base.md)、[ADR0090](../adr/0090-single-shared-testserver.md) による。別系統の Model3／Model4 Python 参加者向け TorchRL サービスは [ADR0053](../adr/0053-mlp-shared-batch-inference.md) を参照する。採用候補のサービスは Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7` の外部インターフェース §21.1 に従う。固定再生は既存の Simulator `2205363` の封印済みテープを元の意味で使用する。

## 実行構造

```mermaid
flowchart LR
    S[単一共有 TestServer] <-->|HTTP| R[Rust Native の試合・候補・入力生成]
    R --> A[Rust の受付と要求ごとの待機]
    A --> B[Python 境界と推論バッチ]
    B --> C[Model5 W8 と CUDA]
    C --> D[既存 CPU 抽選と暫定結果]
    D --> E[Rust が要求照合と行別受理]
    E -->|受理結果| H[参加者ごとの履歴を更新]
    E --> R
```

現在の Native では Rust FIFO が一度だけバッチを形成する。サービスを置き換える場合はこの境界の所有者を一つにする。TorchRL の `InferenceTransport` を通して既存 Rust FIFO を消費する方式では、PyO3 がトークンとバッファの貸出をつなぐ。公式 `ThreadingTransport` を受付に使う方式では、Rust が既存 FIFO への投入に代えて公開受付 API へ要求を渡せる仕組みが必要になる。後者は Native を経由する同期、数値行の所有権、呼び出し競合の実測が必要である。現在の FIFO の直後にもう一つの動的キューを配置しても、最初の形成待ちと元バッチ内の一括確定は続く。

参加者が参照できるのはその参加者の結果だけとする。対戦中のアクターは従来の候補順と関連する可視参照を持つ。チェックポイント、run／trial、試合、席、epoch、要求番号、revision、期限との対応を保持する。Rust の受理時だけ既存の参加者別 RNG と Python の履歴を前進させる。期限切れ、元トークンと異なる行、障害時は既存と同じ境界で停止・退役させる。モデルとポリシーバージョンは収集中固定する。別プロセスを使う設計では原本子プロセスとメモリ所有者の実際の終了まで、共有スロット、CUDA アロケーション、元の容量の貸出を維持する。

## 試験順序と比較単位

1. **A Native 対照。** 封印済みの固定グループで実行し、別試行で通常 FIFO の高負荷供給を測る。通常タイマーと CUPTI／検証出力は別試行に置く。
2. **B 同一プロセス。** まず公式 `InferenceServer` と `ThreadingTransport` に、形成済みの Native バッチを一つの診断要求として渡す。既存の Model5 サービス関数を直接呼ぶ対照と全く同じデータ、重み、形状別採点グループで、TorchRL 呼び出しの追加時間を測る。固定再生の全行が受理済みであることを確認してから履歴を進める。別試験の動的供給は、公式サーバーに行単位で送り、1試合1要求の範囲で応答後に次の記録済み行を供給する。動的条件のグループ構成と供給方式は個別に記録する。速度差の内訳を確かめるため、既存 Native 再生ビルドの dispatcher を公式 `InferenceServer` へ接続する比較も行う。接続は `InferenceTransport` を実装し、取り出した一つのバッチを公式ループへ渡す。Rust が返した受理マスクで履歴を更新し、次の取り出しに進む。退役も同じスレッドで処理し、予期しない失敗は元の dispatcher を取り消す。固定・通常形成とも A と同じ Rust producer と `ServingRow` を使う。
3. **C 共有メモリ。** 公式 `ProcessInferenceServer` と `SharedMemoryTransport` を、固定の CUDA 入出力で動かして IPC の成立と費用を確認する。
4. **D 固定スロット。** 同じ固定入出力を公式 `ProcessSlotTransport` に渡し、デフォルトの collate で CUDA のスロット専用経路を確認する。実データ全分布は可変候補数・履歴・長い log-prob を含む。単一の最大仕様に合わせたパディングを使う前に形状・容量と公開 API の制約を確かめる。

成分試験で与える `TensorDict` や結果には既存の参加者可視入力と要求対応情報だけを含める。固定記録の数値出力は検証用で、推論入力や後続 RNG の代用にしない。適合手段を見つけた C/D だけを全テープ比較に進める。C と D の機構確認に使う合成入力の速度を、Model5 の速度として扱わない。

## 判定条件

固定試験の同一グループで全候補の log-prob、value、抽選、参加者別の次 RNG、受理順、履歴を照合する。動的グループでは既存の `atol=rtol=1e-5` を使用し、抽選と次 RNG は一致を要求する。候補の切り捨ては行わず、パディング付きの場合は全有効候補の正規化と返す行長を検証する。実収集候補には隣接要求の内容・長さ・順序に対する数値の独立性、期限と退役、途中の子プロセス停止、容量レンジ上端の確認を求める。

数値、容量、単一受付の設計を通過した有望な構成は、単一共有 TestServer で256・512試合の各3回以上を現行 A と交互に測る。各回で自然終了、Source 監査、既存の PPO 更新と公開までの整合性を確認する。出力には decisions/s、actions/s、公開までの秒、CPU/ATen/CUDA 発行、CUDA の活動・アイドルとカーネル数、バッチ充填、入力構築、転送量、キュー滞留、CPU/GPU メモリ、重み準備、TensorDict と Rust 接続の費用を計測範囲とともに記す。試験で隔離できない科目や適用できない科目を区別する。通常採用はこの比較の後に判断する。

[検証結果と再現手順](../verification/torchrl-model5-inference-evaluation.md)
