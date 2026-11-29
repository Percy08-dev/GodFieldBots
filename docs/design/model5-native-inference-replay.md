# Model5 W8 Native推論再生の診断設計

状態は実験計画。現行CUDA W8の採点コード、`inference_mode`、FP32、seed 17のG0と、通常保存・HTTP
errorsのSimulator `2205363` を用いる。診断は隔離コピーで実行し、記録と性能計測は別実行にする。
新しい通常実行レシピやHPO Sourceは作成しない。
[既存の経路差](../verification/model5-inference-service-hypotheses.md) ·
[スレッドとCUDAの監査](../verification/model5-pytorch-best-practices.md) ·
[現行W8の適用範囲](model5-pytorch-runtime-experiments.md)

## 経路とデータの所有者

Rust Actorが同一の本人可視観測・区間イベント・規則と順序付き候補から生成した
`ServingRow` を、Rustの受付で記録する。これは個別意思決定のNative ABIに対応する型付き行で、
Pythonで形状ごとにPackingする前の入力である。正規試行が確定したJournal／Replayの同一要求には
元の観測・手札とカード個体、候補とカード使用順、参加者の可視イベントが記録される。
診断の要求IDで結合できることを件数と対応サンプルで照合し、不一致や取得不能な箇所を記録する。
変換前のSource側とNativeで受理した数値行を区別して管理する。

記録する要求は受付順のトークン、元のIdentity、sampling seed、Rustの受付単調時刻、数値行。
採点時のRNG、Nativeバッチの実行行順、Pythonの実行グループ、有効行数、結果の全log-prob／value／
抽選結果／次RNG／受理マスク、初回観測からの履歴継続、試合退役を対応するIDで記録する。
既存のTraceとSourceを利用できる項目は重複記録を避ける。収集結果と診断テープを署名された
Sourceと混同せず、観測にゲームの隠れ状態を追加しない。保存先は権限制限した
`/mnt/gf_data/model5-native-replay-20261129` の試行単位とする。

## 再生方式

再生用のNative投入は通常の `Dispatcher` と行の全検証、participant RNG、Promise、退役チケットを使う。
Pythonは通常のサービススレッドと `next_work → evaluate_sequence → submit_rows →
accept_sequence` を使う。無関係なActorとHTTP・保存は再生の対象外とし、CUDAの実際の
DeviceAccountとshape／履歴容量を同条件で構成する。受理前の次回要求を採点せず、同じゲーム内の
観測順を保つ。記録時のdeadlineは絶対単調時刻なので、再生の起点に合わせてのみ張り直す。
照合には期限以外の識別を用いる。通常の期限・容量検査を通し、rejectがあれば結果と測定を区別する。

| 条件 | 実行する区間 |
| --- | --- |
| A | 同テープのPyO3 export後に相当する行で、現在のPyTorch採点・抽選・履歴受理を固定構成で再生 |
| B固定 | 収集で受理した型付きNative行を、収集順のバッチ境界を保つ診断用形成制御で投入。共通のRust FIFO処理、PyO3、DeviceAccount、採点、全行照合、通知、履歴受理を通す |
| B最大負荷 | 同テープを試合ごとの因果制約のもとで次を直ちに投入し、通常FIFO・通常形成期限へ渡す |
| B到着時刻 | 同テープの到着相対時刻を再現して通常FIFOへ投入。元の供給率で制約された再生として扱う |
| C | Bと同じ経路を、正規のHTTP・保存設定のSimulator負荷と同時に実行 |
| D | 256／512試合の正規収集。SimulatorのHTTP、観測・候補生成、書き込み・Source確定を含む |

B/C固定の計測ではテープのデコードを先に終え、診断用バッチ境界以外は同じ取り出しを使う。
固定の供給制御時間も測る。Rust候補生成・Raw観測からのトークン化はD側の処理なので、B/Cの
受理以降の費用から区別する。B到着時刻は最大処理能力の推定に使わない。Dはrecordなしの
通常試行と、テープ取得・時系列用の試行を分ける。

## 正当性と計測

同じ行と重みに対して固定グループで全log-probとvalueを既存基準内で照合し、抽選と次RNGは
完全一致を要求する。RNGと履歴は各再生で実際に計算し、オラクルからサービスへ入力しない。
通常FIFOの動的形状ではFP32の丸め差を測定し、受理や後続入力との不一致を報告する。
実ゲームの正規Source監査、容量、退役、既存の境界は維持する。

速度用はCUPTIを切り、原則各規模3反復を交互に実行する。詳細時系列は別計測で、採点TIDのCPUクロックと
Linux runnable待ち、PyO3 detach/attach、Rust受付／形成／コミット、Pythonの子区間とCUDA操作を取得する。
ネストされたATenイベント／CUDA API／GPU活動は個別の時間和集合を用いる。相互に重なる区間を足さない。
前回の汎用PMU値を活用し、同じゲストで利用可能な追加イベントを調べる。負荷再生はSimulatorとループバック
HTTPクライアントを含む。D全体の負荷の完全再現とはみなさず、未再現の区間を示す。
