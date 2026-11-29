# TorchRL と Model5 W8 CUDA 推論の比較

[隔離試験の設計と構造図](../design/torchrl-model5-inference-evaluation.md) · [Native 固定再生の原本](model5-native-inference-replay.md) · [単一共有 TestServer の正規収集](single-shared-testserver.md)

[通常計測・全行照合・プロファイル集計の保存先](/mnt/gf_data/gfb-torchrl-control-WPdZIZ/evidence) · [A の詳細プロファイル](/mnt/gf_data/gfb-torchrl-control-WPdZIZ/evidence/native-512-profile-detail.json) · [B の詳細プロファイル](/mnt/gf_data/gfb-torchrl-control-WPdZIZ/evidence/bridge-512-profile-detail.json)

## 調査した版と API

Bots `1cd7c231ef1f8fdd75c7d2dccfd4ac5fbad4541f` を対象とした。既存の optional extra `shared-inference` が TorchRL `0.15.0`、TensorDict `0.15.2` を固定する。RTX 5070 Ti、WSL2、Python 3.14、PyTorch `2.14.1+cu132`、CUDA 13.2 で、事前に隔離されていた既存再生環境から両方の import を確認した。wheel の依存指定は TorchRL が `torch>=2.11.0a0` と `0.15.2<=tensordict<0.16.0`、TensorDict が `torch>=2.11.0a0`。CPython 3.14 Linux x86-64 wheel が供給されている。実行環境に install や更新は行っていない。[TorchRL のリリース](https://github.com/pytorch/rl/releases/tag/v0.15.0) · [TorchRL 0.15.0 の wheel](https://pypi.org/project/torchrl/0.15.0/) · [TensorDict 0.15.2 の wheel](https://pypi.org/project/tensordict/0.15.2/)

版指定の公式文書と対応するインストール済み wheel の Python ソースを照合した。表のファイル名は `torchrl/modules/inference_server/` 以下の 0.15.0 の実装を指す。ユーザー指定の 0.14 のガイドも確認し、選定と実測の基準には 0.15.0 の挙動を使った。[公式 0.14 ガイド](https://docs.pytorch.org/rl/0.14/reference/modules_inference_server.html) · [TorchRL 0.15.0 ソース](https://github.com/pytorch/rl/tree/v0.15.0/torchrl/modules/inference_server)

| API | 仕様と Model5 への適合性 |
| --- | --- |
| `InferenceServer` / `InferenceServerConfig` | 1つの transport を受け取り、1ワーカーが `wait_for_work`、drain、collate、forward、結果分配を行う。`min_batch_size` 未満なら最初の drain 後に timeout まで待つ。Native の先頭受付時刻を基準にした形成期限とは起点が異なる。`_server.py:1060–1113`、`_config.py`。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.InferenceServer.html) · [設定](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.InferenceServerConfig.html) |
| `InferenceTransport` / `ThreadingTransport` | `submit`／`drain`／`wait_for_work`／`resolve` 系の Python API。Threading は in-process キューと要求ごとの Future、テンソルのスロットコピーなし。Rust から使うには PyO3 接続が必要。既存 Rust dispatcher を単独キューとして使うなら、このインターフェースの薄いアダプターと Native 受理・失効・退役の接続が必要。`_transport.py:13–91`、`_threading.py`。[基底 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.InferenceTransport.html) · [Threading](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.ThreadingTransport.html) |
| `SlotTransport` | 同一プロセスのクライアント別スロットと完了イベント。`preallocate=True` は初回入力を元にしたスロットを用意して以降はコピーする。1クライアントにつき同時1件。通常の `InferenceServer` の collate／返却を通る。`_slot.py:96–190`。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.SlotTransport.html) |
| `SharedMemoryTransport` | 固定 CPU request／response スロットと multiprocessing キュー。クライアントは宣言済みテンソルをコピーしてスロット ID を通知する。応答も行別にスロットへコピー。空きスロット待ちが backpressure。`_shared_memory.py:106–135,227–265,296–324`。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.SharedMemoryTransport.html) |
| `ProcessSlotTransport` | クライアント別に固定 CPU 共有バンクを確保。1クライアント同時1件、セマフォとスロット別イベントで通知。借用結果の `copy_result=False` は次の使用までの寿命を持つ。公開 `submit` はスロットへコピーする。定義済み spec を満たす CPU tensor が必要。`_process_slot.py:98–183,259–350,375–481`。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.ProcessSlotTransport.html) |
| `ProcessInferenceServer` | `spawn` 可能な policy factory で専用子に重みをロードし、準備を通知する。計測を含む制御 API を持つ。正常終了が必要な運用では元の子プロセスの終了を別途確かめる。`_server.py:1318–1414,1644–1748`。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.modules.inference_server.ProcessInferenceServer.html) |
| `AsyncBatchedCollector` | `AsyncEnvPool` と `InferenceServer` で Python 環境の step、推論、遷移の集約を所有する。process-slot 構成では Python の環境ワーカーが専用プロセスと直接やり取りする。現在は Rust が HTTP、候補生成、revision、Native Source を所有するため、Collector の採用は別の収集基盤移行になる。`torchrl/collectors/_async_batched.py` の `AsyncBatchedCollector` と process-slot 構築参照。[公式 API](https://docs.pytorch.org/rl/0.15/reference/generated/torchrl.collectors.AsyncBatchedCollector.html) · [0.15.0 ソース](https://github.com/pytorch/rl/blob/v0.15.0/torchrl/collectors/_async_batched.py) |
| `TensorDict` | 通常の `stack` は同じ leaf 形状が必要。`lazy_stack` は異なる形状を行のまま保持でき、`get(..., as_list=True)`、`as_padded_tensor=True`、`as_nested_tensor=True` などで読める。既存の dense Model5 演算を jagged tensor に変換する機能はない。`tensordict/_td.py` と `_lazy.py`。[公式の可変長データ](https://docs.pytorch.org/tensordict/0.15/concepts/stacking.html) · [0.15.2 ソース](https://github.com/pytorch/tensordict/tree/v0.15.2/tensordict) |
| `WeightSyncScheme` | shared/process 等の重み配送と同期、適用時のポリシーバージョン情報を提供する。shared 非 atomic は学習更新を直接見せるため本件の重み固定契約と両立しない。atomic でも呼び出し単位の原子性であり、収集全体の版固定は呼び出し側の責任。試験では固定した G0 を各サービスの準備時に選ぶ。`torchrl/weight_update/weight_sync_schemes.py:346`。[公式仕様](https://docs.pytorch.org/rl/0.15/reference/collectors_weightsync.html) · [0.15.0 ソース](https://github.com/pytorch/rl/blob/v0.15.0/torchrl/weight_update/weight_sync_schemes.py) |

### ProcessSlot の CUDA 経路と可変長の制約

`ProcessSlotTransport` の fast path は、既定または `lazy_stack`、`maybe_dense_stack`、`torch.stack` のいずれかを collate に指定した場合に有効になる。スロットから pinned host request へ gather し、GPU の再利用可能な request buffer に非同期コピーする。forward の後に宣言済み response leaf を pinned host buffer へ非同期コピーし、同じ CUDA stream の Event を1回待ってから response スロットへ scatter する。完了は要求ごとに通知される。次の採点バッチは同じサービスワーカーが Event 待ちと返却を終えてから進める。共有メモリ型の C と、独自 `collate_fn` を指定した D は通常の collate と行別 resolve を使う。GPU 常駐はパラメータと device request ステージを指し、可変長の各要求が GPU スロットへ直接書き込まれるわけではない。`_server.py:284–335,755–766,1144–1284`。[公式 Inference Server](https://docs.pytorch.org/rl/0.15/reference/modules_inference_server.html)

固定 512 テープには 8,225 行、1,012 採点グループ、19 種の候補数・イベント長の枠がある。最頻 C64/E16 は 7,031 行（85.5%）。観測最大は候補3,192、イベント23。実長の入力 leaf 合計は233,165,134 B。観測最大の一律 request spec は625,902 B/スロットで、512入力スロットだけで305.6 MiB、テープ全行の logical bytes は5,148,043,950 B（実長の22.08倍）になる。出力、共有メモリの管理、pinned/device batch は別に必要になる。この比は raw input との比較で、Native の実測転送量ではない。既存予約幅の C/E 枠を使う Native の理論 H2D は3,722,007,296 B、既存の同じ枠で実行行のみを詰めた場合の理論値は386,227,566 B。

各バケットで候補とイベントを pad/mask し、正規化後に各行の実長の log-prob を返す方式を考えられる。標準の共有メモリ transport は1つの spec、サーバーは1つの transport を受け取る。大きさが違うスロットの受理やバケット別ファンインを公開 API で指定できない。バケットごとのサーバーに分けると、モデルと履歴の所有や ACK をバケットをまたいで共有し、長い行を別ルートで処理する設計が要る。既存の Model5 Packing は dtype ごとに3本の連続バンクを使い、ProcessSlot は TensorDict の leaf ごとに gather と転送を行う。Rust から公開 API で prefill または直接 signal する方法はない。

## Native 対照の再測定

既存隔離 replay wheel v3、FP32、Model5 W8/G0、seed 17、Torch intra-op 1、Native 幅32、形成待ち1 ms、Tokio 16。封印テープは Simulator `2205363` で記録された入力と応答を用い、G0 の weights SHA-256 と Tape／Source の結合を既存ランナーで確認した。ウォームアップの20バッチ、入力バッファの読み込み、計測用の出力複製は通常タイマーの外にある。

| 供給 | 試合 | 判断 | 採点グループ | 判断/秒 | forward＋D2H のホスト秒 | Rust への返却秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定 | 256 | 3,938 | 527 | 2,695.8 | 0.844 | 0.034 |
| 固定、3回中央値 | 512 | 8,225 | 1,012 | 2,711.2［2,646.3–2,752.3］ | 1.721 | 0.086 |
| 動的／高負荷 | 256 | 3,938 | 400 | 2,899.9 | 0.726 | 0.023 |
| 動的／高負荷 | 512 | 8,225 | 786 | 2,829.2 | 1.479 | 0.064 |

動的条件では1試合の先行応答を待ってから次行をすぐ投入する。供給時刻と再グループ化が正規収集とは異なる。

### 単一 TestServer の現行対照

Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、共有1ワーカー、Native 幅32／1 ms、Bot Tokio 16、同じ G0 生成条件と seed 17。正式の試合履歴、Native Source、PPO 1更新、保存・公開と標準監査を通した。256・512試合とも各1試行で全件自然終了した。

| 試合 | 推論判断/秒 | 受理行動/秒 | 収集秒 | PPO秒 | 収集開始〜公開秒 | プロセスツリー peak PSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 443.9 | 573.5 | 8.872 | 8.128 | 21.074 | 3.19 GiB |
| 512 | 548.5 | 698.2 | 14.994 | 15.764 | 38.291 | 3.98 GiB |

歴史対照の512試合中央値は569.4判断/秒。今回の対照は別セッションの各1件である。512試合の入力組み立てはアクターの区間累計8.059秒、サービスの Packing 0.387秒、H2D 呼び出し1.017秒、forward＋D2H 5.851秒、Native への返却0.146秒。PyTorch 割当／予約ピークは87.2／122.0 MiB。入力組み立ては推論と並行する区間を含む。

最初の `/tmp` での2件は、専用 ext4 が必要な既存の保存 preflight で試合開始前に停止した。同じランナーの出力先を専用 `/mnt/gf_data` の新規ディレクトリに置き、上の再試行を実施した。[256 のサマリー](/mnt/gf_data/gfb-torchrl-control-WPdZIZ/runs/live-1-baseline-256-1/summary.json) · [512 のサマリー](/mnt/gf_data/gfb-torchrl-control-WPdZIZ/runs/live-1-baseline-512-1/summary.json) · [歴史対照](single-shared-testserver.md#通常計時)

## 公式 TorchRL を使った成分測定

### B 公式 ThreadingTransport

**固定グループ。** 封印済み 512 試合の8,225行、527 Native バッチ、1,012 Model5 採点グループを用いた。Python 直接呼び出し、公式 `InferenceServer` + `ThreadingTransport` に1 Native バッチを1件として渡す構成を、別々の専用スレッドで各3回交互に再生した。モデル関数、dtype 別 Packing、転送、抽選と受理済み履歴処理を共用している。モデル関数に渡す参照を `NonTensorData` に包む方式なので、計時は Native actor の受付や Rust の受理を含まない。

| Python 固定再生 | 判断/秒の中央値［最小–最大］ | 全グループ | peak CUDA alloc／reserved |
| --- | ---: | ---: | ---: |
| 直接呼び出し | 3,043.7［3,022.7–3,104.9］ | 1,012 | 118／164 MiB |
| TorchRL を経由 | 3,080.3［3,001.2–3,085.4］ | 1,012 | 118／164 MiB |

全8,225行の候補 log-prob は完全一致、value 最大絶対差は `5.93e-8`、抽選と前後の RNG は一致した。TorchRL 呼び出しのホスト壁時計からモデル callback を引いた中央値は全527件合計で108.8 ms。計測範囲には TensorDict の包み直し、キュー、復帰が入る。速度範囲は重なり、この差から高速化を判定できない。

**動的グループ。** 公式 `ThreadingTransport` へ各行を渡し、1試合1件の上限で応答後に次行を供給した。上限・最小幅32、形成待ち1 ms。TorchRL が形成したバッチ内で既存の C/E 形状分割を使う。全8,225行で抽選・前後の RNG が一致し、最大絶対差は log-prob `4.77e-7`、value `7.16e-7`。3回中央値は **3,361.3判断/秒**（3,247.8–3,361.7）。公式サーバーは283–285バッチ、Model5 は761–766グループ、群当たり約10.7–10.8有効行だった。TorchRL のキュー p95 は直近1,024サンプルで10.05–10.28 ms。GPU 予約ピークは130 MiB。

Native 動的対照の786グループ・2,829.2判断/秒に比べ、Python 供給の結果は約19%高い。Native の受付と返却、Rust の失効・本人照合、PyO3 のデータ受け渡しはこの Python 試験範囲の外にある。Native の同試行は `native_wait` 0.358秒と `native_submit` 0.064秒を含み、採点グループも25組ほど多かった。Rust 接続を含む速度差は同じ producer による比較で判定する。

別の CPU 試験では、長さ7と513の tensor を公式 `ThreadingTransport` と `lazy_stack` で1バッチにし、各入力と同じ実長の出力を `TensorDict` で返せた。モデルは行ごとに leaf を処理した。これは可変長を運べることを示し、形状の違う行を共通の dense GPU 演算にするには引き続き C/E 枠と mask が要る。

### B 公式 InferenceServer と単一 Native FIFO

同じ Native producer を使う比較では、公式 `InferenceServer` の `InferenceTransport` を PyO3 の `next_work` と `submit_rows` につなぐ。既存の Rust が形成したバッチは移し替えずに1件として公式サービスに渡す。TorchRL の公式ループが Model5 の既存関数を呼び、Rust の受理結果で参加者別の履歴を更新する。Rust の FIFO が唯一の受付キューで、モデルの Packing と転送は A と共通である。

```mermaid
flowchart LR
    P[Native の再生 producer] --> Q[既存 Rust FIFO とバッチ形成]
    Q --> X[PyO3 next_work]
    X --> T[InferenceTransport 接続]
    T --> W[公式 InferenceServer ワーカー]
    W --> M[既存 Model5 W8 と CPU 抽選]
    M --> U[PyO3 submit_rows]
    U --> N[Rust の検証・受理と個別通知]
    N -->|受理マスク| H[Python の履歴確定]
    H --> X
    N --> P
```

固定の記録付き試行は8,225行で、元の527 Native バッチ、1,012採点グループ、グループ内の行順と履歴長が完全一致した。log-prob、value、抽選、前後の RNG、512試合の退役も一致した。動的の別の全件記録付き試行でも、抽選・前後の RNG・全512退役が一致し、最大絶対差は log-prob `4.77e-7`、value `6.00e-7`。元のワーカースレッドの join と既存デバイス fence を実施した。TorchRL の汎用キュー統計は、この接続では要求の投入時刻が渡らず0を返す。待ち時間は Native の trace／メトリクスから読む。

この隔離接続では全体の終了時に元のワーカーとデバイスを確定する。公式ループは `resolve` が返った後も直前の入出力を参照できるため、接続内部の route カウントが0であることを試合単位のメモリ解放の証明に使えない。実対戦で使うにはこの参照寿命を Native の退役に接続する必要がある。故障注入と生の Source を使う試作収集の適合性は未検証。

同じ準備済みテープを A と B で各3回、組内の試行順を入れ替えて測った。通常タイマーでは CUDA profiler と結果記録を切った。固定は8,225判断・1,012グループ。動的は Rust の同じ高負荷 producer と通常の形成規則を使い、応答時刻に応じてグループ構成が変わる。

| 供給 | A 現行 Native 判断/秒 | B TorchRL＋Native FIFO 判断/秒 | 中央値の差 | A／B グループ範囲 |
| --- | ---: | ---: | ---: | ---: |
| 固定 | 2,754.9［2,753.0–2,801.6］ | 2,642.9［2,527.8–2,704.1］ | −4.1% | 1,012／1,012 |
| 動的／高負荷 | 2,874.7［2,813.0–2,933.9］ | 2,839.7［2,809.5–2,883.4］ | −1.2% | 780–796／765–772 |

同じ固定グループの比較では3組すべてで B の所要時間が長かった。動的では B の採点グループ数が少なくなり、速度範囲は重なった。固定の採点グループは平均8.13有効行で、Packing の予約幅32に対し25.4%。現行と試作とも CUDA alloc／reserved は118.0／164.0 MiB。固定3回のホスト秒の中央値は、Packing が A 0.191／B 0.201、H2D 呼び出し0.417／0.434、forward＋D2H 1.700／1.701、応答受理0.084／0.091。固定再生は事前組み立て済み入力を使うため、実対戦の入力構築時間はこの表の範囲外にある。

### 同一グループのプロファイル

各1回の CUPTI／ホスト診断で、8,225判断と1,012採点グループを記録した。ATen と CUDA API のホスト時計には入れ子があり、合算しない。GPU 活動は trace 内のカーネルとメモリ操作の和集合。キューは Rust の `batch_item` から8,225行分の受付〜取り出しを集計した。

| 指標 | A 現行 Native | B TorchRL＋Native FIFO |
| --- | ---: | ---: |
| ATen ホスト秒／forward 内 ATen 秒 | 2.617／1.843 | 2.613／1.822 |
| CUDA 発行ホスト秒 | 0.847 | 0.844 |
| 採点グループ内の採点スレッド CPU 秒 | 3.922 | 3.948 |
| GPU 活動／アイドル秒 | 0.378／4.246 | 0.390／4.356 |
| CUDA カーネル数 | 144,671 | 144,671 |
| H2D／D2H 転送バイト | 3,722,007,296／12,077,700 | 3,722,007,296／12,077,700 |
| Native キュー滞留 p50／p95 | 0.863／46.080 ms | 0.875／45.544 ms |

プロファイルの起動時に両経路で Kineto の外部初期化スレッド警告が出た。保存された trace は開始・終了マーカー、両経路の全行・全グループと欠落なしのステータスを確認して集計した。通常の速度採否はこのプロファイル試行と分離した。B は既存の Packing、GPU カーネルと転送、Native 受理を通り、実測上も GPU 作業量を減らさなかった。

### C／D 公式プロセス搬送

両条件は同じ独立した PyTorch CUDA policy、8クライアント、8スロット、96回の一括投入で各768件。C は空きスロットプール、D はクライアント別のスロットを使う。どちらも試験では同時に1クライアント1件を投げる。1要求256 B、1応答260 B の固定 FP32 tensor を使い、全件で結果が一致した。元子プロセスの終了コードは両方0。表のタイマーは生成・結果照合を含むクライアント側の壁時計。1条件1試行で、Model5 や Rust 入力の搬送性能は含まない。

| 構成 | スタートアップ秒 | 合成要求/秒 | キュー p95 | 平均バッチ幅 |
| --- | ---: | ---: | ---: | ---: |
| C `SharedMemoryTransport` | 1.814 | 2,458 | 0.884 ms | 8 |
| D `ProcessSlotTransport` | 1.900 | 6,072 | 0.650 ms | 8 |

合成固定形状のこの1条件では D のクライアント側の所要時間が短かった。標準 API で Model5 の全バケットを単一サーバーの固定スロットへ効率よく載せる構成は得られなかった。C／D の全テープ試験、実 Model5 の重みロード・更新費用と CPU／GPU フルメモリの比較は、対応する構成がないため未実施。

## 判定

**初回評価では現行 Model5 推論サービスの TorchRL 置換を見送った。** 同じ Native 受付、同じデータ、同じグループの B で高速化が得られず、TorchRL を直接使うと既存のバッチと受理の境界を維持するための接続コードが要る。公式 transport に行単位で直接供給した B は速度の可能性を示したが、Native 受付と返却を揃えた性能は確かめられていない。C／D の標準経路には可変長向けの課題があり、最頻バケットの高速化だけで収集全体の効果を判定できない。その後の256試合での比較は下記を参照。

1,000〜1,200判断/秒は引き続き正規収集の検証目標。今試験で確認したのは、固定供給では現行 Native と B がともに目標を超える一方、単一 TestServer の現行対照は約549判断/秒だったこと。既存 PPO が使う G0 の重みを通し、各成分試験での重み同期は0回。次世代への切替費用、故障からの本番退役、HPO と勝率は今回の測定外である。

独立の設計・実装適合性レビューは隔離試験の範囲で受理。独立の正当性レビューは全行照合、公式実装の制約、同一 Native 供給での比較、実収集へ昇格しない判断を確認した。`ragged` と C／D の CPU 配送スモーク、Ruff check／format check、Python 3.14 の構文確認は合格。`native_bridge` の適合性は実機の固定・動的全行試験で確認した。未検証の実対戦の退役と故障注入は上記の通り。

## 再現手順

使用する [隔離試験ドライバー](../../benchmarks/inference/torchrl_model5_probe.py) は既存の replay wheel v3 とデータを読み取り、指定先に結果を作成する。固定の 512 capture は Native tape SHA-256 `7478cf8abe97cb76a616c8bdfa4b3f3f5ba43f24259b3f6bfbf8a536c39a6701`、G0 の重み SHA-256 `9da5197e366896949070ba5fed044d5d461e665145b8b3c73879e78aae8e1809`。Native replay wheel v3 は SHA-256 `ee975bae00e927898f06fcb3992e73f6f09acad8fcd034c374f36a43731841c3`。出力先は試行ごとに新規とする。専用子またはワーカーの終了を確認するため、各試行は上限時間を持つ別プロセスで起動する。

```bash
replay=/mnt/gf_data/model5-native-replay-20261129
py="$replay/runtime/bin/python"
tape="$replay/live-eager-capture-512-1"
probe="$PWD/benchmarks/inference/torchrl_model5_probe.py"
out=$(mktemp -d /tmp/gfb-torchrl-replay-XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

for mode in envelope dynamic shared_memory process_slot ragged; do
    timeout -k 15s 180s "$py" -E -B "$probe" "$mode" "$out/$mode.json" --replay-root "$replay"
done

for rep in 1 2 3; do
    for mode in fixed saturated; do
        routes=(native bridge)
        if [[ "$rep" == 2 ]]; then routes=(bridge native); fi
        for route in "${routes[@]}"; do
            trial="$out/$route-$mode-$rep"
            if [[ "$route" == native ]]; then
                timeout -k 15s 180s "$py" -E -B "$replay/bench_replay.py" "$tape" "$trial" "$mode"
            else
                timeout -k 15s 180s "$py" -E -B "$probe" native_bridge "$trial" --native-mode "$mode"
            fi
        done
    done
done

timeout -k 15s 180s "$py" -E -B "$replay/bench_replay.py" "$tape" "$out/native-proof" fixed --verify --trace --record-output
"$py" -E -B "$replay/verify_native.py" "$tape" "$out/native-proof" fixed
for mode in fixed saturated; do
    timeout -k 15s 180s "$py" -E -B "$probe" native_bridge "$out/bridge-proof-$mode" --native-mode "$mode" --native-verify
done

timeout -k 15s 180s "$py" -E -B "$replay/bench_replay.py" "$tape" "$out/native-profile" fixed --profile
timeout -k 15s 180s "$py" -E -B "$probe" native_bridge "$out/bridge-profile" --native-profile
```

プロファイルは既存ランナーの `analyze_results.detail(Path(...))` で集計する。合成 C/D を CPU で確認する場合は `--device cpu --waves 2` を指定する。単一 TestServer の現行対照は既存の保存先 preflight を満たす新規ディレクトリを専用 ext4 に作り、既存 `run_live.py` をそこへコピーする。[共有対照の環境と操作](single-shared-testserver.md#コマンド)

```bash
shared=/mnt/gf_data/model5-single-testserver-20261129
live=$(mktemp -d /mnt/gf_data/gfb-torchrl-control-XXXXXX)
mkdir "$live/runs"
cp "$shared/run_live.py" "$live/run_live.py"
export PYTHONDONTWRITEBYTECODE=1
for games in 256 512; do
    timeout -k 30s 300s "$shared/runtime/bin/python" -E -B "$live/run_live.py" baseline "$games" 1 --workers 1
done
```

## 256試合の通常収集を含む追加比較

### 256試合テープでの固定・動的再生

従来の [再生接続](../../benchmarks/inference/torchrl_model5_probe.py) を使い、同じ3,938判断で現行と TorchRL を各3回交互に測った。固定では527採点グループ、動的は Native の通常形成と高負荷入力を使用した。TorchRL の固定全行照合は log-prob、value、抽選、前後の RNG、履歴長、256試合の退役が完全一致。動的は抽選、前後の RNG と退役が一致し、最大絶対差は log-prob `4.77e-7`、value `6.30e-7`。

| 供給 | A 現行 Native 判断/秒 | B TorchRL＋Native FIFO 判断/秒 | 中央値の差 |
| --- | ---: | ---: | ---: |
| 固定 | 2,654.1［2,620.9–2,673.2］ | 2,620.1［2,562.1–2,628.0］ | −1.3% |
| 動的／高負荷 | 2,902.9［2,880.4–2,917.3］ | 2,805.1［2,705.3–2,869.2］ | −3.4% |

再現には上記の replay 手順のテープを `live-eager-capture-256-1` に変え、TorchRL 側に `--capture "$tape"` を渡す。固定・動的とも同じ実測の供給方法を両経路に使う。256向けの通常収集では下記のマーカー式接続を使うため、再生試行と通常収集の速度を別に扱う。
[256再生の生データと全行照合](/mnt/gf_data/gfb-torchrl-live-256-Ilo0RJ/replay-256)

### 単一共有 TestServer の通常収集

通常収集では [実機試験用の接続](../../benchmarks/inference/torchrl_model5_live.py) を使った。TorchRL にはバッチのマーカーだけを渡す。Rust の受理と履歴確定を済ませ、元の入出力参照を解放してから writer に通知する。11件の焦点試験では実際の公式ワーカーで参照寿命と受理の順序を確認し、採点・返却・退役の失敗や、ワーカー起動途中の失敗での取消も照合した。8試合のスモークは、成功経路が同じ前段版で実行した。全件自然終了、118行受理、失効0、退役8件、元のワーカーの join、PPO 1更新・公開・Source 監査を完了した。[設計](../design/torchrl-model5-inference-evaluation.md#256試合の通常収集での追加比較) · [8試合の実行証跡](/mnt/gf_data/gfb-torchrl-live-256-Ilo0RJ/torchrl/runs/live-1-baseline-8-1/torchrl-live-worker.json)

2026-11-30 JST に同時256試合、共有 TestServer 1ワーカー、Model5 W8/G0、seed 17、Native 幅32／1 ms、Bot Tokio 16で、A→B、B→A、A→B の順に各3回を測った。全6試行で同じ初期重み、試合シード順、席、抽選シード、標準ランタイムを照合した。各試行の受理行動5,088、推論3,938、自然終了256、Adam 168ステップ、PPO 1更新・公開・標準 Source 監査が一致した。各 B は最終接続の SHA-256 `7b853b70b0d72743c18607c889f1a6b4265519883d8659c0c61297bda92188b6` を実際の host PID と照合し、失効0、退役256件、ワーカー join を確認した。試作の実行証跡は標準の Source 監査に付けた隔離試験用の補足であり、成果物は検証用として保持する。

| 指標 | A 現行 Native | B TorchRL＋Native FIFO |
| --- | ---: | ---: |
| 推論判断/秒、中央値［範囲］ | 463.8［448.8–504.9］ | 430.2［427.9–435.9］ |
| 受理行動/秒、中央値 | 599.2 | 555.9 |
| 収集秒、中央値 | 8.491 | 9.153 |
| PPO 更新秒、中央値 | 8.299 | 8.249 |
| 収集開始〜公開秒、中央値［範囲］ | 20.876［20.710–21.577］ | 21.779［21.357–21.989］ |
| プロセスツリー peak PSS、中央値 | 3.21 GiB | 3.25 GiB |
| 推論中の PyTorch alloc／reserved peak、中央値 | 83.8／124 MiB | 84.5／126 MiB |

**TorchRL 接続の収集スループットは3組とも低く、中央値で7.2%低下した。** 公開までの中央値は0.90秒延び、試行範囲は重なった。採点グループ数は A 716–746、B 671–725。ホスト計時の forward＋D2H の中央値は A 2.926秒、B 2.947秒で、Rust の取り出し待ちと PyO3 搬送を含む `native_wait` は3.009／3.451秒だった。通常収集では同時進行する処理とグループ構成が変わるため、差の全体を TorchRL 呼び出しだけに帰属させない。この256試合の実測でも、検証した接続を置き換えに採用する性能上の利点は得られなかった。

独立の設計・適合性レビューと正当性レビューを完了した。独立レビューでも6試行の集計と検証用の元ホスト・起動順を確認した。実機での故障注入は今回の計時範囲外である。[六試行の集計と実行証跡](/mnt/gf_data/gfb-torchrl-live-256-Ilo0RJ/live-256-comparison.json)

#### 256試合の再現手順

以下はリポジトリルートから Bash で実行する。新規 venv は既存配布物を読み取り、隔離ディレクトリにだけ起動フックを置く。起動フックは B の監督下 host のみに適用する。固定テープの `native_bridge` とは別の接続である。温度・同居負荷の偏りを減らすため、各 A/B 組の順序を入れ替え、試行を独立した監督下プロセスで順番に実行する。

```bash
set -e
base=/mnt/gf_data/model5-single-testserver-20261129
evidence=/mnt/gf_data/gfb-torchrl-live-256-Ilo0RJ
scratch=$(mktemp -d /tmp/gfb-torchrl-live-XXXXXX)
live=$(mktemp -d /mnt/gf_data/gfb-torchrl-live-256-XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

"$base/runtime/bin/python" -E -B -m venv --without-pip "$scratch/runtime"
cp "$evidence/sitecustomize.py" "$scratch/"
cp benchmarks/inference/torchrl_model5_live.py "$scratch/"
cp "$evidence/summarize_live.py" "$live/"
printf '%s\n' "$scratch" "$PWD/src" "$PWD" "$base/runtime/lib/python3.14/site-packages" \
    > "$scratch/runtime/lib/python3.14/site-packages/gfb-torchrl-256.pth"
for backend in native torchrl; do
    mkdir -p "$live/$backend/runs"
    cp "$base/run_live.py" "$live/$backend/"
done

for trial in native:1 torchrl:1 torchrl:2 native:2 native:3 torchrl:3; do
    IFS=: read -r backend rep <<< "$trial"
    GFB_TORCHRL_256_LOOP="$backend" timeout -k 30s 300s \
        "$scratch/runtime/bin/python" -E -B "$live/$backend/run_live.py" baseline 256 "$rep" --workers 1
    python3 -B "$live/summarize_live.py" "$live" --backend "$backend" --repetition "$rep" \
        --adapter "$scratch/torchrl_model5_live.py"
done
python3 -B "$live/summarize_live.py" "$live" --adapter "$scratch/torchrl_model5_live.py" \
    > "$live/live-256-comparison.json"
```
