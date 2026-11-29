# Simulatorプロセス構成の隔離検証

[検証設計と移行案](../design/model5-simulator-process-topology.md) ·
[前回の採点スレッド計測](model5-scoring-cpu.md)

Simulator固定版は `22053632b9c5f051a2c6c14408b15190d2e7a60d`。既存の
`gf-test-server` releaseバイナリ、起動スキーマv2、対戦API V3、HTTPログerrors、試合履歴・
アーカイブ・スナップショット有効を使用。Simulatorの作業ルートは既存同様tmpfs、診断成果物は
`/mnt/gf_data/model5-simulator-topology-20261129`。CPUはRyzen 7 9800X3D（8コア・16論理CPU）、
SimulatorはTokio 1.53.1。学習はRTX 5070 Ti、WSL2、PyTorch
`2.14.1+cu132`、Model5 W8/G0、CUDA `inference_mode`、FP32 IEEE、幅32、形成待ち1 ms。

## 現行の契約と共有できる範囲

| 対象 | 固定版の境界 |
| --- | --- |
| Sessionと乱数 | `Application` はGameIdごとのSessionとロックを保持する。seedはCreate時に割り当て、ヘッダーへ保存する。第2参加者のJoinで試合個別のEngineとRNGを初期化する。同じseedでも別のGameId、乱数の可変状態、履歴を持つ |
| 管理起動 | `gf-test-server --seed --seed-use-limit` は同じseedを指定回数使う。上限はCreate予約回数で、同時接続数やアクティブ試合数の上限とは異なる。管理済み収集の512試合には256種類のseed fingerprintがあった |
| ライブラリ | `TestSeedSource::Sequence` と `Derived` がある。SequenceはプロセスのCreate予約順を使い、並行Createの到着順と一致する保証は無い。予約後のヘッダー保存に失敗してもseed枠は消費される |
| Bots | 同一seedの席交換ペアで1 TestServerを所有する。Python・Nativeの管理照会はrepeatedと単一fingerprintを要求する。公開V3 Createはseedを受け取らない |
| プロセス内の共有 | listener、Tokio、Create予約ゲート、Session registry、定義・設定、Repository、HTTPログ、圧縮キュー。Createゲートはヘッダー確定とSession公開まで保持する。試合ごとのEngine、RNG、保存記録はGameIdで分かれる |
| 容量と復旧 | アクティブSessionの固定上限は仕様に無い。TCP listen backlogは1,024で、アクティブ接続上限とは異なる。v2アーカイブの既定キュー64件と保留容量1 GiBは別の制限。保留容量に達すると新規Createが503になり、既存試合は継続する。アクティブ試合の自動再起動復旧は現行契約に無い。共有時の障害は同じシャードの複数ペアへ広がる |

同一seedの共有は現行CLIで可能。元の異種seed計画を維持したまま256サーバー未満に集約する正規比較は
**BLOCKED**。管理CLI・照合の拡張を先に設計する必要がある。別の小さなRust診断で、同じ固定版の
既存 `Sequence` APIから異なるseedの2ペアを作った。1プロセスで4試合同時Active、予定seedとGameIdの
対応、seed枠の枯渇、片方で行動しても残りの試合の状態とRNGが動かないことを確認した。
これはライブラリの機能試験で、管理CLIの採用やSource資格化を伴わない。

[Simulator仕様](/mnt/gf_data/simulator-releases/2205363/simulator/docs/spec/01-server-spec.md:1315) ·
[TestServerのseed API](/mnt/gf_data/simulator-releases/2205363/simulator/src/test_support/runtime.rs:24) ·
[管理CLI](/mnt/gf_data/simulator-releases/2205363/simulator/src/bin/gf_test_server/mod.rs:43) ·
[Createのゲート](/mnt/gf_data/simulator-releases/2205363/simulator/src/server/application/commands.rs:31) ·
[Botsの割当](../../src/gf_training/rust_player_matches.py#L103) ·
[Nativeのseed照合](../../native/src/player_runtime/http.rs#L164) ·
[ライブラリ試験ログ](/mnt/gf_data/model5-simulator-topology-20261129/sequence-smoke.log)

## Simulator単体の512試合

正規収集から採った1つのseedペア（p136）を各条件で256組再生した。各波は同じ20・21行動の2試合、
合計10,496受理行動・56,064 HTTP要求。全512試合の双方のJoinとActiveを確認してから最初のActを送る。
Rust HTTPクライアントは固定16ワーカー。HTTP時計は要求タスク起動から管理info取得、Create、
Replay・削除までを含み、サーバーの起動・停止は別に測る。
通常の学習・採点・候補生成は行わない。各条件3回、括弧内は最小–最大。32/16は後続3回、他の4条件は
順序を入れ替えて反復した。すべて全512試合の自然終了、両席のReplay、全件圧縮、正常停止を確認。

| プロセス / Tokioワーカー数（各） | 受理行動/秒［範囲］ | 完了試合/秒 | Create / 終了Actのp95 ms | 起動 / 停止 秒 | 起動 / Replay直後のPSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 / 16 | 8,679［8,526–9,313］ | 423 | 17.6 / 50.6 | 0.637 / 0.299 | 679 / 1,442 |
| 256 / 1 | 9,673［9,604–9,919］ | 472 | 14.3 / 44.4 | 0.602 / 0.278 | 619 / 1,254 |
| 32 / 16 | 10,185［10,043–10,222］ | 497 | 26.2 / 38.5 | 0.046 / 0.016 | 89 / 358 |
| 32 / 1 | 10,961［10,065–11,164］ | 535 | 21.9 / 40.4 | 0.039 / 0.010 | 82 / 279 |
| 8 / 16 | 10,945［10,476–10,998］ | 534 | 31.3 / 37.0 | 0.014 / 0.011 | 26 / 246 |

ワーカー16時の256→8プロセスでHTTP行動/秒は約26%向上、Replay直後のサーバーPSSは約83%低下。
256プロセス固定の16→1ワーカーでHTTP行動/秒は約11%向上。
起動時の全サーバースレッドは256/16で4,864（Tokio worker名4,096）、256/1で1,024（同256）、
32/16で608（同512）、32/1で128（同32）、8/16で152（同128）。
Replay直後の全スレッド中央値はそれぞれ5,381、1,549、811、323、327。Tokioのblocking処理や
管理スレッドを合計に含む。既定値はこの16論理CPUのホストで確認した値。実行中の `procs_running`
最大サンプルの中央値はそれぞれ87、85、95、70、67で、サーバー外も含む。例えば256/16→32/1の
ホストcontext switchesは前後採取窓で約197,782→120,992。全サーバーワーカーだけのcontext switches、
migrationsとPMUはこのHTTP分岐では未取得。PSSは各観測点の合計でピークの保証は無い。

### 1プロセスの保存

1プロセスでも同じ512試合がActiveになり、全件の自然終了とHTTP Replay、停止後のtmpfs上に
全件の終端記録が残ることを確認した。
即時停止の確認試行は圧縮170件とsealed raw 342件、12.036秒待った別試行は324件と188件。
双方とも512件残り、圧縮完了を資格とする場合は未達。圧縮待ちを含む正規Source性能は確認していない。
現行のgraceful shutdownはcanonical closureの確定を待つ。圧縮キューのdrainは完了条件に含まれない。
別のsnapshotファイルはこのHTTPテープで確認できなかった。ディスク耐久性や再起動復旧は未試験。
即時停止のHTTP全体は8,467行動/秒、全join後の対戦区間は14,852行動/秒。全joinまで0.521秒、
Createのp95は392 msで、256/16の0.049秒・17.6 msより長い。
ヘッダー保存込みのCreateの直列化は確認したが、接続集中・共有ロック・圧縮の寄与は個別に切り分けていない。
256/128/64/32/16/8/4/1の全点を反復する代わりに、32・8の比較と1の保存確認を選んだ。

[HTTP生データと範囲](/mnt/gf_data/model5-simulator-topology-20261129/http/summary.json) ·
[HTTPの再現手順](/mnt/gf_data/model5-simulator-topology-20261129/http/README.md)

## 同じNative固定再生にSimulator負荷を重ねる

採点側は元の512試合のModel5 W8のG0、8,225判断、記録の1,012採点グループを同じ順序で再生した。
サーバー側はp38のseedペアを繰り返す別の512試合。純HTTPのp136とは別のテープ。
10,496行動と56,064要求を約10.56秒の同じ
記録ベースの到着時計で送った。どちらも各サーバーの既定16ワーカー。純HTTP試行の全Joinバリアと
異なり、この条件は到着時計で順次試合を開始する。採点窓全体でHTTP負荷との重なりを確認した。
候補生成やSource保存は負荷側に含まれず、停止後の圧縮済み件数を照合したのは純HTTP分岐。
この差は通常収集の改善率に換算しない。

| Simulator数 | Native判断/秒［範囲］ | 固定採点の秒［範囲］ | 最終共通サンプルまでのSimulator CPU秒 | HTTP到着遅れ p95 ms |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 2,148.4［2,112.4–2,154.2］ | 3.828［3.818–3.894］ | 9.57 | 1.740 |
| 8 | 2,299.2［2,294.5–2,326.4］ | 3.577［3.535–3.585］ | 7.53 | 1.739 |

純HTTPの上昇だけでなく、同じ採点に重ねる負荷を256→8へ変えても、各3回の範囲が重ならず約7.0%増。
実現要求数は一致し、到着遅れはほぼ同じだった。CPU秒は起動確認から約8秒地点のサーバープロセスtickで、
固定採点スレッドやクライアントのCPUを含まない。
[通常3組のログ](/mnt/gf_data/model5-simulator-topology-20261129/pressure.log) ·
[過去のNative全件照合](model5-native-inference-replay.md#正規入力の出所と同値性)

別試行の採点TIDのユーザー空間PMUでは、256→8でcycles 15.824→14.053 G、instructions
14.592→14.358 G、汎用cache miss 397.7→364.4 M、IPC 0.922→1.022だった。
L1D read missは417.3→412.6 M、L1Iは193.9→189.1 M。PMUは各1回、LLCはWSL2で取得不可。
別のCUPTI試行の各1,012グループ内で、採点TIDの実行は5.088→4.783秒、runnable待ちは
9.34→12.92 ms、migrationsは22→9、voluntary / involuntary context switchesは58 / 64→58 / 20。
Forward内ATenホスト時間は2.496→2.333秒、CUDA発行は1.140→1.068秒、GPU kernel実行は
0.228→0.227秒。GPU活動は0.402→0.393秒、アイドルは5.528→5.203秒。
両側でATenイベント1,158,112回、CUDA kernel 144,671回が一致した。
CPU競合の減少と整合するが、特定のキャッシュ階層や実行待ちに全差を割り当てる根拠は無い。
[256プロセスPMU](/mnt/gf_data/model5-simulator-topology-20261129/runs/pressure-s256-pmu/pmu.json) ·
[8プロセスPMU](/mnt/gf_data/model5-simulator-topology-20261129/runs/pressure-s8-pmu/pmu.json)

## 正規収集のワーカー数対照

512試合を256サーバー、256種の既存seed、席交換、同じG0重みで実行した。
隔離コピーの起動処理はSimulator子プロセスのTokioワーカー環境だけを制御する。
バイナリと保存契約は同じ。各3回、順は16→2、2→16、16→2。
全6回で10,469受理行動・8,225推論、全512試合の自然終了、PPO更新1回、公開と
`sealed-pack-sha256-v1` Source監査を確認した。全試行のseed fingerprintの順序付き計画と初期重みSHAも一致した。

| 指標（中央値［範囲］） | 256×16ワーカー | 256×2ワーカー |
| --- | ---: | ---: |
| 受理行動/秒 | 632.6［630.6–649.9］ | 668.7［630.2–671.7］ |
| 推論判断/秒 | 497.0［495.5–510.6］ | 525.3［495.1–527.7］ |
| 完了試合/秒 | 30.94［30.84–31.78］ | 32.70［30.82–32.85］ |
| 収集受理時計 秒 | 16.550［16.108–16.600］ | 15.657［15.586–16.612］ |
| PPO更新 秒 | 15.162［15.162–15.583］ | 15.483［15.302–15.503］ |
| 収集開始〜公開 秒 | 38.298［37.968–39.234］ | 37.821［37.727–39.066］ |
| 実測ピークのサーバースレッド合計 | 5,165［5,150–5,171］ | 1,573［1,573–1,579］ |
| プロセスツリーPSSの観測ピーク MiB | 4,209［4,182–4,260］ | 4,274［4,243–4,284］ |
| 採点グループ数 | 1,316［1,291–1,316］ | 1,298［1,288–1,332］ |

2ワーカーの判断/秒中央値は約5.7%増えたが、1組目は495.5→495.1で測定範囲が重なる。
公開までの中央値の差は約0.48秒。今回の範囲でスレッド数の大幅な削減を確認し、
通常の収集設定は現行を使用する。これらはサーバー数を固定したワーカー数対照。
[実行ログ](/mnt/gf_data/model5-simulator-topology-20261129/live-workers.log)

別のCUPTI試行は各1回。NativeのJoin／終了イベントから両条件とも実同時稼働512試合を確認した。
HTTP p95はRustの送信時刻からボディ完了まで。ボディの無いHTTP 204はヘッダー完了を使った。
詳細計測では実行グループが動的に変わるため、ATen等を演算1回あたりの効率差として扱わない。

| 詳細計時 | 256×16 | 256×2 |
| --- | ---: | ---: |
| Create / Act p95 ms | 34.7 / 4.37 | 48.4 / 4.26 |
| HTTP observe / options p95 ms | 5.38 / 6.78 | 5.38 / 5.87 |
| Match pump 秒 | 14.689 | 14.421 |
| GPU活動 / アイドル 秒 | 0.420 / 11.483 | 0.420 / 11.233 |
| GPUアイドル中にFIFOが通常形成条件を満たす 秒 | 9.291 | 9.136 |
| 各要求のFIFO滞留 p50 / p95 / p99 ms | 338.5 / 750.9 / 1,066.2 | 87.8 / 773.8 / 1,010.8 |
| Pythonで次のworkを取得する経過累計 秒 | 1.433 | 1.328 |
| グループ数 / 各グループの平均実行行数 | 913 / 9.01 | 940 / 8.75 |
| グループ内の採点TID CPU / runnable秒 | 7.898 / 0.330 | 8.038 / 0.328 |
| Forward内ATenホスト / CUDA発行 秒 | 4.331 / 1.654 | 4.170 / 1.637 |
| GPU kernel回数 | 133,884 | 137,331 |

通常形成条件は先頭の待ち1 msまたは幅32で、退役チケット優先を適用する前のFIFO状態。
FIFO滞留はNativeが記録した各要求の受領時刻からdequeueまでの8,225件。work取得経過には
Rust待ちやPyO3出力も含む。この1組ではFIFOの中央値が短くなり、p95は約23 ms長かった。
行数ヒストグラムは各通常試行のJSONに含む。正規分岐で個別のサーバー起動・停止だけを囲う計時は
未取得。起動・停止の個別値は純HTTP分岐の表を参照。CUPTI付きの時間は通常計時の表に混ぜていない。
[通常・詳細・PMUの集計](/mnt/gf_data/model5-simulator-topology-20261129/results.json)

## 次の設計と再現

共有の検証は32または8プロセスを候補とする。32は1サーバー16試合でCreate・保存の集中を
抑えやすく、8は1サーバー64試合でプロセス削減を大きくできる。正規収集での優劣と安全な容量は未確認。
固定版のライブラリを用いても、現行の管理CLI・学習Sourceの扱いが揃うわけではない。
次のSimulator側作業は、管理seed計画と各GameIdを結び付け、再試行・照合を契約化すること。
Bots側のシャード所有、HTTP診断のGameId分配、失敗時の隔離はその後に検証する。
[移行設計](../design/model5-simulator-process-topology.md#移行案の検討項目)

生データは指定データ領域の `http/`、`runs/`。以下は既に準備した隔離コピーを使う。
試行番号と出力先は未使用の値を選ぶ。通常のGPUリースと容量管理を通し、異なる性能試行は同時に起動しない。

```bash
r=/mnt/gf_data/model5-simulator-topology-20261129
cap=/mnt/gf_data/model5-native-replay-20261129/live-eager-capture-512-1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
GF_TOPOLOGY_PRESSURE_SERVERS=8 GF_TOPOLOGY_PRESSURE_WORKERS=default \
  "$r/runtime/bin/python" -E "$r/bench_replay.py" "$cap" "$r/runs/check-pressure-s8" fixed --pressure
"$r/runtime/bin/python" -E "$r/run_live.py" baseline 512 20 --server-workers 2
"$r/sequence_smoke" "$r/sequence-smoke-check"
```

系列全体のドライバー `run-pressure.sh` と `run-live-workers.sh`、集計 `aggregate.py`、
HTTP単体条件の説明は同じ領域に保存した。通常経路への導入とSimulatorの管理契約変更は別工程。
[計測データ領域](/mnt/gf_data/model5-simulator-topology-20261129)
