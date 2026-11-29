# Model5 W8の固定再生・正規収集の境界比較

[実験設計](../design/model5-native-inference-replay.md) ·
[追試の採点スレッド比較](model5-scoring-cpu.md)

RTX 5070 Ti、WSL2、PyTorch `2.14.1+cu132`、CUDA 13.2、seed 17のModel5 W8/G0。
採用済みのCUDA `inference_mode`、FP32 IEEE、Native幅32、形成待ち1 ms、Tokio 16、Torch intra-op 1。
Simulatorは `2205363`、起動v2、試合履歴・アーカイブ・snapshot有効、HTTPログerrors。
診断用Rust/Pythonの実装は `/mnt/gf_data/model5-native-replay-20261129` の隔離コピーに置いた。

## 比較の意味

| 条件 | 始点と終点 | 実際に通す処理 |
| --- | --- | --- |
| A | 同一テープの採点投入から全行と履歴の処理まで | PyO3直後と同じ行、Pythonの形状分割、通常の容量会計、Packing、CUDA、CPU抽選、Python履歴受理 |
| B固定 | 実際のNative受付から全Promiseと退役チケットの完了まで | 同型のRust入力行、既存のFIFO・dequeue・PyO3・採点スレッド・Native検証／通知、履歴受理。固定診断がバッチの成立条件と幅を指定 |
| B最大負荷 | 同上 | 各ゲームの先行応答を待ち、次を直ちに投入。通常FIFO・通常形成条件 |
| B到着時刻 | 同上 | 収集記録の受付相対時刻まで待ち、通常FIFOに投入。記録時の供給間隔を含む |
| C | B固定と同じ | 別プロセス群で元のSimulator HTTP列を同時実行する |
| D | 正規収集の受付時計、および別記のSource確定までのホストフェーズ | HTTP・観測・ルール／合法候補生成・Native推論・ゲーム進行・書き込み・Source確定。PPOと公開は後続 |

通常計時のC・Dは、同一ホストに256試合で128、512試合で256のTestServerを起動した。
同じseedで席を入れ替えた2試合で1グループ・1サーバーを使う。Dは各3回のマニフェストの
server instance IDと観測プロセス数、Cは各3回の負荷ログで確認した。サーバー数をそろえても、
Cの外部HTTP再生とDの閉ループ収集ではGodFieldBots側の候補生成・記録・試合進行の仕事が異なる。
[512試合Cの負荷ログ](/mnt/gf_data/model5-native-replay-20261129/run-512-C-1/load-result.json) ·
[512試合Dのプロセス観測](/mnt/gf_data/model5-native-replay-20261129/live-eager-baseline-512-1/observer/process.jsonl)

A/B/Cの速度計測はテープの読み込み・照合と共通20バッチ暖機を除く。Aは同じPythonの
`evaluate_sequence` を通る。以前の「固定再生2,898／2,322判断/秒」は旧テープからPython内で
再生した比較で、今回のBとCにあるRust全行検証、PyO3応答搬送、Native通知を含まない。
以前の「正規収集522.3判断/秒」は収集の既存時計で算出していた。Source確定を含むホストフェーズは
より長いため、今回の表で別記する。到着時刻再生の処理率はサービスの最大処理能力と区別する。
[前回の実行範囲](model5-pytorch-best-practices.md#正規収集と約6倍差の説明範囲) ·
[採用時の512試合比較](model5-pytorch-runtime-experiments.md#256512試合の正規収集比較)

## 正規入力の出所と同値性

診断用に型付き `ServingRow` をPyO3へ渡す直前に取得し、同じ実行の全log-prob、value、乱数状態と
Nativeの受理を別イベントで記録した。元の観測、手札・カード個体、可視イベント、順序付き候補は
その実行のsealed SourceのJournalと候補sidecarに結び付けた。絶対deadlineは再生用の時刻へ
付け替え、相対到着時間は記録したCLOCK_MONOTONICから求める。参加者別seed、通常の初期化と
受理時のRNG状態遷移を通す。記録結果は検証側で照合する。

| 規模 | Sourceの全行動 | Model5の照合判断 | A/B同一バッファ | 予定sequence席 | 推論あり／退役完了した試合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 5,088 | 3,938 | 82,698 | 384 | 255／256 |
| 512 | 10,469 | 8,225 | 172,725 | 768 | 511／512 |

全行でIdentity、候補の順序・使用カード参照と数値、イベント境界、選択log-prob／value、
Sourceのハッシュを確認した。A/Bは入力全項目のdtype、shape、バイト列を比較した。
固定のNative再生は256と512の全行で元のNativeバッチ、採点グループ、履歴長を保持し、
全log-prob、value、抽選、入力・出力RNGが一致した。通常FIFOの最大負荷と到着時刻再生では
別のグループ形成になったが、抽選、入力・出力RNG、全行の受理は一致した。
最大のlog-prob絶対差は `9.54e-7`、value差は `6.56e-7` 以下。既存の `atol=rtol=1e-5` を使用した。
通常速度試行は応答の対応確認後に各 `Answer` を解放し、全応答保持や記録は検証試行で使った。
[256 Source結合](/mnt/gf_data/model5-native-replay-20261129/live-eager-capture-256-1/source-join.json) ·
[512 Source結合](/mnt/gf_data/model5-native-replay-20261129/live-eager-capture-512-1/source-join.json) ·
[512固定の検証](/mnt/gf_data/model5-native-replay-20261129/run-512-B-proof/qualification.json) ·
[512最大負荷の検証](/mnt/gf_data/model5-native-replay-20261129/run-512-max-proof/qualification.json) ·
[512到着時刻の検証](/mnt/gf_data/model5-native-replay-20261129/run-512-paced-proof/qualification.json)

8試合の実機スモーク、Nativeの型・期限拒否、実際のPyO3 export、固定幅、退役と乱数の引継ぎを別に検査した。
全naturalゲームについて既存のSource監査を行った。採取試行のNative wheelはv2、すべての速度比較はv3。
v3は再生時の応答寿命と計時フックを修正した版で、観測からの行生成、スコア、受理のデータ仕様は共通。
正式Sourceの保存・検証フラグは通常の設定を使用した。
[Native v3ビルド](/mnt/gf_data/model5-native-replay-20261129/replay-build-v3.log) ·
[Native連結スモーク](/mnt/gf_data/model5-native-replay-20261129/native_replay_smoke.py)

## 実行構造

```mermaid
flowchart LR
    R["実収集のRust Actor<br/>本人の観測、候補生成、ServingRow作成"] --> Q["Rust FIFO／形成待ち"]
    T["診断Native producer<br/>同じ型付きServingRowを再投入"] --> Q
    Q --> X["PyO3 next_work<br/>detach中にNative待ち、VecをNumPyへ所有移譲"]
    X --> Y["Python採点スレッド<br/>形状グループ、Packing、H2D"]
    A["Aの再生は同じexport後の行をここへ渡す"] --> Y
    Y --> G["CUDA Forward、D2H、CPU抽選"]
    G --> N["PyO3応答変換<br/>Rustが全行照合し、行別Promise通知"]
    N --> J["ActorがAct、次のHTTP、JournalとSourceへ"]
    N --> H["Pythonが受理行の履歴を更新し、次のnext_workへ"]
    J --> R
    H --> Q
```

Nativeの `export_batch` は数値VecをNumPyの所有権へ移し、IdentityをJSON bytesへ変換する。
この所有権移譲の後に数値データを明示的にコピーする箇所はPythonのバンクPacking。通常グループでは3本のblocking H2Dと、
log-prob・確率・価値を統合した1回のblocking D2Hを行う。応答側の `parse_responses` は全log-probと
次RNGをRustへコピーし、Promiseのwaitが `Answer` を複製する。Native全行検査は候補数と全有限値を見る。
端の `pyo3_reacquire` はGIL再取得の周辺を含む壁時計で、純粋なGIL待ちの計時とは区別する。
[Native搬送と応答検査](../../native/src/player_runtime/batch.rs#L706) ·
[Promiseのwait](../../native/src/player_runtime/requests.rs#L85) ·
[Pythonバンク](../../src/gf_models/rust_player_batch.py#L131)

CPU抽選は判断行ごとのPythonループで、候補走査はTorch内部で行う。
参加者別CPU Generatorを作り、続きの状態があればbyte列を複製して復元する。選択tensorの
`.item()` はD2H済みのCPU上で行い、後続状態を再びbyte列化する。
[CPU抽選](../../src/gf_models/rust_player.py#L121)

## 同じ採点グループでホスト実行時間が増えるか

グループ自体を固定して比較できるD側の記録は採取試行に限る。Bの対応する検証再生も結果記録を有効にした。
いずれもCUPTIなし。全行の数値とグループ一致を確認した試行の採点スレッドを比較した。
次の時間は採点グループ内の累計で、記録や確認の時間を含む試行の通常判断/秒としては使わない。

| 規模 | 同じ採点グループ数 | B採点CPU秒 | D採取時の採点CPU秒 | BのForward＋D2H CPU秒 | D採取時のForward＋D2H CPU秒 | Forward＋D2Hのrunnable待ち B／D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 527 | 1.449 | 3.327 | 0.917 | 2.357 | 0.004／0.095秒 |
| 512 | 1,012 | 2.673 | 6.289 | 1.720 | 4.279 | 0.004／0.210秒 |

512では同じ入力とグループでForward＋D2H内のCPU実行が約2.49倍だった。
Linuxのrunqueue差は約0.206秒で、増加したCPU実行時間より小さい。
D側には候補生成・HTTP・保存・Probe等の同居と記録があるので、個々の処理やキャッシュにすべてを帰属させない。
[512同一構成のBスレッド計時](/mnt/gf_data/model5-native-replay-20261129/run-512-B-proof/pytorch-audit/worker.json) ·
[512 D採取のスレッド計時](/mnt/gf_data/model5-native-replay-20261129/live-eager-capture-512-1/pytorch-audit/worker.json)

## 通常計時の3反復

各条件ともCUPTIとテープ出力を切った。固定再生のAはメインTIDで共通暖機後、B/Cと同じく新しい
採点TIDで測り直した。元のメインTIDのAは感度対照として残した。B/C/Dと各通常FIFO条件は
反復順を入れ替えた同じセッションで取った。表の値は各3件の中央値、範囲は最小–最大。
DのSource付きホストフェーズは受付時計より広く、PPO更新は範囲外。

| 規模 | 経路 | 判断/秒［範囲］ | 秒 | 採点グループ数 |
| ---: | --- | ---: | ---: | ---: |
| 256 | PyTorch固定 | 3,122.1［2,988.4–3,124.7］ | 1.261 | 527 |
| 256 | Native固定 | 2,756.1［2,705.9–2,775.0］ | 1.429 | 527 |
| 256 | Native固定＋Simulator負荷 | 2,280.5［2,230.7–2,284.1］ | 1.727 | 527 |
| 256 | Native通常FIFO最大負荷 | 2,966.0［2,926.8–3,057.8］ | 1.328 | 409 |
| 256 | Native通常FIFO到着時刻 | 675.5［675.3–675.7］ | 5.829 | 1,263 |
| 256 | 正規収集・受付時計 | 427.4［413.0–443.9］ | 9.213 | 659 |
| 256 | D・Source確定まで | 341.2［331.9–348.3］ | 11.542 | 同上 |
| 512 | PyTorch固定 | 3,279.4［3,192.4–3,301.8］ | 2.508 | 1,012 |
| 512 | Native固定 | 2,791.5［2,768.2–2,881.5］ | 2.946 | 1,012 |
| 512 | Native固定＋Simulator負荷 | 2,333.0［2,186.3–2,343.0］ | 3.526 | 1,012 |
| 512 | Native通常FIFO最大負荷 | 2,964.4［2,926.5–2,997.3］ | 2.775 | 780 |
| 512 | Native通常FIFO到着時刻 | 697.6［697.6–697.6］ | 11.790 | 2,651 |
| 512 | 正規収集・受付時計 | 504.6［502.9–511.9］ | 16.300 | 1,336 |
| 512 | D・Source確定まで | 385.6［384.5–390.3］ | 21.332 | 同上 |

512では固定構成のA→Bで0.438秒、B→Cで0.579秒増えた。合わせて約1.017秒で、AとDの
受付時計の13.792秒差に対し約7.4%に当たる。D−Cの12.774秒には、再生で動かさない処理と
閉ループでの要求間隔・同居条件・グループ構成の変化が含まれる。これらは重なり得るため、
到着時刻再生との差4.509秒も独立で加算できる費用とは扱わない。
Dの受付時計からSource確定までの差も、準備・回収・確定を含む時計差である。

512の通常計時中央値では、Forward＋D2Hのホスト経過時間はA 1.607、B 1.702、C 2.077秒。
A/B/Cは1,012グループ。NativeからPythonへの次バッチ受取り全体はB 0.212、C 0.243秒、
応答処理全体はB 0.083、C 0.095秒。CPU抽選はA 0.163、B 0.164、C 0.202秒だった。
Native受付からの追加とSimulator負荷を分けても、固定再生とDの全差は説明できない。

512の到着時刻再生は1,012グループ固定を外し、中央値2,651グループまで細分化された。
回収を待つ閉ループが無いため、記録された小さな到着の波を早く処理してしまう。
通常FIFOの最大負荷では780グループにまとまった。供給と処理の相互作用を示す結果で、
元の到着時刻を与えた約698判断/秒はサービス上限の約2,964判断/秒とは区別する。
[通常計時のログ](/mnt/gf_data/model5-native-replay-20261129/matrix.log) ·
[結果JSON](/mnt/gf_data/model5-native-replay-20261129/results.json)

## 512試合の詳細計測

CUPTIありの別試行を各1回。通常判断/秒は通常計時の表と区別する。
ATenとCUDA発行はホストの区間和集合で、入れ子のため加算しない。CUDA活動はkernelとメモリ操作の
デバイス時刻の和集合。未分類はCUPTI窓内のアイドルから同一採点TIDの既知区間の和集合を除いた時間。
CPU／OS値は採点グループ内の累計。Aの履歴受理だけはCUPTIなしの別の区間計時。

| 指標 | A PyTorch | B Native | C Native＋Simulator | D 正規収集 |
| --- | ---: | ---: | ---: | ---: |
| 採点グループ数 | 1,012 | 1,012 | 1,012 | 926 |
| 採点TID CPU秒 | 3.771 | 3.822 | 4.664 | 7.585 |
| 採点TID off-CPU秒 | 0.017 | 0.016 | 0.018 | 1.583 |
| OS runnable待ち秒 | 0.009 | 0.008 | 0.010 | 0.295 |
| ATen全体ホスト秒 | 2.513 | 2.547 | 3.130 | 5.401 |
| Forward内ATenホスト秒 | 1.797 | 1.805 | 2.251 | 4.145 |
| CUDA発行ホスト秒 | 0.832 | 0.832 | 1.031 | 1.568 |
| GPU kernel実行秒 | 0.227 | 0.227 | 0.229 | 0.218 |
| Packingホスト秒 | 0.375 | 0.360 | 0.417 | 0.575 |
| CPU抽選ホスト秒 | 0.320 | 0.317 | 0.381 | 0.855 |
| PyO3 export＋応答parse秒 | 対象外 | 0.136 | 0.157 | 0.290 |
| 履歴受理ホスト秒 | 0.010 | 0.012 | 0.015 | 0.054 |
| GPU活動秒 | 0.378 | 0.383 | 0.399 | 0.415 |
| GPUアイドル秒 | 3.640 | 4.159 | 5.072 | 10.899 |
| 未分類アイドル秒 | 0.303 | 0.343 | 0.386 | 0.978 |
| CPU稼働率 % | 6.636 | 7.564 | 22.062 | 57.731 |
| 採点グループ内CPU migration | 9 | 4 | 16 | 610 |

A/B/Cは1,012グループ、1,158,112 ATenイベント、144,671 CUDA発行／GPU kernelイベントで一致。
B→CのForward内ATenホスト時間は1.805 → 2.251秒（約25%増）。同じGPU kernelの合計は0.227 → 0.229秒。
Forward＋D2HのCPU実行は2.440 → 3.049秒（+0.608秒）、runnable待ちは約+1.3 ms。
CのCPU稼働率22.1%に対しDは57.7%。正規環境のCPU仕事の組成と量に差が残る。

Dでは11.315秒のCUDA計測窓のうちGPUアイドル10.899秒。そのうち約8.778秒にわたりFIFOは先頭1 ms以上
または幅32の形成条件を満たし、その約7.848秒はPythonが前の採点グループを処理していた。
ここでの形成条件は退役チケット優先を適用する前のキュー状態。既存サービスは、前バッチの全採点・
応答処理・Python履歴受理を終えてから次の `next_work` を呼ぶ。
実測のjoin済み同時稼働ピークは511試合、設定は512で全512試合が自然終了した。
同じD診断のmatch pumpは14.178秒。開始から最初のNative到着まで2.806秒、最初から
最後のNative到着まで11.324秒、最終到着後からpump終了まで0.049秒だった。
ホストフェーズにはpump外の準備、回収、確定とプロファイル出力が入る。
Dの926グループはCUPTI付きで変化した構成で、通常3反復の中央値1,336グループとは異なる。

採点・転送がまだ始まらない状況には、FIFOが形成できない時間と、前グループのCPU発行・
転送・抽選・バッチ後処理が続く時間が共にある。大半のアイドル窓でFIFOは成立していたので、
Simulatorからの供給不足だけで正規採点のアイドルは説明できない。
Dのグループ内context switchesはvoluntary 11,018、involuntary 1,092。
off-CPU 1.583秒のうち、runnableとして直接観測したのは0.295秒。GIL、同期その他への割当は未確定。

CUPTI、Python/Rustの時系列プローブを含む計時は512でA 4.031、B 4.556、C 5.491、D 17.865秒。
対応する通常中央値との比較でA/B/Cは約55–61%長かった。Dはプローブでバッチ構成も変わる。
プロファイラのスレッド初期化警告はログに残ったが、両規模の全プロファイルでアンカー、CPUイベント、
非空のGPU活動、A/B/C同一構成、欠落のないRust/Python trace footerを確認した。

[詳細時系列と全処理区間](/mnt/gf_data/model5-native-replay-20261129/results.json) ·
[512 Native固定の複数グループSVG](/mnt/gf_data/model5-native-replay-20261129/timeline-512-B.svg) ·
[512 正規収集の複数グループSVG](/mnt/gf_data/model5-native-replay-20261129/timeline-512-D.svg) ·
[Aの履歴受理raw](/mnt/gf_data/model5-native-replay-20261129/run-512-A-accept/live-trace/trace-python.jsonl)

### 正規収集内の詳細区間

下表はCUPTI付き512のDのみ。HTTPとJournalの壁時計は全Actorの重なりを含む累計。
CPUは直接計時できた処理だけを示し、別スレッドや入れ子と足して収集壁時計とは比較しない。

| 境界 | 回数 | 壁時計累計 秒 | CPU累計 秒 |
| --- | ---: | ---: | ---: |
| HTTP応答デコード | 55,812 | 2.317 | 1.643 |
| 本人の入力構築 | 10,469 | 2.924 | 2.399 |
| 候補生成 | 10,469 | 16.480 | 13.164 |
| RustのServingRow作成 | 8,225 | 9.680 | 7.916 |
| Rustの要求受付 | 8,225 | 0.408 | 0.373 |
| FIFO受付lock | 8,225 | 0.021 | 0.012 |
| 形成・待機・dequeue | 962 | 1.207 | 0.038 |
| PyO3再取得周辺 | 450 | 0.018 | 未分離 |
| PyO3行のexport | 450 | 0.245 | 0.147 |
| PyO3の応答parse | 450 | 0.045 | 0.041 |
| Python形状分割 | 450 | 0.069 | 0.065 |
| Packing | 926 | 0.575 | 0.508 |
| H2D | 926 | 0.919 | 0.776 |
| Forward発行 | 926 | 6.128 | 5.040 |
| D2H | 926 | 0.344 | 0.283 |
| CPU抽選 | 8,225 | 0.855 | 0.657 |
| Native全行検証 | 450 | 0.004 | 0.004 |
| 履歴受理 | 450 | 0.054 | 0.034 |
| Rust通知 | 450 | 0.026 | 0.024 |
| Journal pending | 10,469 | 510.637 | 未分離 |
| Journal ACK | 10,469 | 492.523 | 未分離 |

512のCPU抽選は8,225回。Dの抽選壁時計0.855秒の内側で `aten::multinomial` の和集合は0.217秒、
`aten::item` は0.009秒。残りはGeneratorの生成と復元、状態の取り出し、Pythonの呼び出しや待機を含む。
内側のATen演算をさらに足さない。Generator単独の時間は今回のラベルから分離できない。

負荷ありCも、256・512両規模の別の検証試行で全結果・前後RNG・Nativeバッチ・採点グループ・
履歴長・退役を固定元と完全一致で照合した。
[Cの512全件RNG・履歴照合](/mnt/gf_data/model5-native-replay-20261129/run-512-C-proof/qualification.json)

## 改善候補を再評価する場合の計測上限とリスク

- **要求・応答オブジェクトの複製削減。** IdentityのJSON変換／Python側の複数回decode、全log-probの
  PyO3コピー、Promiseのログ配列複製が候補。512の記録には782,162候補のFP32ログがあり、各複製段で
  約3.13 MB。次RNGは5,056 B/判断、出力だけで約41.6 MB。固定Bの通常試行で全応答処理は0.083秒。
  この区間だけを高速化する効果は、その計測時間以下が目安。有限値・行対応検査、取消と既存waiterの契約を
  維持する必要があり、単一消費化を仮定しない。
- **CPU抽選の定常オブジェクト費用。** 固定Cで抽選全体は0.202秒なので、その半分を除ける想定でも約0.10秒の
  局所上限。Generatorの状態復元・byte化とTorchの候補走査を分離して比較する余地がある。
  乱数の消費順、失効時の状態、候補順、float32検査の同値性を全行・複数世代で立証する必要がある。
- **正規側の同居条件をさらに分解する。** D採取の同じグループで観測したForward＋D2H CPUの増分
  約2.56秒が次の分解対象。Simulator単独のHTTP負荷に、GPU不要のRust入力生成・Journal作業を安全に
  足せるか、既存のsealed Sourceから境界を保ったCPU再生で検証できる。
  元の閉ループの要求間隔や書き込み順も変わり得るため、計時差から改善量を予測しない。

今回はこれらの通常実装は追加していない。採用済みのモデル構造、precision、RNG・履歴・合法候補、Source契約を使用した。

## レビューと確認範囲

アーキテクチャレビュー後に隔離実装へ進み、実装レビューで指摘のあった応答全保持を検証時だけに限定した。
再生の絶対期限、前後RNGの独立記録、固定グループと履歴照合、Native traceの開始／flush、
同一バッファとSHAの照合を追加した。推論を出さずに終了した各規模1試合は推論件数に入れず、全試合の
退役は別に確認した。採点TIDの初期化条件を揃えてAを再測定し、欠測カウンターはゼロに変換せず、
アイドルの既知区間をCUPTI窓で切り揃えた。独立正当性レビューは実装・証拠・計時範囲を読み取り専用で確認した。

36件の通常計時、Aの初期化条件を揃えた6件の補足、8件のGPU詳細計時、Source G0重み、負荷窓、
B/Cの全行照合と自然終了を自動検査した。未分類値の近傍と競合要因の個別寄与は残る。
変更を加えた範囲は隔離診断と設計・検証文書。

## 再現と成果物

`/mnt/gf_data/model5-native-replay-20261129` に隔離ソース、ビルド済みwheel、原本、SHA、Rust/Python/CUDA時系列を保存。
通常時はGPUジョブを逐次化し、確認済みの同じSimulatorリリースと同じ保存設定を使う。
Native記録・検証モードは通常計時から外す。コマンドの例は新しい実行名を使う。

```sh
root=/mnt/gf_data/model5-native-replay-20261129
py="$root/runtime/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" -E "$root/run_live.py" capture 512 10
"$py" -E "$root/extract_source.py" "$root/live-eager-capture-512-10"
cap="$root/live-eager-capture-512-1"
"$py" -E "$root/bench_replay.py" "$cap" "$root/repeat-fixed" fixed
"$py" -E "$root/bench_replay.py" "$cap" "$root/repeat-pressure" fixed --pressure
"$py" -E "$root/bench_replay.py" "$cap" "$root/repeat-proof" fixed --verify --trace --record-output
"$py" -E "$root/verify_native.py" "$cap" "$root/repeat-proof" fixed
```

[隔離ドライバー](/mnt/gf_data/model5-native-replay-20261129/bench_replay.py) ·
[Native再生実装](/mnt/gf_data/model5-native-replay-20261129/bots/native/src/player_runtime/replay.rs) ·
[Sourceからの結合](/mnt/gf_data/model5-native-replay-20261129/extract_source.py) ·
[通常反復ドライバー](/mnt/gf_data/model5-native-replay-20261129/run_matrix.sh) ·
[詳細計時ドライバー](/mnt/gf_data/model5-native-replay-20261129/run_details.sh) ·
[計測・照合条件](/mnt/gf_data/model5-native-replay-20261129/check_results.py) ·
[環境とwheelのSHA](/mnt/gf_data/model5-native-replay-20261129/environment.txt)

## 512試合の採点TIDのPMU

CUPTIと記録を切った専用試行を各1回。カウンターは採点TIDのユーザー空間のみで、CPU周辺の
送信・待ち・退役を含むスレッドの寿命を測定した。Dは実収集の形状／グループ構成で、
B/C固定のようにグループを揃えた比較ではない。

| カウンター | B固定 | C固定＋Simulator負荷 | D正規収集 |
| --- | ---: | ---: | ---: |
| cycles (G) | 11.753 | 14.188 | 26.829 |
| instructions (G) | 14.185 | 14.558 | 17.348 |
| 汎用cache misses (M) | 293.270 | 354.298 | 631.375 |
| L1D read misses (M) | 401.758 | 410.425 | 534.090 |
| L1I read misses (M) | 175.172 | 186.522 | 238.870 |
| IPC | 1.207 | 1.026 | 0.647 |
| cycles／reference cycles | 1.108 | 1.111 | 1.110 |

B→Cでは前後の命令数が約2.6%増、cyclesは約20.7%増、汎用missは約20.8%増、IPCは約15.0%低下。
L1DとL1Iのread missは取得できたが、LLC read missはENOENT。L2別カウンターとDRAM帯域は
未取得。SMTのsibling配置は確認したが、同時実行のSMT単独寄与は分離していない。
cycles／reference cyclesはWSL2ゲスト値の比。実効クロックのHzは未取得。
同一形状下のCでIPC低下を確認できたが、特定階層のキャッシュミスだけにCPU時間の増加を帰属できない。
[PMU B](/mnt/gf_data/model5-native-replay-20261129/run-512-B-pmu/pmu.json) ·
[PMU C](/mnt/gf_data/model5-native-replay-20261129/run-512-C-pmu/pmu.json) ·
[PMU D](/mnt/gf_data/model5-native-replay-20261129/live-eager-baseline-512-4/pmu.json)
