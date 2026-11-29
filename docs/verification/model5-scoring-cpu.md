# Model5 W8 採点スレッドのCPU計測

[Native固定再生の検証](model5-native-inference-replay.md)に続き、採点スレッド内を比較した。モデルは
同じseed 17のModel5 W8/G0、GPUはRTX 5070 Ti、PyTorch 2.14.1+cu132、CUDA 13.2、FP32 IEEE。
PyTorchの実効スレッド数はintra-op 1、inter-op 16で、両方の採点スレッドで `inference_mode` を確認した。
Simulatorは `2205363`、起動v2、試合履歴・アーカイブ・snapshot有効、HTTPログはerrors。
計測フックは `/mnt/gf_data/model5-scoring-cpu-20261129` の隔離コピーに置いた。

512試合の正規収集は、同じseedで席を入れ替えた2試合を1グループとし、1グループにつき
1 TestServerを起動した。収集マニフェストには256の異なるserver instance IDがあり、
OSの観測でも `gf-test-server` 256プロセスの同時存在を確認した。接続先はすべて同一ホストの
ループバック。今回のNative固定再生はサーバーを起動しないため、この比較にはホストの同居負荷の差が含まれる。
[プロセス観測](/mnt/gf_data/model5-scoring-cpu-20261129/live-eager-capture-512-2/observer/process.jsonl)

## 同一入力・同一グループのForward

512試合を自然終了させた正規収集でNative入力とCUPTIを同時に記録し、そのテープをNative FIFOに
投入して同じグループを作った。両方とも373 Nativeバッチ、854採点グループ、8,225判断。
10,469行動のsealed Sourceを監査し、PPO更新・公開まで確認した。再生照合では、172,725個の
入力バッファ、全候補のlog-prob、value、抽選、前後RNG、履歴、退役が一致した。
512試合の新規詳細計測は各1回。CUPTIとテープ記録による負荷があるため、以下は区間別の診断値。
[Source突合](/mnt/gf_data/model5-scoring-cpu-20261129/live-eager-capture-512-2/source-join.json) ·
[全件照合](/mnt/gf_data/model5-scoring-cpu-20261129/fixed-512-proof/qualification.json) ·
[正規収集の結果](/mnt/gf_data/model5-scoring-cpu-20261129/live-eager-capture-512-2/summary.json)

Forwardマーカー内で、採点TIDの最も内側にあるATen演算にホスト壁時計を割り当てた。
各グループの演算別呼び出し回数が一致した。演算が保持しているCUDA発行や、実行中に生じた待ちは
ホスト壁時計に含まれる。別に示すCPU実行やCUDA APIの時間と足し合わせると重複する。

| ATen演算 | 各条件の回数 | Native再生 秒 | 正規収集 秒 | 1回あたり μs 再生 / 正規 |
| --- | ---: | ---: | ---: | ---: |
| 全演算 | 516,312 | 1.592 | 3.797 | 3.08 / 7.35 |
| `addmm` | 7,576 | 0.158 | 0.441 | 20.83 / 58.28 |
| `fill_` | 45,693 | 0.288 | 0.537 | 6.31 / 11.75 |
| `index` | 5,788 | 0.083 | 0.261 | 14.28 / 45.08 |
| `masked_fill_` | 4,190 | 0.039 | 0.203 | 9.36 / 48.40 |
| `copy_` | 20,483 | 0.160 | 0.295 | 7.80 / 14.42 |
| `cat` | 10,088 | 0.112 | 0.232 | 11.15 / 22.98 |
| `bmm` | 1,628 | 0.068 | 0.156 | 41.88 / 95.64 |

Forward内のATenホスト時間差は2.205秒。Forward全体を囲った採点TID時計でも、CPU実行は
2.056 → 4.629秒だった。CUDA発行APIのホスト和集合は0.732 → 1.436秒、GPU活動の和集合は
0.357 → 0.407秒。独立に見た前回のCUPTIなしの同一グループ比較でも、Forward＋D2HのCPU実行は
1.720 → 4.279秒だった。固定再生だけがテープの20 Nativeバッチで事前暖機するため、両側の
最初の100採点グループを除いても比較した。残る754グループ・449,034演算でも1.400 → 2.827秒。
個々の演算におけるオンCPU、キャッシュ、CUDAドライバー、GILの寄与は分離できていない。
[同一グループの全演算集計](/mnt/gf_data/model5-scoring-cpu-20261129/scorer-exact.json) ·
[最初の100グループを除いた集計](/mnt/gf_data/model5-scoring-cpu-20261129/scorer-after-first100.json) ·
[転送・発行・CPU区間](/mnt/gf_data/model5-scoring-cpu-20261129/scorer-waits.json)

前回の別グループ同士の詳細トレースも再集計した。物理行・実行行・候補枠・イベント枠・
scalarの区別を揃え、演算別のNative再生の単価を正規の回数に当てた。正規側の533,290演算を
対応付けた。重なる形状の範囲では、グループ構成・回数が変わる効果は **−0.105秒**、
同じ形状・演算で1回あたりが長くなる効果は **+2.435秒**。一致する形状がなく比較から外した
時間はNative 0.037秒、正規0.047秒だった。グループ分布が異なる1対の診断計算であり、
通常収集の全試行の分布にそのまま適用できる係数ではない。
[前回トレースの形状補正集計](/mnt/gf_data/model5-scoring-cpu-20261129/scorer-historical.json)

## 採点スレッドの時計

共通の範囲は最初のバッチがPyO3から返った直後から、最後の採点・応答・履歴受理を処理した
ループの末尾まで。間にある次バッチ取得と退役は含む。全スレッド寿命も計時し、共通範囲の
前後を別記した。CPU実行は `thread_time_ns`、実行可能なOS待ちは `schedstat` のrunqueue、
残りはwallから両者を引いたoff-CPU残差。個々のブロック原因は残差から直接識別できない。

| 区間・計時（秒） | Native固定 | 正規収集 | 正規−固定 |
| --- | ---: | ---: | ---: |
| 共通範囲 wall | 4.220 | 12.440 | 8.220 |
| CPU実行 | 4.055 | 9.947 | 5.892 |
| OS runnable待ち | 0.007 | 0.451 | 0.443 |
| 次のwork取得中のoff-CPU残差 | 0.143 | 0.630 | 0.486 |
| 採点・応答・受理中のoff-CPU残差 | 0.015 | 1.387 | 1.372 |
| 途中退役中のoff-CPU残差 | 0.000 | 0.026 | 0.026 |
| その他・最初のバッチまでのwall | 0.010 | 0.249 | 0.239 |
| その他・最後の結果以降のwall | 12.407 | 35.601 | 23.194 |
| 採点スレッド全寿命 wall | 16.636 | 48.290 | 31.653 |
| 同 CPU実行 / runnable / off-CPU残差 | 14.171 / 0.010 / 2.455 | 20.170 / 0.451 / 27.669 | |

共通範囲の差の約72%がCPU実行、約5%がOSのrunnable待ち、約23%がoff-CPU残差だった。
前後の「その他」にはProfiler停止・トレースのJSON出力とサービス停止待ちが入る。
次バッチ取得はNativeの形成・退役待ちを含む。採点中の残差には、実際の同期やロック等の
詳細を区別できない分を残した。採取試行のPyO3 exportにかかった0.892秒には
入力テープのシリアライズがあり、応答処理には結果記録もある。Python側もDで入力を採取するため、
8.220秒差の成分を無計測の収集へ直接換算できない。前回の未記録・CUPTIなしの中央値は
同規模でNative固定2,791.5判断/秒、正規504.6判断/秒。前回の512で確認したCPU競合は
原因の一部で、今回もキャッシュ階層やGILへの一意の帰属はできていない。
[採点TID生時計](/mnt/gf_data/model5-scoring-cpu-20261129/live-eager-capture-512-2/scorer-cpu.json) ·
[前回の通常計時](model5-native-inference-replay.md#通常計時の3反復)

## CPU抽選

前回の0.855秒を同じトレースから分類した。`multinomial` の入れ子を含む和集合は0.217秒、
その外側でATenとして見えた時間は0.050秒、ATenラベルの外側は0.588秒。外側には
Python、Generatorの生成・状態処理、未分離のoff-CPU時間が含まれる。
次の内訳は今回の新しい同一入力試行に計時点を加えた値。前回の0.638秒を項目別に遡及配賦する
用途には使わない。参加者ごとの初回に当たる765判断ではseedを設定し、残り7,460判断では
Nativeが渡した状態を復元した。

| 抽選処理 | Native固定 wall 秒 | 正規収集 wall 秒 |
| --- | ---: | ---: |
| 確率行のTensor view取得 | 0.027 | 0.061 |
| Runtime照合とGenerator生成 | 0.018 | 0.029 |
| seedの設定 | 0.001 | 0.001 |
| 入力状態をwritableにコピー | 0.012 | 0.049 |
| 状態をTorch viewにする | 0.011 | 0.024 |
| `set_state` | 0.005 | 0.007 |
| `multinomial` のPython呼び出し全体 | 0.213 | 0.558 |
| CPU scalar取得 | 0.011 | 0.058 |
| `get_state` | 0.011 | 0.021 |
| 状態のNumPy view | 0.017 | 0.034 |
| 次状態のbytes化 | 0.006 | 0.010 |
| 未帰属（Pythonラッパー、計時・集計点などを含む） | 0.082 | 0.189 |
| 全体 | 0.414 | 1.042 |
| うち `multinomial` の呼び出し外 | 0.201 | 0.484 |

正規の抽選全体はCPU 0.816秒、off-CPU差0.226秒。例えば `multinomial` はwall 0.558秒、
CPU 0.427秒。前回の0.855秒ではCPU 0.657秒、off-CPU差0.198秒だった。抽選済みindexの
`.item()` はD2H後のCPUテンソルを読む。CUDA同期APIと抽選窓には時計合わせの誤差を含む
小さな重なりがある。同期API名に限った集計から、割り当てや他のAPIで発生する待ちは推定できない。
小区間は2種類の時計を連続で読むため誤差があり、表は0.001秒丸め。
[CPU抽選の全項目とCPU時計](/mnt/gf_data/model5-scoring-cpu-20261129/scorer-exact.json)

### 結果と履歴の所有権

- 全log-probは1回のD2H後にNumPy viewで行を公開する。PyO3はRust Vecへコピーし、元候補数、
  全有限値、選択index、identityをバッチの原本と照合する。ActorがSourceへ渡すのは選択log-probと
  valueだが、Promiseは全候補を保持して複数waiterへ複製できる。今回のテープは各段で約3.13 MB。
  所有権共有でPromiseの複製を減らす可能性はあるが、効果と複数waiterの契約は未検証。
- 参加者別RNGはRustが所有する。PyBytesへ渡した状態をPythonがwritableな領域でTorchへ渡し、
  次状態のbytesをPyO3がRustへ戻す。1状態5,056 Bで出力は約41.6 MB。Rustは受理時だけ進める。
- 履歴受理は成功した行だけを選び、左側の古い射影を窓外へ出して時点・revision・event境界を進める。
  受理時にはPythonタプル参照を更新する。採点時に確保する行別射影のcloneは採点バンク全体や
  Graphの有効期間をまたいで保持しないための処理で、これと受理時の参照更新を区別した。
  履歴受理のCPUは固定0.010秒、正規0.038秒だった。

[PythonのD2Hと抽選](../../src/gf_models/rust_player.py#L892) ·
[PyO3の行搬送](../../native/src/player_runtime/batch.rs#L706) ·
[Rust全行検証とRNG受理](../../native/src/player_runtime/batch.rs#L427) ·
[Promise](../../native/src/player_runtime/requests.rs#L84) ·
[履歴受理](../../src/gf_models/rust_player_sequence.py#L72)

## 等価実装の採否

512試合テープから96グループの901判断を抽出し、採点後のCPU抽選を6組交互に反復した。
元のseed・状態と記録log-probを参照して、確率はCPUでFP32 expを取った。901判断の抽選と次RNGは
元の記録と一致した。各案とも元のCPU実装と抽選・次RNGが完全一致し、不正な状態とruntimeの拒否、
復元エラー後のseed指定の再試行、グローバルRNGの不変を確認した。表は入力のCPU Tensorを
実経路と同様に `inference_mode` 内で作成した補足試行の採点TID CPU差。正数が改善。

| 試した変更 | 差 μs/判断 中央［範囲］ | 改善した組 |
| --- | ---: | ---: |
| writable bytearray＋`torch.frombuffer` | +0.386［−4.566, +1.414］ | 4 / 6 |
| 確率行の `unbind` | +0.364［−1.072, +2.454］ | 4 / 6 |
| CPU Generatorをグループ内で共用し毎回seed設定または復元 | +0.905［+0.532, +1.141］ | 6 / 6 |

別の初回計測でもGeneratorの方向は同じだった。そこでこの案だけを実際のNative固定再生で
CUPTIとテープ出力を切り、順に基準→変更、変更→基準、基準→変更で測定した。854グループ、
8,225判断、重み・入力・容量予約は同じ。各回のGPUピークはallocated 125,109,760 B、
reserved 180,355,072 B。行単位の抽選区間は各組で8.5、11.1、9.7 ms短くなった。
この区間は、共用Generatorのグループごとの生成と解放を除く。

| Native固定再生 | 秒の中央値［範囲］ | 判断/秒の中央値 | 行単位の抽選壁時計の中央値 秒 |
| --- | ---: | ---: | ---: |
| 基準 | 2.6832［2.6388–2.6846］ | 3,065.4 | 0.1551 |
| グループ内Generator | 2.6554［2.6461–2.6571］ | 3,097.4 | 0.1466 |

再生全体の差は組別に −7.3、+29.2、+26.1 msで、改善方向が揃わなかった。別の照合試行で
全候補log-prob、value、前後RNG、抽選、履歴、受理と退役が一致した。
行単位の抽選区間で確認できた差の規模は約0.01秒。前回の正規収集512の3反復範囲は約0.28秒で、
通常経路を変更する根拠には至らなかった。3案とも隔離試行で終了し、変更案の256・512試合の
正規収集への投入は見送った。正規の512試合採取では現行構成でPPO更新、公開、Source監査を通した。

[CPU予備試行](/mnt/gf_data/model5-scoring-cpu-20261129/sampler-micro.json) ·
[補足試行](/mnt/gf_data/model5-scoring-cpu-20261129/sampler-micro-inference-bank.json) ·
[Native固定3組のログ](/mnt/gf_data/model5-scoring-cpu-20261129/screen-scratch-generator.log) ·
[変更案の全件照合](/mnt/gf_data/model5-scoring-cpu-20261129/fixed-512-reuse-proof/qualification.json)

## 再現手順

前回のNative診断v3 wheelとその採点実装を使った。詳細計測はRTX 5070 Tiの空きを確認し、
正規のGPUリース・容量判定と通常の保存を通す。捕捉・プロファイラーによる差があるため、
正規収集の速度には[前回の通常比較](model5-native-inference-replay.md#通常計時の3反復)を使う。

```bash
cd /mnt/gf_data/model5-scoring-cpu-20261129
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
rep=20                     # 未使用の試行番号
live="live-eager-capture-512-$rep"
fixed="fixed-512-detailed-$rep"
runtime/bin/python -E run_live.py capture 512 "$rep" --scorer-detail
runtime/bin/python -E extract_source.py "$live"
runtime/bin/python -E bench_replay.py "$live" "$fixed" fixed --profile --scorer-detail
runtime/bin/python -E bench_replay.py "$live" "fixed-512-proof-$rep" fixed --verify --trace --record-output
runtime/bin/python -E verify_native.py "$live" "fixed-512-proof-$rep" fixed
runtime/bin/python -B analyze_scorer.py exact --live "$live" --fixed "$fixed" --output "scorer-exact-$rep.json"
runtime/bin/python -B analyze_wait.py --live "$live" --fixed "$fixed" --output "scorer-waits-$rep.json"
```

[診断集計](/mnt/gf_data/model5-scoring-cpu-20261129/analyze_scorer.py) ·
[同期・抽選集計](/mnt/gf_data/model5-scoring-cpu-20261129/analyze_wait.py) ·
[CPU予備試行スクリプト](/mnt/gf_data/model5-scoring-cpu-20261129/sampler_micro.py)
