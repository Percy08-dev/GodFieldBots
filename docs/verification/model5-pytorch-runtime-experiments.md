# Model5 W8 の PyTorch 標準最適化の検証

[実験設計](../design/model5-pytorch-runtime-experiments.md) ·
[前回の監査](model5-pytorch-best-practices.md)

PyTorch `2.14.1+cu132`、CUDA 13.2、driver 610.88、RTX 5070 Ti（16,303 MiB）、Ryzen 7 9800X3D、
WSL2 Linux 6.18.58.1。Model5 parallel-window W8、G0、seed 17、FP32 IEEE、決定論設定。
Native幅32、形成待ち1 ms、公式Simulator `2205363`、起動v2、通常保存・HTTPログ `errors`。
計測用の差分は独立したソースコピーに置き、既存のNative拡張、モデル定義、合法候補生成、PPO、保存形式を使用した。
[実機環境の記録](/mnt/gf_data/model5-live-trace-20261129/environment.log)

## 固定再生の比較

同一入力・グループ順・バケット・G0重みで8,225判断／1,071組を再生した。無負荷の値は同じプロセス内の
warm 3反復。下表の負荷ありは初回スクリーニングの各1試行。公式Simulator 256プロセスで別に
元のHTTP予定を再生し、512試合、10,469行動、56,324要求を完走した。その開始後約2.5秒から固定採点を計測した。
採点側はRust Actorから供給を受けず、同じNumPy packing、H2D、計算、D2H、CPU抽選、既存Python履歴受理を実行する。
通常計時からCUPTIと数値照合の記録を外した。Torchのピークは固定再生プロセス内のallocated／reserved。
実験のGPUジョブは逐次実行し、起動前後に未解決チケットを確認した。Windowsホスト全体の排他までは観測していない。

| 方式 | 無負荷 判断/秒、中央値［範囲］ | 負荷あり 判断/秒 | 無負荷 warm CUDA MiB |
| --- | ---: | ---: | ---: |
| Eager、`no_grad`、inter-op 16 | 2,922［2,917–2,928］ | 2,309 | 79.6／110 |
| `inference_mode` | 3,027［2,979–3,070］ | 2,471 | 79.6／110 |
| inter-op 1 | 2,910［2,894–2,954］ | 2,313 | 79.6／110 |
| inter-op 2 | 2,874［2,858–2,901］ | 2,331 | 79.6／110 |
| inter-op 4 | 2,901［2,855–2,907］ | 2,259 | 79.6／110 |
| CPU affinity分離 | 2,901［2,875–2,915］ | 2,388 | 79.6／110 |
| compile default | 2,902［2,846–2,930］ | 2,306 | 79.1／190 |
| compile reduce-overhead | 2,887［2,836–2,899］ | 2,299 | 79.7／216 |
| 部分compile（候補logits） | 3,004［2,950–3,005］ | 2,470 | 77.6／184 |
| 明示CUDA Graph（混合） | 3,529［3,520–3,636］ | 2,906 | 113.9／190 |

affinityは既存のSMT対CPU 14–15のうち採点TIDを14に置き、Simulatorと負荷クライアントを
0–13に制限した。負荷試験では全256サーバーの実CPUマスクを確認した。BotのTokio、
Pythonメインスレッドなどは共通のCPU集合を使用する。inter-op設定は別プロセスで値を代入し、
採点スレッドで1／2／4を確認した。intra-op、OpenMP、MKLは各1。
[固定採点スレッド](/mnt/gf_data/model5-pytorch-runtime-20261129/quiet-affinity-screen/worker.json) ·
[負荷側の配置](/mnt/gf_data/model5-pytorch-runtime-20261129/pressure-affinity-screen/load-result.json)

全方式で8,225行の全候補log-prob・確率・価値を既存のatol／rtol `1e-5` 内で照合した。
CPU設定とinference_modeの数値はバイト一致、compileとGraphの最大差はlog-prob `9.54e-7` 以下、
確率 `5.97e-8` 以下、価値 `5.97e-7` 以下。抽選インデックスと次RNGは全方式で完全一致した。
RNGは比較用に各席をseed 17から独立初期化した。テープが持つ受理マスクで履歴を更新し、
採点時の過去フレーム数と全グループ後の退役を照合した。実際のRust受理は正規収集の証拠を使用する。

### Compileの費用と動的形状

全体compileはW8の実行行だけを対象にし、妥当な履歴の準備、PyO3、CPU抽選と容量管理は外側に置いた。
部分compileの対象はチャンク内の候補採点。動的形状の設定はPyTorch標準の `dynamic=None` を使った。
ホストのコンパイル並行数は比較の3方式すべて2に揃えた。

| 方式 | 初回warmup全体・秒 | ディスクキャッシュ再利用の初回warmup・秒 | ディスク再利用後のwarm 判断/秒 | 初回CUDA予約ピーク |
| --- | ---: | ---: | ---: | ---: |
| Eager | 3.307 | 対象外 | 2,922 | 110 MiB |
| default | 28.615 | 10.299 | 2,876 | 190 MiB |
| reduce-overhead | 27.961 | 10.402 | 2,893 | 216 MiB |
| 部分compile | 14.444 | 6.804 | 3,005 | 184 MiB |

warmup全体には最初の8,225判断の採点を含む。3方式とも固有グラフ8件（初回と7回の再コンパイル）、
9回目のコンパイル試行でDynamoの上限8に到達し、Eager fallbackを観測した。
候補軸64／512や実バッチ行数の違いがguard候補になった。集計したguard失敗は各36、
実際に捕捉できた区間のgraph breakは0。ディスク再利用では各8件のInductor FX graph cache hitを確認した。
guard失敗件数は再コンパイル件数や全採点に占めるコンパイル済み実行率と区別する。
[2.14 torch.compile](https://docs.pytorch.org/docs/2.14/generated/torch.compile.html) ·
[2.14 コンパイル診断](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_troubleshooting.html)

### 明示Graphの範囲

固定再生で最も頻出する物理形状 `(32,64,16)` に一つのGraphを使った。580／1,071組・
7,031／8,225判断をGraphで処理し、残りは既存Eagerを使用した。Eagerはダミー行を外すので、
実行FLOP数は異なる。比較にはpaddingを含むステージング、元の候補マスクと処理時間を含めた。
固定再生でのcapture（prewarmを含む）は0.409秒、private poolは24 MiB、
静的入力との合計27,316,544 B。保管する履歴射影は再利用可能なGraph出力から複製し、
blocking D2Hと既存の退役フェンスを維持した。
[PyTorch 2.14 CUDA semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html)

## Rust・PyO3を含む固定再生の可否

長期保存テープは実行グループに分割された後の数値行を持つ。公開Rust Dispatcherへのenqueueは
元の可視観測・イベント・ルール・候補表を含む `ControlInput` を要求する。公開コンストラクターも
通常の非sequence用で、実収集は貸与されたsequence Dispatcherを使う。
既存の `fixed_parity.py` はPythonの履歴受理を通すが、Nativeの受理にはACKスタブを使う。
同一テープによるRust/PyO3完全再生は未実施。元の実収集トレースと今回の正規収集を経路差の証拠とした。
[NativeのAPI](../../native/src/player_runtime/batch.rs#L783) ·
[以前の固定検証](/mnt/gf_data/model5-group-settlement-20261129/fixed_parity.py) ·
[Native経路の実測](model5-inference-service-hypotheses.md)

## CPUハードウェアカウンター

別試行で、固定Eagerを実行するTIDのユーザー空間に対し `perf_event_open` を使った。
イベントのrunning/enabled比は全項目で100%。測定窓は固定再生全体で、CPU壁時計とrunnable待ちの
表はその内側の採点区間を合計したもの。各条件1回。

| 指標 | Simulator負荷なし | Simulator負荷あり |
| --- | ---: | ---: |
| cycles | 11.853 G | 14.452 G |
| instructions | 13.692 G | 13.920 G |
| IPC | 1.155 | 0.963 |
| cache misses | 333.52 M | 415.59 M |
| cycles／reference cycles | 1.1103 | 1.1084 |
| 採点スレッド CPU実行 | 2.750秒 | 3.423秒 |
| Linux runnable待ち | 6.19 ms | 8.72 ms |

同じ入力で命令数の増加は1.7%だが、cyclesは21.9%、cache missesは24.6%増え、IPCは16.6%低下した。
ホストの実行待ちだけではこの差を説明できない。キャッシュまたはメモリ競合の仮説と整合するが、cache missesの
イベントは発生箇所やメモリ待ちへ費やしたサイクルを区別しない。cycles／reference cyclesはWSLで取得した
無次元の参考値で、ホストの実効クロックのHzは未計測。
[無負荷 PMU](/mnt/gf_data/model5-pytorch-runtime-20261129/quiet-eager-pmu/fixed.json) ·
[Simulator負荷あり PMU](/mnt/gf_data/model5-pytorch-runtime-20261129/pressure-eager-pmu/fixed.json)

## GPU詳細プロファイル

無負荷のwarm固定再生を各1回、Shape記録・メモリ追跡を外したCUPTI付きで記録した。
ATenとCUDA APIはホストの区間和集合、CUDA活動はkernelとcopyのデバイス区間和集合。
CUDAアイドルは同じProfiler窓の差分であり、GPU全体の利用率や通常収集のアイドルとは区別する。
ATenホスト区間がCUDA発行区間を内包し得るので、この2列は加算しない。

| 方式 | ATenホスト秒 | CUDA発行API 回／秒 | GPU kernel 回／秒 | CUDA活動秒 | 窓内CUDAアイドル秒 | 採点TID CPU秒／runnable ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.745 | 150,183／0.861 | 150,183／0.239 | 0.390 | 3.526 | 3.798／6.13 |
| inference_mode | 2.657 | 150,183／0.867 | 150,183／0.237 | 0.389 | 3.427 | 3.688／14.56 |
| compile default | 2.680 | 142,429／0.829 | 142,429／0.230 | 0.381 | 3.493 | 3.753／8.62 |
| compile reduce-overhead | 2.808 | 140,362／0.851 | 142,775／0.230 | 0.390 | 3.635 | 3.875／15.58 |
| 部分compile | 2.707 | 129,914／0.791 | 129,914／0.239 | 0.390 | 3.562 | 3.814／4.35 |
| 明示Graph | 2.112 | 94,310／0.620 | 158,110／0.282 | 0.438 | 2.726 | 3.049／0.65 |

明示Graphの発行APIには `cudaGraphLaunch` 580回、reduce-overheadでは69回を含む。
明示Graphは固定幅で処理するためGPU kernelが増えたが、CPUからの発行数は37.2%減った。
CUPTIを切った速度表ではGraphの効果が残り、Profiler付き結果だけで速度を判断しなかった。

warm窓の1,071グループに対し `TorchDynamo Cache Lookup` は各1,071件。ホスト時間は
default 19.9 ms、reduce-overhead 20.9 ms、部分compile 31.7 msで、guard評価とlookupを含む指標。
guard評価だけの時間は分離していない。 `Torch-Compiled Region` は全体compile各69件、
部分compile 793件。上限到達後も既存guardが通るグループではキャッシュ済み領域を使う。
ログの `graph_breaks,recompiles,dynamic` はこの診断試行でだけ有効にした。
[集計JSON](/mnt/gf_data/model5-pytorch-runtime-20261129/intermediate.json) ·
[GraphのGPUトレース](/mnt/gf_data/model5-pytorch-runtime-20261129/quiet-graph-cupti/gpu.trace.json) ·
[コンパイルの詳細ログ](/mnt/gf_data/model5-pytorch-runtime-20261129/quiet-default-cupti.log) ·
[PyTorch 2.14 Profilerによるcompile診断](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html)

## 正規収集で固定再生の短縮が縮む理由

512試合の最初の有効なEager／Graphの比較では、両方とも8,225判断だった。
採点グループは1,235から1,631に増え、Graphは1,106組・7,031判断を処理した。
採点forward＋D2Hのホスト計時は5.984 → 3.524秒に減った。
H2D・Graph履歴準備を含む区間は1.084 → 1.765秒、Native取り出し待ちは3.715 → 5.091秒に増えた。
収集は15.737 → 15.797秒。実試合の応答時刻が変わるため採点グループも変化し、
固定テープで得た採点短縮がそのまま収集を短縮する条件は成立しなかった。
各区間の時間は既存のホスト計時で、各試合の組み立て時間の和や重複する区間を収集壁時計に加えない。
[512 Eagerの記録](/mnt/gf_data/model5-pytorch-runtime-20261129/live-eager-baseline-512-1/summary.json) ·
[512 Graphの記録](/mnt/gf_data/model5-pytorch-runtime-20261129/live-graph-baseline-512-1/summary.json)

## 256・512試合の正規収集比較

CUPTIを切り、設定した同時数と同数の試合をすべて自然終了させた。256試合は各5,088行動／3,938判断、
512試合は各10,469行動／8,225判断。表は3反復の中央値［最小–最大］、または1試行の生値。
「収集秒」は既存収集計時の値。「公開まで」はホストの収集フェーズ開始から保存フェーズ終了までで、
Graphは計時範囲に入るcapture費用もこの公開までの値に含む。PSSはプロセスツリーの最大サンプル。
推論CUDAはPyTorch allocated／reservedピーク。採否は通常の収集・PPO・公開の範囲で判断した。

| 試合 | 方式 | n | 行動/秒 | 判断/秒［範囲］ | 収集秒 | PPO秒 | 公開まで秒［範囲］ | 推論CUDA MiB | PSS GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | Eager | 3 | 574.8 | 444.8［423.2–445.4］ | 8.852 | 7.847 | 21.597［21.089–21.668］ | 83.5／124 | 3.29 |
| 256 | inference_mode | 3 | 630.5 | 488.0［468.8–491.7］ | 8.069 | 7.897 | 20.259［20.254–21.018］ | 83.3／124 | 3.28 |
| 256 | 明示Graph | 3 | 602.8 | 466.6［464.3–471.6］ | 8.441 | 7.958 | 21.058［20.595–21.075］ | 118.9／210 | 3.33 |
| 256 | inter-op 1 | 1 | 582.7 | 451.0 | 8.732 | 7.997 | 21.040 | 83.3／112 | 3.31 |
| 256 | inter-op 2 | 1 | 564.5 | 436.9 | 9.013 | 7.867 | 21.447 | 85.0／126 | 3.28 |
| 256 | inter-op 4 | 1 | 576.1 | 445.9 | 8.832 | 7.917 | 21.165 | 84.0／112 | 3.32 |
| 256 | CPU affinity | 1 | 600.6 | 464.9 | 8.471 | 8.088 | 20.707 | 84.5／112 | 3.28 |
| 512 | Eager | 3 | 651.1 | 511.6［441.8–522.7］ | 16.078 | 15.354 | 38.861［37.952–40.893］ | 86.3／134 | 4.14 |
| 512 | inference_mode | 3 | 664.7 | 522.3［498.8–522.7］ | 15.749 | 15.412 | 38.107［37.903–38.744］ | 87.3／142 | 4.14 |
| 512 | 明示Graph | 3 | 662.7 | 520.7［477.0–520.7］ | 15.797 | 15.412 | 38.414［38.071–39.303］ | 121.6／200 | 4.16 |
| 512 | inter-op 1 | 1 | 667.8 | 524.7 | 15.677 | 15.354 | 38.204 | 87.1／134 | 4.14 |
| 512 | inter-op 2 | 1 | 664.7 | 522.2 | 15.750 | 15.362 | 38.275 | 89.4／122 | 4.15 |
| 512 | inter-op 4 | 1 | 671.7 | 527.7 | 15.587 | 15.333 | 38.178 | 86.6／122 | 4.15 |
| 512 | CPU affinity | 1 | 617.4 | 485.1 | 16.957 | 15.302 | 39.148 | 87.2／142 | 4.19 |

計測前の固定再生で全体compileにはwarm短縮が得られず、部分compileも冷間・ディスク再利用の費用が残った。
さらに動的形状でコンパイルが発生する方式の常駐・一時割当を正規のDeviceAccountで資格化していない。
compile 3方式の正規収集は未実施。

256試合のGraphはcapture 0.334秒、512試合は0.340秒（3回中央値）。
実測の静的入力＋プール予約は全試行27,316,544 B。正のGraph再生件数はNative側と照合し、
捕捉前にsequence予約、capture用hold、最大Eager fallbackと両容量上限を確認した。
Graphが許可されない幅8はEagerに退避した。幅32の接続スモークでは150回のGraph再生と
PPO更新・公開・Source監査を確認した。

初回のinference_mode 256試行は隔離ソース修正中で、PPO後の監督確定に失敗したため除外した。
ソースを固定した同じ方式の再試行3回を使用した。
[失敗時の監督ログ](/mnt/gf_data/model5-pytorch-runtime-20261129/live-inference-baseline-256-1/observer/command.stderr.log) ·
[32試合Graphスモーク](/mnt/gf_data/model5-pytorch-runtime-20261129/live-graph-baseline-32-2/summary.json) ·
[通常経路の全試行](/mnt/gf_data/model5-pytorch-runtime-20261129/results.json)

### 実収集のGPU時系列

512試合を各1回、プロファイル付きで別実行し、両方とものべ512試合が自然終了した。
join済み区間の実測同時ピークは両方とも511。GPU時刻はNative／Pythonイベントとマーカーで整列した。

| 方式 | 採点グループ | GPU窓 秒 | GPU活動／アイドル 秒 | GPU kernel 回／秒 | ATen／CUDA発行ホスト秒 | 採点TID CPU秒／runnable ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 931 | 11.512 | 0.424／11.088 | 136,329／0.222 | 5.682／1.626 | 7.898／345 |
| 明示Graph | 1,135 | 10.913 | 0.530／10.382 | 166,481／0.299 | 4.321／1.287 | 6.483／299 |

サービスのCUDA発行APIは136,329 → 96,411回で、Graph launchを637回含む。
Profiler付きで分布とカーネル数も変わるため、上のアイドル差を通常計時の短縮量には換算しない。
[512 Eager時系列集計](/mnt/gf_data/model5-pytorch-runtime-20261129/live-eager-trace-512-1/analysis.json) ·
[512 Graph時系列集計](/mnt/gf_data/model5-pytorch-runtime-20261129/live-graph-trace-512-1/analysis.json) ·
[実収集のATen・発行集計](/mnt/gf_data/model5-pytorch-runtime-20261129/live-host-cupti.json)

## 採用判断と変更範囲

- **採用はCUDAのModel5 parallel-window W8の `inference_mode`。** 256試合では判断/秒の中央値が
  444.8 → 488.0（+9.7%）、公開までが21.597 → 20.259秒（−6.2%）。全有効試行で改善方向が一致した。
  512では判断/秒が511.6 → 522.3、公開までが38.861 → 38.107秒。範囲が重なり、512の改善量は未確定。
  512の推論CUDAピーク中央値は86.3／134 MiBから87.3／142 MiBへ増え、容量判定を通過した。
- **明示Graphは実験終了。** 固定再生では+20.8%／+25.9%（後者は負荷あり1試行）。256試合では+4.9%。
  512での差は範囲内で、通常収集のCUDA予約ピーク中央値は134から200 MiBに増えた。
- **inter-opとaffinityは変更を見送り。** inter-op各値は固定で一貫した向上がなく、通常収集は各規模1回。
  affinityは256の単発で正方向、512では判断/秒485.1、公開39.148秒でEager中央値より遅かった。
- **compile 3方式は見送り。** 全体2方式でwarm改善が得られず、部分compileにも初回と再起動の追加費用が
  あった。動的なgroup領域で発生する追加割当・プールを正規収集へ持ち込む資格化は行っていない。

収集に結び付けたcheckpointがすべてW8のCUDA sequenceである場合に、既存ロック内の採点コンテキストを切り替える。
受理、scalar fallback、bounded staging、PPO、保存・公開、同一producerでの再開検査は既存経路を使う。
Pythonコード指紋の更新には既存のproducer契約が適用される。モデル識別子や重みの形式に移行はない。
[採点実装](../../src/gf_models/rust_player.py#L462) ·
[回帰試験](../../tests/test_model5_w8_inference_mode.py)

設計と隔離実装は独立したアーキテクチャ・正当性レビューを受け、実Graph件数の照合、収集ソースの
スコープ、複数退役での記録保持、affinityエラー処理、プロファイル反復ごとのCPU区間集計を修正した。
採用コードも独立に適合性・正当性をレビューした。CPU回帰は81件合格、13件スキップ。
26件の通常収集と固定の全10条件について、自動照合を再実行した。
採用コードをそのままコピーした別の通常経路でも、256・512試合を各1回、Source監査・容量判定・PPO・
公開まで通した。収集は455.2／516.0判断/秒、公開まで21.160／38.445秒だった。
この2件は適用後の経路確認で、隔離比較表の中央値には加えていない。
[採用後256試合](/mnt/gf_data/model5-pytorch-runtime-20261129/adoption-proof/live-w8-adopted-baseline-256-1/summary.json) ·
[採用後512試合](/mnt/gf_data/model5-pytorch-runtime-20261129/adoption-proof/live-w8-adopted-baseline-512-1/summary.json)

## 再現と成果物

一時データは `/mnt/gf_data/model5-pytorch-runtime-20261129`。
保存テープ、実機条件、同じSimulatorとNative拡張を使う。通常性能はCUPTIを切ってGPUジョブを逐次実行する。
新しい実行名を指定する。ディスク再利用の比較では同じ候補の空キャッシュから1プロセス目を起動し、
そのディレクトリを2プロセス目で再利用する。

```sh
run=/mnt/gf_data/model5-pytorch-runtime-20261129
tape=/mnt/gf_data/model5-live-trace-20261129/trace-512-2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCHINDUCTOR_COMPILE_THREADS=2
export TORCHINDUCTOR_CACHE_DIR="$run/repeat-cache/inductor"
export TRITON_CACHE_DIR="$run/repeat-cache/triton"
GF_RUNTIME_EXPERIMENT=default "$run/runtime/bin/python" -E "$run/replay.py" \
  "$tape" "$run/repeat-default" --reps 3 --check-parity "$run/reference.npz"
GF_RUNTIME_EXPERIMENT=graph "$run/runtime/bin/python" -E "$run/replay.py" \
  "$tape" "$run/repeat-pressure-graph" --pressure
"$run/runtime/bin/python" -E "$run/run_live.py" baseline 512 10 --runtime-mode graph
"$run/runtime/bin/python" -E "$run/run_live.py" trace 512 10 --runtime-mode graph --no-tape
```

[全固定・収集試行JSON](/mnt/gf_data/model5-pytorch-runtime-20261129/results.json) ·
[隔離切替](/mnt/gf_data/model5-pytorch-runtime-20261129/runtime_controls.py) ·
[テンソル経路の試験コード](/mnt/gf_data/model5-pytorch-runtime-20261129/runtime_variants.py) ·
[試行ドライバー](/mnt/gf_data/model5-pytorch-runtime-20261129/sweep.sh) ·
[成果物照合](/mnt/gf_data/model5-pytorch-runtime-20261129/check_results.py)
