# Model5 W8 の PyTorch 実行監査

2026-11-29、RTX 5070 Ti 16,303 MiB、NVIDIA Windows driver 610.88、WSL2 Linux 6.18.58.1、
Ryzen 7 9800X3D の8コア16論理CPU。PyTorch `2.14.1+cu132`、CUDA 13.2、GIL有効のCPython 3.14。
Model5 `parallel-window-mlp` W8／G0、`batched-torch-parallel-window-v1`、Native幅32、
形成待ち1 ms、seed 17。実収集は Simulator `22053632b9c5f051a2c6c14408b15190d2e7a60d`、
起動スキーマv2、通常保存、HTTPログ `errors`。作業は監査文書と隔離診断に限定した。
診断用コピーと生データは `/mnt/gf_data/model5-pytorch-audit-20261129` に保存した。
[実収集設定](/mnt/gf_data/model5-pytorch-audit-20261129/trace-512-1/config.toml) ·
[診断用ソースの起点](/mnt/gf_data/model5-pytorch-audit-20261129/probe-source.txt) ·
[実機環境ログ](/mnt/gf_data/model5-live-trace-20261129/environment.log) ·
[現行モデルと実演算SVG](../models/mlp-v5-position-temporal.md)

## 公式資料の対応

APIの判断は2.14系のリファレンスとCUDA 13.2の公式ガイドを使用した。バージョン固定のないTuning
Guideと転送チュートリアルの表示は調査時点で `2.15.0+cu132` だったため、一般的な測定指針として参照した。
[Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) ·
[Pinned memoryと非同期転送チュートリアル](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) ·
[PyTorch 2.14 CUDA semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html) ·
[CUDA 13.2 Asynchronous Execution](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/02-basics/asynchronous-execution.html)

## 適用状況

| 項目 | 判定 | 実装・計測上の根拠 |
| --- | --- | --- |
| `eval`、autograd停止 | **適用済み** | 公開時に `network.eval()`。実際に採点するPythonスレッドの `torch.no_grad()` 内で `grad=False`、`training=False`、training状態の子モジュール0。実スレッドで取得。[公開](../../src/gf_models/shared_registry.py#L100) · [採点](../../src/gf_models/rust_player.py#L675) · [実スレッド](/mnt/gf_data/model5-pytorch-audit-20261129/trace-512-1/pytorch-audit/worker.json) |
| `torch.inference_mode` | **未適用** | 同じスレッドで `False`。PyTorchではスレッドローカルで、`no_grad` に加えてview追跡とバージョンカウンター更新を抑える。新規試行で置換速度とテンソル寿命の適合性を測っていない。[PyTorch 2.14 inference_mode](https://docs.pytorch.org/docs/2.14/generated/torch.autograd.grad_mode.inference_mode.html) |
| ATen intra-op、OpenMP、MKL | **適用済み** | 起動時に `torch.set_num_threads(1)`、実スレッドのintra-op／OpenMP最大／MKL最大はいずれも1。環境変数 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。ATenのparallel backendはOpenMP。[初期化](../../src/gf_models/torch_runtime.py#L60) · [PyTorch 2.14 スレッド環境変数](https://docs.pytorch.org/docs/2.14/threading_environment_variables.html) · [intra-op API](https://docs.pytorch.org/docs/2.14/generated/torch.set_num_threads.html) |
| ATen inter-op | 明示制限は**未適用**、負荷への寄与は**未確認** | 実効設定16。PyTorch inter-op並列タスクの発行や16スレッドが同時に実行可能だったことは確認していない。Eagerモデルとサービスの呼び出しは一つの採点スレッド。[PyTorch 2.14 inter-op API](https://docs.pytorch.org/docs/2.14/generated/torch.set_num_interop_threads.html) |
| CPU affinity、プロセス間競合 | affinityによる分離は**未適用**。負荷による競合は**確認済み**。Torch自身による過剰並列が主因かは**未確認** | 採点TIDと、実収集で起動したSimulatorの直接子256プロセスが全てCPU 0–15を共有。Simulatorは1プロセス当たり19–21スレッド。スレッド総数はrunnable数を表さない。下記の対照と `schedstat` で影響を測定。PyTorchのmultiprocessingガイドのCPU予算は参考にし、Rust SimulatorをPython multiprocessingのworker数として数えない。CUDA子プロセスのpoison-fork対策は**対象外**（Simulator子は別実行ファイルでCPUのみ稼働）。[PyTorch 2.14 Multiprocessing best practices](https://docs.pytorch.org/docs/2.14/notes/multiprocessing.html) |
| GPU同期とPythonの制御 | 同期削減は**一部適用済み**。転送はブロッキング実装 | グループのfloat／int／boolの3バンクを個別H2D、log-prob・probability・valueを連結してD2Hを1回、CPUで有限値確認・抽選。従来の512 CUPTIでH2D 2,631回、D2H 877回、`cudaStreamSynchronize` 3,508回（877組）。計測時の `CUDA_LAUNCH_BLOCKING` は未設定。通常のW8グループ採点に学習時のGPU有限値判定 `.item()` は入らず、抽選の `.item()` はCPU上。CPUスカラーのトレース件数からCUDA同期を推定しない。[H2D](../../src/gf_models/rust_player_batch.py#L132) · [採点ヘッド](../../src/gf_models/rust_player_batch.py#L298) · [D2H・抽選](../../src/gf_models/rust_player.py#L875) · [CUDA semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html) |
| ATen／Allocation／カーネル発行 | グループ化とバンクからのviewは**適用済み**。残存コストは**確認済み**。純ディスパッチ・割当ミス単独の費用は**未確認** | 旧CUPTIの排他的分類ではGPUアイドル中のATenホスト区間2.633秒、CUDA Launch API区間1.489秒。下記固定対照は別の計測で、CUDA APIを含むATen区間の和集合を算出する。ATenの `empty` 等の呼び出しとCUDA allocatorのドライバ呼び出し件数を区別する。[元トレースのホスト内訳](/mnt/gf_data/model5-group-settlement-20261129/host-detail.json) |
| CUDA Graph | W8の通常収集・学習では**未適用**。固定入力診断は**確認済み** | 実収集1,103組のGraph replayは0。明示Graph実装は別レシピと診断で使える。固定パック診断は162組中98組再生、Eager 5,579 → 混合6,932判断/秒、capture 10.17 ms、private pool 24 MiB。通常収集の速度根拠から除外する。既存の固定フレーム学習GraphはModel4向け。[CUDA Graph実装](../../src/gf_models/_rust_player_graph.py#L87) · [W8診断](model5-parallel-base.md#固定推論と依存構造) · [CUDA semantics](https://docs.pytorch.org/docs/2.14/notes/cuda.html) |
| `torch.compile`、形状、graph break／再コンパイル | W8のcompileは**未適用**、現行Eagerのbreak／再コンパイルは**対象外**、W8をcompileした場合は**未確認**。動的形状の区分は**適用済み** | 候補・イベントの枠サイズと物理行を区分けする。W8の通常Eagerはダミー行を外し、固定テープでは実行行が1–32、候補／イベント枠は19種類。実行されていないコンパイルのbreakを形状分割から推測しない。compileを検証する場合、同資料の `TORCH_LOGS=graph_breaks,recompiles,dynamic`、`TORCH_TRACE`、プロファイル中のcompile IDが診断手段。旧Model4のInductor試験は**不採用**。 [区分・実行](../../src/gf_models/rust_player.py#L423) · [試験用compile](../../src/gf_models/inference_experiment.py#L180) · [2.14 トラブルシューティング](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_troubleshooting.html) · [2.14 compileの性能診断](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html) |
| Pinned Memoryと非同期転送 | W8経路は**未適用**。従来のModel3/4実収集でH2D単独の置換は**不採用** | 通常経路のNumPyバンクはpageableで `non_blocking=False`。CUDAドライバ側で別のステージ領域が使われる場合と、アプリケーションのpinned入力を区別する。CPUによるD2H結果の読み出しとバッファ再使用には完了依存がある。[Packingと転送](../../src/gf_models/rust_player_batch.py#L132) · [CUDA 13.2 Asynchronous Execution](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/02-basics/asynchronous-execution.html) |
| Profiler負荷 | 通常の性能計測と診断の分離は**適用済み**、負荷は**確認済み** | 旧512のホストトレース470.2判断/秒・1,071組に対しCUPTI付き429.1判断/秒・877組。計測が要求到着とグループ分布にも影響した。今回は固定分布の採点でCUPTIを別試行とし、shape記録とメモリ追跡は無効にした。[旧トレース](model5-live-collection-bottleneck.md) · [PyTorch 2.14 Profiler](https://docs.pytorch.org/docs/2.14/profiler.html) |

### 既存の不採用理由との照合

- 旧Model4の `torch.compile` 全体捕捉はEvent GRUで停止した。分割を許した
  `reduce-overhead` は初回約11.5秒、warm 4.28 ms（Eager 4.26 ms）、予約メモリ100 MiB増。
  W8は構造と実行形状が異なる。今回観測した発行負荷はW8のcompile有効性の実測を代替しない。
  [旧CUDA推論検証](../superpowers/plans/2026-11-21-rust-cuda-inference-performance.md#L45)
- Model4のpageable非同期・直接pinnedは、累積H2Dが3.27 → 2.71／2.27秒、直接pinnedの
  Packingは0.54 → 1.17秒。256試合の収集は同期55.84秒、pageable非同期56.52秒、pinned
  非同期56.24秒（各1回）。別streamのPoCも1 compute streamに対する追加効果0.5%未満で
  予約が増えた。今回も転送の外側でホストコストが増えており、転送単独の改善が全体効果になる根拠は得られていない。
  [旧転送・複数stream試験](../superpowers/plans/2026-11-21-rust-cuda-inference-performance.md#L224)
- 退役したModel5 Bの学習診断では、Pinned事前構築14.387秒、同じEager prefixで現行packing
  14.435秒（各3回、範囲重複）。GPU常駐による転送減にも準備・Gather・予約増が伴った。
  先行Packingは別のW8実収集実験で512試合の中央値502.5 → 495.4判断/秒。同じビルド内で比較した。
  [退役構成の入力試験](model5-simplified-temporal-trunks.md#L77) · [先行Packing試験](model5-inference-group-settlement.md)

## Simulator負荷を切り分けた固定再生

既存512試合のホストトレースから、観測、候補、履歴受理順、初期重み、物理グループの形状と順序を固定。
各条件で8,225判断、1,071組。すべての試行で先に同じ入力をwarmupした。
CPU負荷ありでは、公式Simulatorを別プロセスとして256個起動し、元のHTTP予定に沿いループバックで
512試合の10,469行動、56,324要求を再生した。通常のSimulator保存とエラーログを使う。
負荷側はBotの候補生成・推論・Source処理を実行せず、要求送信クライアントのCPU負荷は含む。
1回に使うGPU推論は1プロセス。最初の要求から約2.5秒後に固定再生を始め、負荷側の終了前に全採点が完了した。
各負荷試行で512試合が全て自然終了し、Simulator 256プロセスの正常終了を照合した。
要求送信時刻のずれはp95 1.81 ms前後。無負荷と負荷ありの試行順は
`off1, on1, on2, off2, off3, on3`。CUPTI試行はその後に各1回取得した。
[入力とG0重みの照合](/mnt/gf_data/model5-pytorch-audit-20261129/quiet-2/fixed.json) ·
[512試合のHTTP負荷記録](/mnt/gf_data/model5-pytorch-audit-20261129/pressure-2/load-result.json) ·
[全8試行集計](/mnt/gf_data/model5-pytorch-audit-20261129/audit-results.json)

### CUPTIなしの対照

以下は各3回の中央値［最小–最大］。CPU実行は採点スレッドの `thread_time_ns`、runnable待ちはLinuxの
`/proc/thread-self/schedstat` のrun-delay増分。採点グループはPacking、H2D、Forward＋D2H、CPU抽選を
含む。Forward＋D2Hはその内側の区間。このWSLではスケジューラー統計のsysctlが公開されておらず、
実際に増加したスレッド別カウンターを集計した。壁時計とCPU・待ちカウンターは別々に読み、
固定再生で差し引き後の1 ms未満の残差は区分外とした。

| 指標 | Simulator負荷なし | Simulator負荷あり |
| --- | ---: | ---: |
| 固定再生全体・秒 | 2.838［2.817–2.902］ | 3.543［3.473–3.564］ |
| 固定再生・判断/秒 | 2,898［2,834–2,920］ | 2,322［2,308–2,368］ |
| 採点グループの合計壁時計・秒 | 2.745［2.725–2.803］ | 3.425［3.362–3.444］ |
| 採点スレッドのCPU実行・秒 | 2.740［2.720–2.799］ | 3.418［3.352–3.435］ |
| 採点スレッドのrunnable待ち・ms | 4.91［3.93–5.97］ | 7.87［7.32–10.25］ |
| Forward＋D2Hの壁時計・秒 | 1.815［1.793–1.855］ | 2.311［2.278–2.321］ |
| Forward＋D2HのCPU実行・秒 | 1.811［1.788–1.852］ | 2.304［2.268–2.314］ |
| 全16論理CPUの稼働率 | 7.6%［7.2–8.4］ | 22.4%［22.4–24.4］ |

同じ仕事の処理率は19.9%低下し、壁時計は24.8%増えた。採点スレッドのCPU実行が0.678秒増え、
runnable待ちの増加は約3 msだった。採点スレッドがCPUに乗っている間にかかった時間が差の大半を占める。
同居負荷でどの程度が周波数、SMT、キャッシュ／メモリ、ドライバ側に由来したかは分離できていない。

### CUPTIで見た同じ採点分布

各条件1回。ATenとCUDA APIは採点スレッドのホスト壁時計で、同分類内の重複を和集合で除いた。
ATenとCUDA APIの分類間には包含があるため加算できない。CUDA活動は捕捉したカーネルと
メモリ操作のGPU時刻の和集合で、デバイス全体の使用率を表す値からは区別する。

| 指標 | Simulator負荷なし | Simulator負荷あり |
| --- | ---: | ---: |
| 固定再生全体・秒 | 3.955 | 5.103 |
| ATenホスト区間・秒 | 2.754 | 3.578 |
| CUDA Launch APIホスト区間・秒 | 0.877 | 1.142 |
| CUDA同期APIホスト区間・秒 | 0.134 | 0.165 |
| CUDA活動の和集合・秒 | 0.387 | 0.416 |
| うちGPUカーネル区間・秒 | 0.238 | 0.240 |
| ATenイベント数／うちempty・resize等 | 1,194,390／130,368 | 1,194,390／130,368 |
| CUDA Launch API数／GPUカーネル数 | 150,183／150,183 | 150,183／150,183 |
| H2D／D2H／D2D回数 | 3,213／1,071／11,515 | 3,213／1,071／11,515 |
| 採点内の `cudaStreamSynchronize` | 4,284 | 4,284 |

H2Dは3,673,925,184 B、D2Hは12,077,700 Bで両条件一致。コピーとカーネルは同一CUDA stream。
暖機後のこの窓でCUDAの `cudaMalloc`／`cudaFree` API呼び出しは捕捉されなかった。ATenのテンソル生成、
キャッシュアロケータ内部処理、CUDA発行等の個別費用はこの測定から決められない。
Simulator負荷でATenとCUDA Launch APIの時間がそれぞれ約30%増え、GPUカーネル区間は約1%増にとどまった。
CUPTI付きの壁時計は無プロファイル中央値より39%／44%増えた。詳細計時の比較は計測付き同士に限定した。
[負荷なし生トレース](/mnt/gf_data/model5-pytorch-audit-20261129/quiet-cupti/gpu.trace.json) ·
[負荷あり生トレース](/mnt/gf_data/model5-pytorch-audit-20261129/pressure-cupti/gpu.trace.json)

## 正規収集と約6倍差の説明範囲

以前の同じテープでは、固定再生3,054判断/秒、元のホストトレース付き実収集470.2判断/秒で約6.5倍。
元のプロファイルなし実収集の中央値488.1判断/秒を使うと約6.3倍。同じ1,071組でForward＋D2Hの
ホスト計時は固定1.782秒、実収集5.907秒だった。固定再生にはRust候補生成、キュー・PyO3輸送、
Nativeの結果受理と返却、実際のAct／Journal・Source処理、推論のデバイス容量holdが含まれない。
保存やSourceのE2E時間と、推論のGPU待機を別に扱う。
[元の比較と経路差](model5-inference-service-hypotheses.md#固定再生との比較と計測負荷)

今回の実収集診断でも512試合、8,225判断、1,103組を取得し、PPO更新・公開・Source監査は成功。
先頭から最終採点グループまでの全16論理CPUの稼働率は59.5%
（コア別55.5–62.8%、約50 ms刻みの境界サンプル）だった。採点グループ内の累計は壁時計8.377秒、
CPU実行6.900秒、runnable待ち0.328秒（壁時計の3.9%）。Forward＋D2Hは5.975秒のうち
CPU実行4.934秒、runnable待ち0.233秒。初回16組を除く場合は、採点グループの壁時計7.452秒、
CPU実行6.089秒、runnable待ち0.321秒。PyO3がNativeキュー待機の周辺でGILを解放することは
コードで確認した。解放後の復帰区間や残りのオフCPU時間には複数の待ちが入り得る。
PythonのGIL単独の待ち、inter-opの寄与、CPU affinityを分割した場合の改善量は**未確認**。
[実収集診断のサマリー](/mnt/gf_data/model5-pytorch-audit-20261129/trace-512-1/summary.json) ·
[Source監査](/mnt/gf_data/model5-pytorch-audit-20261129/trace-512-1/verify.json) ·
[CPUコア別サンプル](/mnt/gf_data/model5-pytorch-audit-20261129/trace-512-1/cpu-cores.jsonl) ·
[PyO3の待機と結果搬送](../../native/src/player_runtime/batch.rs#L873)

Simulator側のHTTP負荷が同じ採点を遅くすることは再現した。対照のCPU稼働率22.4%と実収集の59.5%には差があり、
この20%低下を実収集全体の寄与率に換算することはできない。実収集の採点内で確認したrunnable待ちの規模と、
固定再生で確認したATen・CUDA発行の増加を合わせると、OSの実行待ちだけで差を説明する根拠はない。
従来の実収集トレースではGPUアイドル時にも待ちキューに要求があり、CUDA活動は捕捉窓12.086秒のうち0.413秒。
グループ処理、Native/Pythonの受け渡し、CPUで稼働中の仕事と未分類の待機が残る。
[GPUアイドル区間の旧分類](model5-inference-service-hypotheses.md)

## 再現

既存の入力テープ、公式Simulator、GPUの利用調整が済んだ同じ隔離環境で実行する。
出力ディレクトリ名は新しいものを使う。プロファイルは `--profile` を付け、通常の反復から外す。
負荷対照は `--pressure` で起動する。

```sh
audit_dir=/mnt/gf_data/model5-pytorch-audit-20261129
tape=/mnt/gf_data/model5-live-trace-20261129/trace-512-2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$audit_dir/runtime/bin/python" -E "$audit_dir/replay.py" "$tape" "$audit_dir/repeat-off"
"$audit_dir/runtime/bin/python" -E "$audit_dir/replay.py" "$tape" "$audit_dir/repeat-on" --pressure
"$audit_dir/runtime/bin/python" -E "$audit_dir/run_live.py" trace 512 2 --profile-groups -1 --no-tape
```

[固定再生ドライバ](/mnt/gf_data/model5-pytorch-audit-20261129/replay.py) ·
[Simulator負荷ドライバ](/mnt/gf_data/model5-pytorch-audit-20261129/load.py) ·
[実スレッドの測定用プローブ](/mnt/gf_data/model5-pytorch-audit-20261129/bots/src/gf_simulator_client/torch_audit_probe.py) ·
[集計スクリプト](/mnt/gf_data/model5-pytorch-audit-20261129/analyze_audit.py)
