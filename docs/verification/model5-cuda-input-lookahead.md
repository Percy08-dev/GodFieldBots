# Model5 CUDA 入力先行配置の検証

[設計と判断](../adr/0092-model5-cuda-input-lookahead.md) · [以前の CPU 引き渡し](full-batch-inference-prefetch.md) · [カード特徴のGPU融合と512試合の比較](model5-card-feature-fusion.md)

## 実機での入力準備

RTX 5070 Ti、WSL2、Python 3.14.10、PyTorch 2.14.1+cu132、単一共有 TestServer 1ワーカー。Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、Model5 W8/G0、seed 17、同時256試合、Native 幅32、形成待ち1 ms。Native wheel は [ADR0091 の計測](full-batch-inference-prefetch.md) と同じ SHA-256 `6917cc6d5d33a355099877a115b79d882a368c7fc6961f68beac8c485b1b0461`。H2D の実装は CPU 側の既存スレッドと PyTorch の CUDA API を使う。

最初に CUDA 追加入力バンクだけを有効にした採取試行では、3,938判断、424 Native バッチを処理した。37件の満バッチの先頭実行グループを GPU へ先行配置した。全37件で採点開始時点にイベントが完了し、**22件は前の Native バッチの結果返却が始まる時点ですでに完了**していた。この採取試行は最終型検査の2箇所の修正前の Python スナップショットで実行した。有効経路の転送動作は同じである。全256試合が自然終了し、既存 Source 監査を通過した。[イベント照合結果](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/transfer-mechanism-256.json) · [Source 監査](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/trace-transfer/runs/live-1-baseline-256-1/verify.json)

別の CUPTI 試行では、先頭60 Native バッチの診断区間に pinned H2D が専用ストリーム13で132回、CUDA カーネルが演算ストリーム7で37,019回あった。132回中6回で H2D と演算カーネルの区間が交差し、交差の合計は7.615 µs。この診断区間では転送と GPU カーネルの実デバイス上の重なりを確認できた。CUPTI の有効な計時を通常速度へ混ぜない。[実機 CUPTI trace](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/profile-transfer/runs/live-1-baseline-256-1/gpu-stage-profile.json) · [プロファイル試行の完了照合](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/profile-mechanism-256.json)

バンクの元の dtype と C/E 枠を保ち、B32/C64/E16 の場合、1組771,520 Bを2組確保した。GPU と pinned CPU はそれぞれ1,543,040 B（約1.47 MiB）を収集中確保する。1組は採点中、もう1組は先行用。より大きな形状や既存のスカラー経路は通常の転送を使う。実機の焦点試験では、3バンクの内容を通常の同期転送と完全一致で照合した。

## 前の Rust 返却と次の採点

最終コードの別の CUPTI 付き256試合では、3,938判断、388 Native バッチを処理し、46件の CUDA 先行グループがすべて採点の入口で準備完了していた。**29件では次の `evaluate_sequence` を呼んだ時点で前の Rust `submit_rows` がまだ完了していなかった。** 別試合の条件と容量を満たす場合のホスト側の重複を示す。すべて自然終了し Source 監査に通過した。[返却・採点の照合](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/reply-mechanism-256.json)

計時フックは完了イベントに加え、`evaluate_sequence` の入口と `submit_rows` の入口・出口を同じホスト時計で記録した。29件すべてで両ホスト区間が交差した。先頭60バッチの CUPTI 診断をホスト時刻に合わせ、CUDA launch の correlation ID で次のバッチのカーネルを結び付けると、**1バッチで後続の実カーネルと前バッチの Rust 返却が重なった**。73のカーネル区間で交差し、合計は約116.7 µs。通常の Native の受理マスクは採点側で適用してから次の Rust 返却を送る。返却関数単体の p95 は診断試行で H2D のみ0.278 ms、返却重複0.370 ms。グループ数も変動しているため、差の原因の分離や退役単独の時間比較は行っていない。[CUDA とホストの照合](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/reply-cuda-detail.json) · [計時集計コード](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/analyze_cuda_stage_trace.py)

## 通常の256試合の速度比較

同じ Python ソースと Native wheel を使用。A→B→C、C→B→A、B→A→C の順で各3回を計測した。全9試行で先頭重み、試合・席・抽選シード、3,938判断、5,088受理行動、256自然終了、Adam 168ステップ、PPO 1更新、公開、標準 Source 監査の一致を確認した。

| 指標 | A CPU 先行引き渡し | B CUDA H2D 先行 | C H2D 先行＋返却と採点の重複 |
| --- | ---: | ---: | ---: |
| 判断/秒、中央値［範囲］ | 445.9［436.4–477.8］ | 469.3［408.3–481.9］ | 451.5［431.6–475.6］ |
| 収集秒、中央値 | 8.832 | 8.391 | 8.722 |
| 収集開始〜公開秒、中央値 | 21.069 | 21.273 | 21.323 |
| 推論中の PyTorch alloc／reserved peak、中央値 | 83.7／132 MiB | 86.2／134 MiB | 85.9／134 MiB |
| GPU 入力先行件数、範囲 | 0 | 31–36 | 37–41 |

三条件で判断/秒の試行範囲は重なる。この計測では安定した高速化を確認できなかった。元の退役レポートでは全C試行で Python サービススレッド3本（取得、採点、返却）、全A・B試行で2本（取得、採点）を確認した。容量と履歴が許す条件で、入力を実 GPU メモリで待機させ、前の Rust 返却中に次の GPU 採点を実行できるという動作を確認した。[全9試行の照合結果](/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS/matched-256.json)

独立の設計、実装適合性、正当性レビューを完了した。変更に関連する Python の回帰試験135件が合格、77件はスキップ。実 CUDA で別に実行した2件が合格した。実際の Model5 の log-prob、value、抽選と次 RNG、受理マスクによる履歴更新を同期転送と照合した。Ruff と変更6モジュールの mypy が合格した。

## 全256試合の CUDA 無活動時間の比較

同じ A・B・C を CUDA アクティビティだけを有効にした PyTorch CUPTI プロファイラーで実行した。計測の始点と終点は、この収集プロセスで最初と最後に記録した CUDA カーネルまたはメモリ操作。3,938判断を採点した時点で採取を止め、PPO 更新を計測窓から外した。カーネル・コピー・メモリ初期化の区間をストリーム横断で合算し、重なる部分は一度だけ数えた。無活動時間は計測窓からこの和集合を引いた値であり、演算の空きにコピーが流れている時間も含む指標（カーネルなし）とは区別する。収集の CUDA コンテキストの指標として解釈する。[PyTorch 2.14 のプロファイラー](https://docs.pytorch.org/docs/2.14/profiler.html)

同じ RTX 5070 Ti、単一共有 TestServer で A→B→C、C→B→A の順に各2回を採取した。6件とも同一の G0、試合計画、Python/Native ソースで、3,938判断を処理した。全件自然終了と Source 監査を確認した。

| 条件 | CUDA 無活動 1回目／2回目 | 無活動の平均 | 無活動率の平均 | CUDA 活動の平均 |
| --- | ---: | ---: | ---: | ---: |
| A CPU 先行引き渡し | 5.281／5.094秒 | 5.187秒 | 95.51% | 0.244秒 |
| B CUDA H2D 先行 | 5.115／5.286秒 | 5.201秒 | 95.57% | 0.241秒 |
| C H2D 先行＋返却と採点の重複 | 5.233／5.032秒 | 5.132秒 | 95.62% | 0.235秒 |

C の絶対無活動時間は A より48 ms、62 ms短く、平均で55 ms短かった。無活動率はほぼ同じであり、大きな無活動時間の削減は確認できなかった。B の秒数の差は組によって逆転した。同じ判断数でも実行グループ構成は動的に変化するため、各操作への原因の割り当てには使わない。[6試行のCUDA集計](/mnt/gf_data/gfb-cuda-idle-256-FxdYX3/cuda-idle-comparison.json) · [採取フック](/mnt/gf_data/gfb-cuda-idle-256-FxdYX3/sitecustomize.py) · [集計コード](/mnt/gf_data/gfb-cuda-idle-256-FxdYX3/analyze.py)

## CUDA 無活動中に未送信の要求があった時間

A（CPU 側への先行引き渡し）と C（GPU 先行転送＋返却並行）を、キュー状態だけを追加記録する隔離 Native wheel で各1回採取した。キューの記録は Rust の `queue` に残る未取り出し行の件数。取り出し済みで結果を待つ `pending` の件数とは別である。CUPTI と同じプロセスの2つの時刻マーカーを使って Rust／Python の単調時計に合わせた。PyO3 が Python にバッチを返した時刻、CUDA API の correlation ID、実際の最初の H2D の開始を対応させた。A は317、C は326 Native バッチのすべてで対応を確認し、記録欠落は0。各3,938判断、全256試合の自然終了と Source 監査を確認した。

| 測定区間 | A CPU 先行のみ | C 現行 |
| --- | ---: | ---: |
| CUDA 計測窓 | 5.634秒 | 5.369秒 |
| CUDA 無活動 | 5.398秒 | 5.143秒 |
| Rust FIFO に未取り出し行が1件以上あった総時間 | 4.490秒 | 4.224秒 |
| CUDA 無活動中に Rust FIFO に1件以上あった時間 | 4.276秒 | 4.024秒 |
| CUDA 無活動中に Rust FIFO に32件以上あった時間 | 2.592秒 | 2.219秒 |
| CUDA 無活動中に Rust FIFO に32件以上、または先頭の形成期限に達した行があった時間 | 4.036秒 | 3.770秒 |
| CUDA 無活動中に Python に届いて最初の H2D が始まっていないバッチがあった時間 | 2.115秒 | 0.551秒 |
| CUDA 無活動中に上の Rust FIFO または Python の未転送があった時間（和集合） | 4.373秒 | 4.119秒 |

C の CUDA 無活動5.143秒のうち4.024秒（78.2%）は、Rust FIFO に未取り出し行があった。2.219秒（43.1%）は、その時点で満バッチ1つ分以上が揃っていた。先行取得枠の有無や CPU 側のどの処理が送信を止めたかを、この交差だけで特定することはできない。形成期限の行は通常形成の時計上の区分で、実行スレッドが忙しいときに幅未満で先行可能という意味ではない。Python 側と Rust 側の区間は重なるため、個別の秒数を加算しない。各1回の診断計時であり、上の無活動率比較とは別の計測である。[キューとCUDAの集計](/mnt/gf_data/gfb-cuda-queue-256-yJcKZH/cuda-queue-comparison.json) · [採取フック](/mnt/gf_data/gfb-cuda-queue-256-yJcKZH/sitecustomize.py) · [集計コード](/mnt/gf_data/gfb-cuda-queue-256-yJcKZH/analyze_queue.py)

### 満バッチを取り出せない理由の照合

現行 C の256試合を2回、同じ隔離 Native wheel で追加採取した。CUDA と Rust の時刻に、Python の先行枠を公開・消費した時刻、取得関数の入口・出口、採点担当の処理区間を合わせた。各回3,938判断、全256試合の自然終了、PPO 1更新・公開・Source 監査を確認した。両試行で重み、試合計画、producer が一致し、全先行転送52件・55件をそれぞれ3本の pinned H2D と対応付けた。

| CUDA 無活動かつ Rust FIFO に32行以上あったとき | 1回目 | 2回目 |
| --- | ---: | ---: |
| 該当する総時間 | 2.262秒 | 2.159秒 |
| Python の1つの先行枠が使用中 | 2.068秒（91.4%） | 1.923秒（89.0%） |
| うち満バッチが枠にあり、先頭実行グループの H2D 完了 | 1.086秒 | 0.762秒 |
| うち満バッチが枠にあり、GPU への先行転送なし | 0.272秒 | 0.707秒 |
| うち退役チケットで枠が使用中 | 0.710秒 | 0.454秒 |
| 枠が空いていて、取得関数の入口から Rust の取り出しまで | 4.9 ms | 13.0 ms |

主因は、**先行枠が埋まっている間、取得スレッドが次の Rust 呼び出しに入れない**ことだった。枠が使用中だった時間の96.5%／96.8%で、採点担当は前の Native バッチの `evaluate_sequence` からまだ戻っていなかった。Rust に32行が揃っていても、採点担当が先行枠を消費するまで取得スレッドは条件変数で待つ。GPU 入力が転送済みでも、早期に次へ進むチェックは、前バッチの全実行グループ、D2H、CPU 抽選が済んだ後にのみ行う。この計測区間で枠にあった推論バッチはすべて32行だった。[取得スレッドの待機条件](../../src/gf_simulator_client/rust_player.py#L53) · [採点後の早期取得](../../src/gf_simulator_client/rust_player.py#L374)

退役チケットは Rust で次の推論より優先され、Python では推論バッチと同じ枠を使う。計測された0.710秒／0.454秒は、そのチケットが採点担当に引き取られるまで枠を占有した時間。枠の使用中に実際に `retire_sequence_game` または ACK を実行した区間は約1–2 msだった。転送済みの入力が枠で待った区間では、前バッチのグループ採点のうち Packing・入力待ち・抽選を除いた部分が0.920秒／0.554秒を占め、Rust 返却スレッドの区間との重なりは0／0.4 msだった。このグループ採点区間は CUDA 発行と D2H を含むホストの範囲であり、内部のホスト実行とスケジューリング待ちの分離までは扱わない。[Rust の退役優先](../../native/src/player_runtime/batch.rs#L392) · [1回目の内訳](/mnt/gf_data/gfb-fifo-cause-256-XLGIPu/repetition-1.json) · [2回目の内訳](/mnt/gf_data/gfb-fifo-cause-256-XLGIPu/repetition-2.json) · [採取フック](/mnt/gf_data/gfb-fifo-cause-256-XLGIPu/sitecustomize.py) · [集計コード](/mnt/gf_data/gfb-fifo-cause-256-XLGIPu/analyze_cause.py)

## 通常の256試合での2演算ストリーム比較

Model5 W8/G0、seed 17、Native 幅32・形成待ち1 ms、Bot Tokio 16、同時256試合、単一共有 TestServer 1ワーカーで実施。同じ PyTorch 2.14.1+cu132、RTX 5070 Ti、Simulator `2e8435e`、現行の Python ソースと Native wheel を使用する。隔離した supervised host のみ CUDA Graph 試作を起動し、実際の Rust FIFO、合法候補、抽選、受理、Source、PPO 1更新、保存・公開を通す。

- A は現行経路。試作フックによる差し替えを使わない。
- B は2組の独立した CUDA Graph バンクを用意し、両方の演算を1本のストリームに投入する。C は2組目だけ別の演算ストリームに投入する。B と C で、Graph 適用、GPU 準備、ペア選択、1 ms の待ち上限、Native の返却順を共通にする。既存の CPU 返却並行は、B と C で停止する。
- B と C で Graph を使うのは、選定済み G0 の `C64/E16` グループ。通常の小さいグループも同じ固定 B32 の有効行マスクで採点する。GPU 上に先行配置済みの別試合の満バッチがあれば、その先頭グループを追加で投入する。候補バッチは元の先行枠に置いたままにし、元の順で結果を Rust に返す。他の形状は Eager。2組の独立バンクは各27,316,544 B、合計約52.10 MiBを既存の作業領域に加えて会計した。全面的に別の CUDA 演算経路へ切り替える試作ではない。

固定資格では、実履歴付きの22要求で旧 Eager と照合し、log-prob の最大差0、投影差 `7.16e-7` 以下、value 差 `1.50e-7` 以下、抽選と次 RNG は完全一致した。同行の位置・同組の別参加者・単独の有効行・バンクを変えた16条件と、2バンクを同時に実行した場合に、Graph 内でビット一致を確認した。別の実対戦の資格試行では、27組を先行投入し、Graph を使った全3,351判断で同じ要求を旧 Eager でも採点した。log-prob、value、履歴投影は既定の `atol=rtol=1e-5` を満たし、抽選と次 RNG は全件一致した。全256試合が自然終了し、公開と Source 監査を通過した。[固定資格](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/qualification.json) · [実対戦の資格試行](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/proof/runs/live-1-baseline-256-1/live-graph-receipt.json)

照合用の重複採点を行わない別の実対戦 C でも10組をペア投入し、全256試合が自然終了した。CUPTI の採取区間は2,245判断。CUDA Graph ID が異なる2本のストリームに属するカーネルが交差し、交差区間の和集合は0.390 msだった。これは実際の対戦収集のデバイス上で起きた重複である。CUPTI 採取と数値資格の試行は通常速度の比較から外した。[物理的な演算重複](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/physical-overlap.json) · [CUPTI 生トレース](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/trace-dual/runs/live-1-baseline-256-1/live-graph-cuda.json)

通常計時は A→B→C、C→B→A の順で各2回。資格確認前に単独で採取した最初のAはこの表の対象外とした。同じ初期重み、試合・席・抽選シード、3,938判断、5,088受理行動、256自然終了、Adam 168ステップ、PPO 1更新、公開、Source 監査を全6試行で照合した。Graph ルートは全B・C試行で同じ3,351判断を処理した。

| 通常の256試合 | A 現行 | B Graph・1演算ストリーム | C Graph・2演算ストリーム |
| --- | ---: | ---: | ---: |
| 判断/秒、平均［最小–最大］ | 476.3［463.8–488.8］ | 477.7［471.0–484.4］ | 468.7［452.4–485.0］ |
| 収集秒、平均 | 8.274 | 8.246 | 8.412 |
| 収集開始〜公開秒、平均 | 21.328 | 21.181 | 21.490 |
| 推論中の PyTorch peak reserved、平均 | 124 MiB | 272 MiB | 292 MiB |
| Graph 構築秒、別計時 | — | 0.455–0.509 | 0.495–0.554 |
| 実際に2件をまとめて投入した組数 | — | 6–7 | 8–9 |

B と C が同じ Graph 処理でのストリーム数の比較。1組目は C が0.6判断/秒速く、2組目は18.5判断/秒遅かった。2026-11-30 JST のこの比較では、並列 GPU 演算を実行できたが、2ストリームでの高速化は確認できなかった。並列投入の対象は1枠の先行バッチのうち、1つの形状の先頭グループを使える場合に限る。2ストリームを全形状や複数の待機枠へ拡張した結果には換算できない。独立照合で試行順、重み、試合計画、Source、Graph ID とストリームの対応を確認した。[通常6試行の集計](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/matched-256.json) · [試作コード](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/pilot.py) · [採取フック](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/sitecustomize.py) · [集計コード](/mnt/gf_data/gfb-model5-live-graph-256-W31Grw/analyze.py)

## 再現手順

リポジトリルートから Bash で実行する。新規 venv に同じ Native wheel を入れ、共通ライブラリを既存の隔離ランタイムから読む。監督下の host だけに適用する起動フックは、A の CPU 先行引き渡し、B の H2D 先行、C の H2D 先行と CPU 返却重複を選択する。通常計時は CUPTI を使わない。

```bash
set -e
base=/mnt/gf_data/model5-single-testserver-20261129
wheel=/mnt/gf_data/gfb-full-batch-256-otJJSb/wheels
evidence=/mnt/gf_data/gfb-cuda-stage-256-Jm9gDS
scratch=$(mktemp -d /tmp/gfb-cuda-stage-XXXXXX)
live=$(mktemp -d /mnt/gf_data/gfb-cuda-stage-256-XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

"$base/runtime/bin/python" -E -B -m venv --without-pip "$scratch/runtime"
py="$scratch/runtime/bin/python"
cp "$evidence/sitecustomize.py" "$scratch/"
cp "$evidence/check_cuda_stage.py" "$evidence/summarize_live.py" "$live/"
printf '%s\n' "$scratch" "$PWD/src" "$PWD" "$base/runtime/lib/python3.14/site-packages" \
    > "$scratch/runtime/lib/python3.14/site-packages/gfb-cuda-stage.pth"
UV_CACHE_DIR="$scratch/uv-cache" uv pip install --no-deps --offline --python "$py" "$wheel"/*.whl
for mode in control transfer enabled trace-transfer profile-transfer profile-enabled; do
    mkdir -p "$live/$mode/runs"
    cp "$base/run_live.py" "$live/$mode/"
done

"$py" -E -B -m pytest -n 0 -q tests/test_rust_player_gpu_prefetch.py -k actual_cuda
for trial in control:1 transfer:1 enabled:1 enabled:2 transfer:2 control:2 transfer:3 control:3 enabled:3; do
    IFS=: read -r mode rep <<< "$trial"
    GFB_CUDA_STAGE_MODE="$mode" timeout -k 30s 360s \
        "$py" -E -B "$live/$mode/run_live.py" baseline 256 "$rep" --workers 1
    python3 -B "$live/check_cuda_stage.py" "$live" --mode "$mode" --repetition "$rep"
done
python3 -B "$live/check_cuda_stage.py" "$live" > "$live/matched-256.json"
```

診断は `GFB_CUDA_STAGE_MODE` に `trace-transfer`、`profile-transfer`、`profile-enabled` のいずれかを指定し、同名のディレクトリから `run_live.py baseline 256 1 --workers 1` を実行する。イベントは `check_cuda_stage.py --mode <診断名>`、デバイス時系列は `python3 -B "$evidence/analyze_cuda_stage_trace.py" "$live/profile-enabled/runs/live-1-baseline-256-1"` で集計できる。転送だけの CUPTI 試行の集計では `profile-enabled` を `profile-transfer` に置き換える。
