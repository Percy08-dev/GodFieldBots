# W8の複数モデル推論で増える処理

同じ2,681判断の固定再生で、2版はバッチが細かくなり、Eager実行と転送・同期の回数が増えた。
1グループあたりのGPUカーネル時間は約0.24 msで揃った。固定再生で検証した範囲では、
版を切り替える処理そのものより、実行グループの増加で差を説明しやすい。
公開W8の実装・既定設定への変更はない。
[既存の比較](hpo-selfplay-checkpoint-replay.md) · [今回の計測原本](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/)

固定再生と正式収集の反復計時、CUDA発行の追加トレース、Graphの形状・物理寿命・採否は続報に記録した。 [公開W8の推論最適化の検証](hpo-w8-serving-optimization-results.md)

## 固定再生での再現性と切り分け

RTX 5070 Ti、Torch 2.14.1+cu132、同じW8重み、同じ2,681判断と41の投入波、最大幅32、
形成待ち1 ms。Native拡張は元の比較と同じSHA-256 `78996f82…`。新しい計時は全条件を同じ
プロセス内で各6回測り、順を回ごとに入れ替えた。計時にはProfilerを使わなかった。
全条件で抽選と次のRNGが一致し、旧log probabilityとvalueは既定許容差内だった。

| 条件 | 判断/秒の中央値［最小–最大］ | Nativeバッチ | 最大幅／期限 | Eagerグループ |
| --- | ---: | ---: | ---: | ---: |
| 既存・1版 | 3,088［3,042–3,102］ | 109 | 70／39 | 280 |
| 既存・2版 | 2,980［2,920–3,013］ | 126 | 59／67 | 299 |
| 再測定・1版 | 3,023［2,839–3,123］ | 109 | 70／39 | 280 |
| 再測定・2版 | 2,882［2,649–2,993］ | 126 | 59／67 | 299 |
| 再測定・3版 | 2,733［2,683–2,776］ | 150 | 51／99 | 331 |

既存の3組は2版が2.0–5.9%遅く、中央値の差は3.5%。新しい6組は2版の所要時間が5組で
3.9–9.6%長く、残る1組は0.12%短かった。新しい反復の範囲は重なり、3.5%は実行条件に依存する。
2版の126バッチをあらかじめ固定し、各バッチを同じ版・順で1組ずつ渡した診断も行った。
形成待ちは0 ms。共有FIFOから版別キューへ変更した同一バッチ・同一モデル比較で、対応組の
所要時間差は中央値+0.04%、範囲−1.64～+17.00%。キュー管理だけで一貫した差は見えなかった。
この診断では複数の版が同時に満バッチを待つ状態を作っていない。
[反復値、分布、版別内訳](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/fixed-replay/summary.jsonl)

### 分割とパディング

Nativeは重み版と試合の所有を守ってキューを分け、スコアラーは取り出した1バッチ内で版、
候補枠、イベント枠などを揃える。2版の要求数は1,395／1,286、3版は938／886／857。
主形状B32/C64/E16に属する有効要求は全条件で2,309。該当するEager実行回数は109／126／150。
同じ要求でも版別キューでは同じ版の要求を待つため端数のNativeバッチが増え、そこから形状を
分けたEagerグループにもB32が適用される。Nativeの取り出し条件は最大幅か先頭の形成期限で、
この収集に専用の終了フラッシュはなかった。
[Nativeの取り出し条件](../../native/src/player_runtime/batch.rs:435) · [Eagerのグループ分け](../../src/gf_models/rust_player.py:908)

| 条件 | Native幅 ≤4／5–8／9–16／17–31／32 | Eager有効行 ≤4／5–8／9–16／17–31／32 | 処理した行枠 | 候補枠 | イベント枠 |
| --- | --- | --- | ---: | ---: | ---: |
| 1版 | 15／6／4／14／70 | 170／27／9／59／15 | 8,960 | 5,933,056 | 126,976 |
| 2版 | 21／12／14／20／59 | 182／30／16／57／14 | 9,568 | 5,931,008 | 135,168 |
| 3版 | 37／18／17／27／51 | 206／35／24／56／10 | 10,592 | 6,498,304 | 150,528 |

枠数は記録した形状の積の合計。FLOP数は未計測。2版の候補枠はほぼ同じで、行とイベント枠は
増えた。

### ホスト時間とデバイス時間

上段は追加計測6回の非プロファイル中央値。ホストのforwardはPyTorch呼び出し、CUDA発行と
同期D2Hを含む。下段は各条件で全2,681判断を別に記録したCUPTIトレース。カーネル時間は
デバイス上の区間の和集合。割当イベントと `aten::empty` はキャッシュを使う論理割当も含む。

| 指標 | 1版 | 2版 | 3版 |
| --- | ---: | ---: | ---: |
| Native受付、ホスト | 60.70 ms | 61.07 ms | 61.25 ms |
| Native取り出し、ホスト | 48.10 ms | 50.76 ms | 49.34 ms |
| Eager入力詰め、ホスト | 53.73 ms | 54.98 ms | 57.56 ms |
| H2D呼び出しを含むホスト時間 | 127.98 ms | 135.11 ms | 143.70 ms |
| forwardと同期D2H、ホスト | 481.51 ms | 507.75 ms | 547.93 ms |
| CPU抽選／返却オブジェクト生成 | 52.25／0.77 ms | 53.75／0.81 ms | 54.61／0.80 ms |
| カーネル回数／実GPU時間 | 42,558／68.05 ms | 44,564／71.28 ms | 48,761／78.96 ms |
| H2D回数／実GPU時間 | 840／48.83 ms | 897／49.48 ms | 993／55.69 ms |
| D2H回数／実GPU時間 | 280／0.206 ms | 299／0.221 ms | 331／0.233 ms |
| CUDA Stream同期回数 | 1,120 | 1,196 | 1,324 |
| GPU論理割当イベント／`cudaMalloc`観測数 | 31,097／0 | 32,550／0 | 35,626／0 |
| `aten::empty`のホストイベント回数／計時合計 | 13,125／67.95 ms | 13,488／73.15 ms | 14,238／77.76 ms |
| Native返却・受理、プロファイル時のホスト | 109回／25.44 ms | 126回／26.30 ms | 150回／30.18 ms |

版あたりの演算性能の推定には使わず、1 Eager実行あたりに換算すると、GPUカーネルは
0.243／0.238／0.239 ms、ホストforwardは1.720／1.698／1.655 ms。版・形状の分割で
発行回数は増加し、平均の1回あたり時間は増えていない。ビルドや重みの読込はこの計時区間外。
表の各区間には包含・重複があり、合計を全体時間に使わない。
[全要求のCUDAトレースと集計](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/fixed-replay/)

## 正式収集のホスト・GPUの並行性

既存の生データを収集区間で割ると、自己対戦Cと最終Fで全行動は1,145／1,158件/秒、完了試合は
43.4／44.1試合/秒。Fの現行モデルの推論は845判断/秒で、残る行動のうち95判断/秒を過去モデル、
219行動/秒を標準・Refreshが担当した。各構成の観測値であり、同じ対戦を投じた前後比較の役割は
固定再生が持つ。 [Cの集計](/mnt/gf_data/gfb-selfplay-formal-benchmark-w450uirg/verified-collections-and-metrics.json) ·
[最終Fの集計](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/final-intervals.json)

診断用の隔離ビルドで256試合×4更新、15,000採用判断。標準0.2、Refresh 0.2、self 0.45、gen-1 0.15、
G=2。u=1は現在版だけ、u=3は現在版とθ2。各収集の先頭8 Nativeバッチ後に採点136回を
CUDAだけでプロファイルした。両時刻を同じホストの単調時計に合わせたときの換算差は
137／287 ns。両窓はモデルの重み、試合展開、要求分布が異なる。試合速度の対照には使わない。

| CUDAプロファイル窓内の計時 | u=1、1版 | u=3、2版 |
| --- | ---: | ---: |
| 観測窓／CUDA活動の和集合 | 2,608／187 ms | 2,240／202 ms |
| CUDA無活動 | 2,422 ms | 2,038 ms |
| 無活動かつNativeのどれかに32行以上 | 1,670 ms | 1,772 ms |
| 無活動かつ全Nativeキューが空 | 136 ms | 3.9 ms |
| 無活動かつ版の一部だけ空 | 対象外 | 451 ms |
| 無活動かつ満バッチがあり、単一の採点担当が処理中 | 1,521 ms | 1,650 ms |
| 無活動かつ満バッチがあり、Python先行枠にバッチがある | 804 ms | 1,034 ms |
| 同条件のうち先行転送を登録した枠 | 617 ms | 645 ms |
| カーネルとH2Dの実重複 | 3.2 µs | 1.3 µs |

2版区間のGPU無活動時間の87%はNativeに満バッチがあった。その93%が採点担当のスコープと
重なる。CPU入力準備から1グループごとのCUDA発行・同期D2H・抽選を順に進める間に、次の
実行が待つ場面が多い。これらの観測区間は重複する。CUDA待ち、Python作業、PyTorch内部、
ホストのスケジューリングを採点スコープ内で完全には帰属できない。先行転送登録はDMA完了を
意味しない。H2Dと演算の重複を実測し、2つの演算ストリームやD2Hとの重複は観測0だった。
u=3では、現在版のカーネル実行中に過去版の要求を7件、過去版のカーネル実行中に現在版の要求を8件
受け付けた。過去版のカーネルと現在版のホスト側先行準備は計22.6 µs重なった。別版のNative返却と
カーネル区間の交差は0だった。
別の既存の1・2演算ストリーム対照も、速度の範囲が重なり、異なるストリームの実カーネル間
の重複は0だった。 [今回のタイムライン](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/online-summary.json) ·
[既存の1・2ストリーム対照](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/streams/report.json)

u=3全体で現在版は4,957要求、過去版は461。到着間隔の中央値／p95は現在0.137／3.61 ms、
過去0.551／42.89 ms。満／期限による取り出しは現在118／138回、過去0／65回。キュー待ちp95は
現在151–155 ms、過去115–117 ms。満バッチの存在と過去側の希薄な到着が同時に起きている。
固定投入で0.25、0.5、1、2 msを試しても、各版数のバッチ構成は同一。時間の差には投入を
同期させた再生の端数待ちが含まれるため、正式収集での配置変更には換算しない。

プロファイル外も含むu=3の256試合で、Nativeの受付からJoinの中央値は230 ms、自然終局から
記録受理は79 ms、最後の自然終局からsealまでは0.778秒。Writer受付待ちの合計は262件で
0.88 ms、事象ページのホスト往復は6,602件で平均3.11 ms。全キューが空の短い区間を、試合の
進行、候補生成、Journal、返答待ちに個別帰属するにはデータが足りない。GPUの満バッチ待ちの
大半をディスクロードや終局処理とする根拠は見えなかった。既存の最終Fのモデル公開は12更新
で16回、RAMからのみ、原本の公開処理時間の合計0.265秒。CPU全体は新しい診断キャンペーンで
平均1.26論理コア相当（16論理コア）。プロファイル窓のGPU時間は上表のとおりで、カーネル内
のSM稼働率やDRAM帯域、ホストスレッドの割当・ロック競合の寄与は未計測。
[正式収集・保存・監査の原本](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/formal/) ·
[Fのモデル公開記録](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/final-bench/02-F-metrics/)

## 改善余地と採否

異なる重み版を同じ通常のforwardへ混ぜる必要はない。削減余地が確認できたのは、各Eagerグループを
常にB32で埋める処理。固定2版再生で本番のEagerと既存`estimate_batch`を使って小さい行幅を
試した。Nativeの126バッチ・299グループ、各行の順序、候補枠とイベント枠は同じ。全2,681件の
log probability、value、抽選、次RNGが一致した。各条件6回でProfilerは無効。
現行のW8 EagerはGPUのforward前にすでに有効行へ切り詰める。今回縮小したのは入力バンクの物理幅で、
ホストでの詰め込みや転送・割当の負荷を減らす試験として扱う。
[有効行への切り詰め](../../src/gf_models/rust_player.py:143)

| 固定2版での診断 | 判断/秒の中央値［範囲］ | Bの全行枠 | 対照との差 |
| --- | ---: | ---: | ---: |
| 既存の幅32 | 2,756［2,552–2,879］ | 9,568 | 対照 |
| 幅未満で返ったNativeバッチのEagerグループだけ縮める | 2,912［2,840–2,966］ | 7,746 | +5.7% |
| 全Eagerグループを実行行数に合う2の累乗へ縮める | 3,178［3,064–3,240］ | 3,234 | +15.3% |

先行GPU入力を持たないグループから行幅を小さくする案は、形状プランと既存Torch資源見積もりを
足す範囲で比較できる。実機では候補が大きい形状、旧log probability・value・抽選・履歴、
ロールアウトとSource監査を含めて、同じ試合と判断数の前後比較が必要。すべてのグループへ
広げると先行配置済みバンクとの形状整合、メモリ枠と待機の検証も要る。上表の比率は固定再生の
速度差で、正式収集の期待改善率は未確定。2ストリームは実演算重複を確保する追加設計に対して
速度の裏付けが弱い。形成待ち変更やモデル固有の設定も今回の診断では採用しない。
[小さい行幅の結果と数値照合](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/width-probe/width-results.json)

独立Astraレビューは、固定再生の実行グループ数を主因とする判断を支持した。キュー管理の対照では
混雑中の版間公平性まで測れていない点、GPU無活動区間とホスト処理の共存だけで速度をどこまで
回復できるかは分からない点、行幅の差を正式収集へ外挿できない点をレビューで照合した。

## 再現と証跡

固定再生はリポジトリルート、Pinned Torch CUDA環境で実行する。既存Raw・Numeric・checkpointと
今回保存したNative拡張は元の比較のSHA-256に対応する。出力は新規ディレクトリに作る。

```bash
evidence=/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw
base=/mnt/gf_data/gfb-selfplay-A-before-isw78bxe
run=7e2ca178-8cdb-4ebe-a1d1-679f349322c3
out=$(mktemp -d /tmp/gfb-w8-repeat-XXXXXX)
py=configs/uv/model5-v7/.venv/bin/python
export PYTHONPATH="$evidence/replay-native:$PWD:$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
common=(--config "$base/config.toml"
  --numeric "$base/parents/$run/numeric/batch-000000"
  --originals "$base/originals/$run/collections/batch-000000/collection.sqlite3"
  --checkpoint "$base/parents/$run/artifacts/000000")
"$py" "$evidence/scripts/fixed.py" "${common[@]}" --trials 6 --profiles \
  --observed /mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/2-r2/native_batches.json \
  --output "$out/fixed"
"$py" "$evidence/scripts/summarize-fixed.py" "$out/fixed" --profiles > "$out/summary.jsonl"
"$py" "$evidence/scripts/width.py" "${common[@]}" --output "$out/width"
```

正式診断の再実行は、最終候補のコード目録 `2426f4dd…` に対応する隔離作業ツリーに
`diagnostic-overlay.patch` を適用し、保存した `run-online.sh` のビルド・設定生成・起動スクリプトを
使う。ログの `time.txt`、監督側の終了・Source証跡、最終DのOptuna receiptを保存した。別途の
全Journal再デコードは元のStorageBudgetの上限に達した。独立の封印Sourceと数値データの照合、
学習席ごとの判断数とヒューリスティックのReplay、最終Dの原本照合は4更新・15,000採用判断で完了。
[独立の封印Sourceと最終D照合](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/independent-custody-and-objective.json) ·
[全再デコードの上限記録](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/independent-objective-audit.json)

[計測ビルドと再現資料](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/) ·
[ダイジェスト一覧](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/measurement-SHA256SUMS)
