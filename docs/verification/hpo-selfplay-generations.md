# HPO6 自己対戦・世代モデルの検証

受け入れ済み。設計基点 `e39daee7ced7ba184756aa16cba296e6189f86d0`。
[設計と受け入れ条件](../superpowers/plans/2026-12-05-hpo-selfplay-generations.md)。

## 検証条件

変更前W8は公開HPO版6とその専用uv環境を、基点の独立チェックアウトから起動した。
Python 3.14.10、PyTorch 2.14.1+cu132、RTX 5070 Ti、ドライバ610.88、Simulator
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。公開wheelのSHA-256は
`05c8d37b99467a6808306f8e292037d37196d10bbb6e05d59ba5d1728cd92572`。
このwheelが記録するNativeソースの版と、Botsの比較基点は別々に識別する。

比較Aは利用者が選択したベンチ用判断予算1,024とし、256収集試合、学習seed 17、
初期・最終Dの各100評価seed×席交換2試合を含める。最終Dの終了監査・Optuna確定を含む。
専用チェックアウトの独立したPython環境が必要。隔離子の `-I` は `PYTHONPATH` を無視する。

| 測定 | 正式なゲーム数と採用判断数 | 壁時計 | 証拠 |
| --- | --- | --- | --- |
| 変更前の予備計測、評価並列枠16 | 学習256、初期評価200、最終評価200、採用1,024、PPO 1更新 | 96.42秒 | [実行設定とログ](/mnt/gf_data/gfb-selfplay-A-before-isw78bxe/)、[Optuna終了記録](/mnt/gf_data/gfb-selfplay-A-before-isw78bxe/parents/campaign/proposals/000000/tell.receipt.json) |

最初の基準試行は環境の分離不足でG0評価前に打ち切られた。比較対象から除外している。
[失敗した原本](/mnt/gf_data/hpo-selfplay-baseline-e39daee-a-20261205/A-before/)。
変更前1回の壁時計から性能差は判断できない。

比較Bの固定入力は、このA試行の原本にある2,681判断を使用した。独立した2版は
中央値2,980判断/秒、1版は3,088判断/秒。全判断で抽選結果と次の乱数状態が一致した。
同じ299グループによる1・2演算Stream比較では反復値の範囲が重なり、別に採った
トレースの測定区間で2本のStreamのカーネル重複は観測されなかった。
正確な反復値、測定区間と実行上の制約は[固定再生の報告](hpo-selfplay-checkpoint-replay.md)を参照。

## 評価worker 16・並列枠256の試行

公開W8から、評価のTokio worker 16と並列枠256を指定した比較A用の設定を作成した。
既存の100評価seedを各2席で実行するため、保存済み評価原本に記録された
同時試合上限は100。保存後監査は8ワーカーで両条件を照合した。
利用者の承認を受け、前回のticket
`ab6c48045c606eef90a135996492a902` を回収未確認として解放した。
同じ基点・wheel・Simulatorで1回実行し、256学習試合、1,024採用判断、PPO 1更新、
初期・最終Dの各200自然終了試合、両パネルの原本監査、Optuna `COMPLETE` まで確認した。

| 指標 | 並列枠16（評価上限16） | 並列枠256（評価上限100） |
| --- | ---: | ---: |
| 初期評価の子プロセス内の報告作成まで | 6.05秒 | 5.28秒 |
| 最終評価の子プロセス内の報告作成まで | 5.46秒 | 4.64秒 |
| 初期評価の保存後監査を含むreceiptの経過時間 | 13.90秒 | 12.84秒 |
| キャンペーン全体の壁時計 | 96.42秒 | 96.36秒 |

初期評価は両方5勝194敗1分。最終評価は同一seed・席の200試合すべてで
勝敗と判断数が一致した。上表は各条件1回の観測。
実際に重なった試合数のピークは計測していない。
[比較元](/mnt/gf_data/gfb-selfplay-A-before-isw78bxe/) ·
[試行設定・ログ・計時](/mnt/gf_data/gfb-w8-eval-16x256-23fqoz6u/trial/) ·
[終了記録](/mnt/gf_data/gfb-w8-eval-16x256-23fqoz6u/trial/parents/campaign/proposals/000000/tell.receipt.json)

### 比較Aの前後3組

W8でv2を省略し、評価worker 16・並列枠256、学習256試合・判断予算1,024を揃えた。
変更前は `e39daee`、変更後は目録 `80ca9a85…` の固定版。実行順は前→後、後→前、前→後。
全6試行でPPO 1更新、64 optimizer step、採用前の2,681判断、初期と最終各200自然終了試合、
正式Source確認とOptuna `COMPLETE` を確認した。最終Dの評価点はすべて `0.0275`。
最終パネルの200試合をseedと学習側の席で対応付け、結果と判断数が全試行で一致した。

| 指標 | 変更前の中央値［範囲］ | 変更後の中央値［範囲］ |
| --- | ---: | ---: |
| 開始から最終D・終了監査込みの壁時計 | 75.27秒［73.76–76.42］ | 72.74秒［71.84–72.81］ |
| 学習試合の収集 | 4.36秒［4.34–4.91］ | 4.29秒［4.26–4.35］ |
| PPO更新 | 3.71秒［3.53–3.72］ | 3.75秒［3.59–3.86］ |
| 初期評価と保存後監査 | 12.36秒［12.26–12.40］ | 12.05秒［11.65–12.66］ |

この3組ではキャンペーン全体に再現する退行は観測されなかった。壁時計の中央値は3.36%短い。
短い各工程の変動は表の範囲で扱う。実ロード元とSHA-256は原本に記録した。両条件で
Simulatorバイナリは `8ccf0d8d…`、実ロードしたNative拡張は変更前 `b6b0b4b2…`、変更後
`ba8d830d…`。保存先を分離し、Pythonは各版のチェックアウトを専用uv環境からロードした。
[照合結果](/mnt/gf_data/gfb-selfplay-formal-benchmark-n23s30yg/verified-paired-results.json) ·
[実行順、設定、実ロード元、原本](/mnt/gf_data/gfb-selfplay-formal-benchmark-n23s30yg/)

### 比較Aの試合間と評価後の区間

試合のタイムスタンプは、共通の単調時計を使う別計測で採った。変更前は `e39daee` に
タイムスタンプだけを追加して再ビルドし、変更後は最終候補に評価子の回収タイムスタンプを
加えた。公開wheelを用いた前後3組の集計は上表。区間計測の両方で256学習試合、1,024採用
判断、初期・最終D各200試合、終了監査、評価点`0.0275`を確認した。

| 区間 | 変更前の診断 | 変更後の診断 |
| --- | ---: | ---: |
| 試合受付から両席のJoinまで、256件の中央値 | 219.75 ms | 264.02 ms |
| 自然終局から正式な試合記録の受理まで、256件の中央値 | 71.51 ms | 71.22 ms |
| 最後の自然終局から収集全体のsealまで、1件 | 0.823秒 | 0.677秒 |
| 最後の試合記録受理からsealまで、1件 | 0.765秒 | 0.620秒 |
| 初期評価子の実回収から次の学習試合受付まで、1件 | 9.000秒 | 9.745秒 |

両条件で全256枠が先に受け付けられ、同じ収集内に試合記録受理後の新規受付は0件。最終D後の
次収集も対象外。複数収集のFでは、前収集の最後の試合記録受理から次収集の最初のJoinまでは
11区間で中央値26.82秒［16.69–35.80秒］で、PPO・公開・必要な世代評価を含む。
区間の差は独立した1組の観測値。並行区間を足してキャンペーン全体の時間にはしない。
[診断の前後と再現コード](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/a-intervals.json) ·
[連続収集の区間](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/cross-wave-intervals.json)

## 中核確認

- CUDA適格MLPの固定スロットA→B→A。実機で各回のGraph再生、CPU Eager参照との
  各判断照合、storageとGraphの同一性、初回capture 1回・in-place再割当2回、
  更新時に残るGraph容量と解放後の会計を確認した。
- コピー途中の故障を注入した実GPU試験では、もう一つの常駐版を保持したまま失敗領域を
  fence後に退役させ、最後の版を含むGPU会計が0になることを確認した。
  対象は `tests/test_rust_player_batch_inference.py::test_cuda_fixed_slot_replays_a_b_a_across_ppo_boundaries`
  と `::test_cuda_failed_slot_copy_keeps_other_slot_until_fenced_teardown`。
- 中間wheelのW8単独試行で4更新と251採用判断を記録した。編集中のPythonが
  実行時とcold監査で異なり、生成元照合が失敗したため、完走・資格の証拠には算入しない。
  [実行記録](/mnt/gf_data/gfb-selfplay-core-b4-2gjylzg8/)。
- 同試行で保存された4バッチを、無資格アーカイブのまま独立してデコードし、
  Journal・Replay・正式Sourceと各世代の試合配分を照合した。cold完了証跡と
  epochごとの実損失記録は欠けているため、正式スモークの完走には含めない。
  [相手別251判断の監査結果](/mnt/gf_data/gfb-selfplay-core-b4-2gjylzg8/independent-source-audit.json)
- G0の常駐評価で発見した訓練用ラベルと評価用ラベルの混同、および評価監督子の
  期限の引渡しを修正した。[2回目の失敗記録](/mnt/gf_data/gfb-selfplay-candidate2-w8-pair-vu5h4l0k/)
  に成功パネルはない。回収未確定のため、次の試行は既存の共有GPU受付で停止した。

### 学習親の終了後の最終D

回復の承認後、固定した統合wheelを使い、RTX 5070 TiでW8の4試合と
判断予算1のHPO6 v2試行を完了した。学習親のGPU回収receiptの約1.80秒後に
最終D評価のintentが記録され、評価2試合、保存済み原本監査、Optuna確定まで通過した。
更新1の常駐評価は作られず、通常の最終D receiptが最良点の一覧に一度だけ入った。
保存済み親の正式Sourceと最終Dの原本は別の読み直しでも照合した。
[設定と実行ログ](/mnt/gf_data/gfb-selfplay-cold-d-ram2-w8-pair-f6a5yks0/) ·
[最終Dの受理記録とBest index](/mnt/gf_data/gfb-selfplay-cold-d-ram2-w8-pair-f6a5yks0/trial/parents/campaign/proposals/000000/seeds/17/)

評価Tokio worker 16・並列枠256の公開W8構成でも、初期の常駐評価200試合、
selfの学習256試合と1,024採用判断、親の回収後の最終D評価200試合、Optuna
`COMPLETE` までを再現した。両パネルの実効同時試合上限は100。
初期の常駐評価前後で学習状態と所属する推論領域が一致し、最終版の常駐評価は0件だった。
最終評価のintentは学習側GPU回収の確定後3.07秒で記録され、最良点の一覧は初期版と
最終版を各1回だけ参照した。実行全体の観測値は68.96秒。追加検証を有効にした
自己対戦の試行であり、対戦編成を揃える比較Aの退行判定には含めない。
[実行設定・ログ](/mnt/gf_data/gfb-selfplay-cold-d-eval16x256-v3-_8ocs88s/) ·
[提案の終了記録](/mnt/gf_data/gfb-selfplay-cold-d-eval16x256-v3-_8ocs88s/trial/parents/campaign/proposals/000000/tell.receipt.json) ·
[独立Objective監査](/mnt/gf_data/gfb-selfplay-cold-d-eval16x256-v3-_8ocs88s/independent-objective-audit.json)

同条件の先行試行で、1 MiBの記述子上限を収集マニフェストへ適用していたことと、
Optunaの提案履歴が常駐評価の入れ子のintentを拾うことを確認した。原本は設定済みの
Sourceファイル上限で監査し、提案intentは提案直下だけから読むよう修正した。
先行試行の原本は前述の完走に算入していない。

### RAMからの過去世代の復帰

RTX 5070 Tiの固定した検証用チェックアウトで、推論の常駐枠を現在版と過去1版の
2枠に制限した。学習側のGPU枠は1.1 GB。公開W8の5相手・10試合構成で8更新を
完了し、計80試合・1,289採用判断を保存した。終了区分は想定した `update_cap`。

開始時点が更新7の収集は、GPU上でθ7とθ6を使う試合群と、θ7とθ2を使う試合群に
分かれた。両方の過去版はRAMからPyTorchのin-placeコピーで既存スロットに戻した。
公開receiptで各9,909,768 tensor bytesを確認した。対戦の内訳は
標準2・Refresh 2・self 4・gen-1 1・gen-3 1で、14学習席から144判断を
一つの正式Sourceへ採用した。保存済みのJournal・Replay・数値Source・各epochの
実損失対象を独立監査で照合した。
[設定・実行ログ](/mnt/gf_data/gfb-selfplay-ram-two-slots1-w8-five-9kscx9rl/) ·
[波別の退役記録](/mnt/gf_data/gfb-selfplay-ram-two-slots1-w8-five-9kscx9rl/trial/parents/a70f69fc-2c33-465c-9643-5c6cd59618f0/retirement/)

GPU全体を885 MBへ制限した別試行は、最初の更新で学習器の容量不足を検出して
停止した。この試行は過去世代の復帰まで到達していない。
[容量不足試行のログ](/mnt/gf_data/gfb-selfplay-ram-waves1-w8-five-cc17f4e8/run.log)

最新の境界検証では、同じ2枠に加え、更新7の第2試合群に使うθ2だけを保護済みPTに
残して開始した。第1試合群はθ6をRAMから使い、第2試合群でθ2の原本を照合して
RAMに読み戻し、いずれも9,909,768 tensor bytesを既存GPU枠にコピーした。
θ7は同じ枠を維持し、終了時監査と独立したJournal・Replay・正式Source監査が通過した。
各試験は80試合、8更新、1,289採用判断で、更新7の収集では10試合、14学習席、
144採用判断を記録した。GPU常駐枠の制限とPTだけを保持する操作は検証用コピーに施した。
[実行記録](/mnt/gf_data/gfb-selfplay-ram-and-pt-w8-five-v1lhc4uc/run.log) ·
[独立Source監査](/mnt/gf_data/gfb-selfplay-ram-and-pt-w8-five-v1lhc4uc/independent-source-audit.json)

最終Dの冷間実行とRAM退避に関する独立アーキテクチャ適合レビューはREADY。
Astraの差分レビューで指摘された、保護済みPTの遅延読込と期限付きの推論退役への
対応後に上記の実機試験と回帰試験を実施した。対象pytest 125件、
Nativeライブラリ試験326件、mypy 303モジュール、対象Ruffが通過した。

### 公開W8の正式スモーク

RTX 5070 Tiで、保存済みJournal・Replay・正式Sourceをプロセス終了後に読み直し、
PPOの実損失endpointを各epochで照合した。過去版は相対名と独立したcheckpoint識別子で照合した。

| 構成 | 受理試合数 | PPO更新 | 採用判断数 | 独立監査 |
| --- | ---: | ---: | ---: | --- |
| selfとgen-1 | 16 | 4 | 251 | [PASS](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/w8-pair/independent-source-audit.json) |
| 4相手混合 | 32 | 4 | 353 | [PASS](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/w8-mixed/independent-source-audit.json) |
| 5相手混合 | 80 | 8 | 1,289 | [PASS](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/w8-five/independent-source-audit.json) |
| heuristicのみ | 2 | 1 | 34 | [PASS](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/w8-heuristic/independent-source-audit.json) |
| heuristic_refreshのみ | 2 | 1 | 22 | [PASS](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/w8-heuristic_refresh/independent-source-audit.json) |

5相手のu=7ではθ7、θ6、θ2を使用し、標準2・Refresh 2・self 4・gen-1 1・gen-3 1試合を
受理した。学習14席から採用した判断はそれぞれ18、21、66、34、5件。標準とRefreshの側は
本人に見えるJournalの候補を使い、既存の方策で行動を再生した。
[生データ、設定、コード目録](/mnt/gf_data/gfb-selfplay-acceptance-8x0f7fbp/)

### 全8構成の正式スモーク

自己対戦・単一過去世代は各16試合・4更新、4相手混合は各32試合・4更新。全16試行で
計384試合を受理し、PPOは64更新。各構成で、過去モデル生成直後のu=2と、現在版と過去版が
別の元更新を指すu=3を通過した。各epochで採用判断の座標を正式Sourceの学習席と照合した。

| 構成 | 自己対戦・単一過去世代の採用判断 | 4相手混合の採用判断 |
| --- | ---: | ---: |
| Model4 MLP | 221 | 343 |
| Model4 GRU | 221 | 343 |
| Model4 Transformer | 221 | 343 |
| Model5 W1 | 221 | 343 |
| Model5 W4 | 221 | 343 |
| Model5 W8 | 251 | 353 |
| Model5 W16 | 221 | 343 |
| Model5 W32 | 221 | 343 |

W8の正当性試験で使用した固定版 `e16f85a0…` と残り7構成の固定版 `eca433c9…` は
同じNative wheel `c7e68632…` を使用した。全設定、正式原本、各独立監査を保存した。
[W8以外の実行結果索引](/mnt/gf_data/gfb-selfplay-acceptance-hklhuchn/cases.jsonl) ·
[対応wheelと版の目録](/mnt/gf_data/gfb-selfplay-acceptance-hklhuchn/build/)

混合試合の進行試験では、1試合目の標準またはRefresh側のACTをSimulatorに転送する前に
止め、別試合のニューラル方策のACTを受理させた。2ケースとも、止めたACTを解放する前に
別試合のSimulator ACKがNativeへ届き、推論の版・試合・viewer・判断と独立したRNGが一致した。
[混合試合の進行試験](../../tests/test_rust_player_runtime.py)

GRUとTransformerでは、保存済みG0・G3を用い、本人のJournal・対応する可視履歴を
スカラーの既存CPU参照へ入力し、旧log probability、value、更新前比率を全113判断で照合した。
両方のlog probability最大絶対誤差と比率の1からの最大差は `4.77e-7`。value最大絶対誤差は
GRUで `3.58e-7`、Transformerで `1.67e-6`。許容差は相対・絶対とも `1e-5`。
保存規則でG1・G2の重みが退役したため、この参照再生の対象は各221判断のうち113判断。
全221判断の正式SourceとPPOへの採用は別の独立監査で照合した。

### 常駐評価・正式pause/resume後の継続

MLPを同じ初期状態から3通りで実行した。連続実行、更新2で終了・回収して正式にresumeする実行、
同じ更新で常駐評価を挟む実行。次の4試合、受理した両席58判断、PPO採用37判断と各epochの
損失対象、θ3の重み・Adam・カウンタと学習RNGを照合した。両対照が通過した。
pause/resumeでは学習プロセスと推論領域の再作成、常駐評価では同じプロセス・推論領域と
学習状態の維持を確認した。常駐経路の4試合構成ではCapture対象幅に達しないため、Graphの
維持はこの対照の対象外。固定した58件のCPU再生では各抽選のTorch RNG状態も一致した。
この実行のJournalはTorch抽選状態そのものは保存しない。
`retain_updates = [1]` は重みを保持し、更新1のパネルを起動しなかった。
[正式pause/resumeの照合](/mnt/gf_data/gfb-selfplay-continuation-mlp-gc6ebjfe/pause-resume.json) ·
[常駐評価の照合](/mnt/gf_data/gfb-selfplay-continuation-mlp-gc6ebjfe/live.json)

最終候補のCUDA Graph適格MLPを32試合で実行した追加対照では、更新2の常駐評価中も
2個のGraphとその領域、同一プロセス、学習状態を保持した。次の32試合で656判断を照合し、
483採用判断の選択・損失対象・PPO更新結果が連続実行と一致した。固定スロットのA→B→Aと
部分コピー失敗の対象CUDA試験は実機で2件ともPASS。
[Graph常駐の対照結果](/mnt/gf_data/gfb-selfplay-continuation-mlp-9ylgzgoh/live.json) ·
[CUDA試験の個別実行ログ](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/cuda-fixed-slot-tests.log)

### W8の連続収集性能

各回256試合、Tokio worker 16、最大バッチ幅32、形成待ち1 ms、評価worker 16と並列枠256。
評価は100シードを各2席で実行する。以下は更新数上限まで実行した計時であり、初期評価、
世代評価、終了監査を含む。収集とPPOは学習側の元の時間で、各工程を合算して全体時間にはしない。

| 構成 | 学習試合 | 更新 | 採用判断 | 収集 | PPO | 全体 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C 自己対戦 | 2,048 | 8 | 54,043 | 47.20秒 | 148.62秒 | 332.76秒 |
| D selfと単一の過去世代を併用する構成 | 2,048 | 8 | 43,417 | 46.96秒 | 121.12秒 | 304.37秒 |
| E 5相手混合 | 2,048 | 8 | 34,703 | 43.36秒 | 100.03秒 | 274.82秒 |
| F 6世代連続・保持修正前 | 3,072 | 12 | 55,403 | 68.24秒 | 157.68秒 | 412.21秒 |
| F 6世代連続・最終候補 | 3,072 | 12 | 55,639 | 69.66秒 | 157.22秒 | 413.99秒 |

Dのu=3ではself 128試合でθ3を共有し、過去相手128試合にはθ3とθ2を使った。
Eのu=7は標準51・Refresh 51・self 78・gen-1 38・gen-3 38試合で、元更新は7・6・2。
性能には対戦構成による判断数・試合展開の変化が含まれる。C・Dの収集時間は近く、PPO時間は
採用判断数とともに減った。更新と評価を含む採用判断/秒はC 162.41、D 142.65、E 126.28。
別キュー自体の比較には、同じ入力を再生したBを使用する。
Fでは世代1〜6を通し、u=8以降に2・4・6の3履歴が順に対戦プールから外れた。
最終候補の終了時も、対戦プールは8・10・12、推論参照16件は全件解放。評価の正の回収も8件を
照合した。元の対戦プールから外れた固定世代の推論ファイルを保持し、古いoptimizerを
退役した。保持修正後もGPU公開はRAMからの初回準備4回・コピー12回で、合計158,556,288
tensor bytes。公開の処理時間の合計は0.265秒。実測は修正前後とも各1回で、採用判断数も異なる。
[条件・壁時計・プロセスとGPUの観測](/mnt/gf_data/gfb-selfplay-formal-benchmark-w450uirg/)
· [最終候補のF原本](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/final-bench/02-F-metrics/)

| 構成 | 学習試合の全行動 | 全モデル推論判断 | 評価監督時間の合計 | 学習プロセスのTorch allocated／reservedピーク | 観測したプロセス群PSSピーク |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 54,043 | 54,043 | 43.37秒 | 267／370 MiB | 5.72 GiB |
| D | 54,456 | 54,456 | 42.61秒 | 228／284 MiB | 5.89 GiB |
| E | 49,299 | 39,399 | 42.07秒 | 257／362 MiB | 6.00 GiB |
| F 保持修正前 | 80,264 | 65,011 | 57.90秒 | 277／386 MiB | 5.98 GiB |

Eのu=7は、現在θ7が4,957判断、過去θ6が575、θ2が555。受付から取り出しまでの
p95のヒストグラム区間は順に159–164 ms、126–128 ms、103–105 ms。最大キュー深さは
順に210、23、26だった。Eの10回のGPU公開は初回準備4回・既存領域へのコピー6回で、
RAMから計99,097,680 tensor bytesを転送し、公開境界の処理時間の観測合計は0.218秒。
有効行／パディング込みの行は、Cのu=3で6,667／20,224、Dのu=3で6,893／22,752、
Eのu=7で6,086／24,896。Eのこの収集には1件の単体Eager判断も含まれる。Eのホスト側
各区間の観測合計は入力準備1.622秒、H2D 0.670秒、forward 2.396秒、返却0.003秒。
これらは同期待ちを含むホストの計時で、デバイス上のH2D・D2Hは別取得のBに記載した。
元の収集と同様に、標準・Refreshはニューラル推論判断に含めない。GPUデバイス全体を
0.5秒周期で観測したメモリピークはC 3,340、D 3,244、E 3,283、F 3,307 MiB。
Torchのallocator値、デバイス全体の値、プロセスのPSSは別の範囲を計測している。
観測できたプロセスのCPU tickを壁時計で割った平均コア相当は、C 1.71、D 1.75、E 1.83、
保持修正前F 1.88。短時間だけ生存するプロセスや最後のサンプル以降のCPU時間は含まれない。
常駐評価は学習親のサービスを再利用し、評価子が読み込みと実行準備を行う。評価子の起動から
モデルを配置して評価の実行準備に入るまで、保存済み `report.json` の `startup_seconds` は
Cで1.45–1.76秒、Dで1.51–1.62秒、Eで1.45–1.61秒。Eの評価子退役から学習側の次の試合
受付までは3.80–5.47秒で、親の学習状態の再読込とは別の引渡し・監査を含む。
[バッチ・版別キュー・試合時系列・評価引渡しの集計](/mnt/gf_data/gfb-selfplay-formal-benchmark-w450uirg/verified-collections-and-metrics.json)

採用判断を32,768件に揃えた別の正式試行では、両構成ともPPO 2,064 optimizer stepsを
実行し、学習親の回収後に最終Dの200試合と終了監査を完了した。Eの最後の収集にも5相手が
実際に入った。PPOへ採用しなかった収集済み判断は下表の収集判断に含む。

| 構成 | 学習試合 | 更新 | 収集判断 | 採用判断 | 収集 | PPO | 全体 | 採用判断/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C 自己対戦 | 1,536 | 6 | 38,193 | 32,768 | 28.47秒 | 89.73秒 | 239.11秒 | 137.04 |
| E 5相手混合 | 2,048 | 8 | 34,581 | 32,768 | 37.18秒 | 92.24秒 | 269.75秒 | 121.47 |

Eは同じ学習判断量に達するまで512試合と2更新を多く使い、全体で30.64秒長くなった。
比較前の設定生成で更新上限だけを短縮した1件は、上限外の評価点を検出して試合受付前に停止した。
評価点も同じ上限で揃え、正しい設定を両方に適用して計測した。
[同一判断量の原本と集計](/mnt/gf_data/gfb-selfplay-formal-benchmark-ufr1xkjl/verified-matched-decision-results.json)

### 評価済み世代の読み戻し

最終候補 `2426f4dd…`、Native wheel `49b0f80b…` によるG=2のW8試行は、自己対戦1,024試合、
PPO 4更新、18シード・36試合ずつの評価と終了監査を完了した。G4に到達した状態で、対戦
プール外のG2の推論manifestとPTを元の世代・評価receiptのハッシュで照合し、14テンソルを
PyTorchで読み込んだ。G2のoptimizer用manifestとPTは退役した。実パネルではG1・G2・G4の
点が同じで、既存の規則に従いG1を採用した。G2を単独最良とする固定fixtureでも同じ順位付け
処理からG2を選び、実際に保持されたG2の識別子に結び付けた。
[実機原本と順位・読込の証拠](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/best-checkpoint-proof.json) ·
[最終候補wheelとSHA-256](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/final-wheel.sha256)

## 再現と中間レビュー

単独・混合の短い試行は `python -m tools.hpo_selfplay_smoke PROFILE CASE 未使用の出力先`
で設定を作成する。明示的な損失照合用試験は `GFB_HPO_LOSS_ENDPOINTS=1` を付け、
同じビルドの `gf-bots hpo run --config 出力先/hpo.toml --mode fresh` で実行する。
計測用の同一判断予算は `tools.hpo_selfplay_benchmark` の `--equal-decisions` で指定する。
CPUで19通りのスモーク設定と7通りの正式比較設定の生成・実ローダー受理を確認した。

- 設計基点の既存アーキテクチャレビューと `gpt-6.2-astra` / high の差分レビューは READY。
  4・8・10試合の席数と割り当て、損失endpointの実測、監督子の回収責任を採用した。
- 中間の独立レビューで、失敗スロット以外の常駐版を破棄する順序、参加者epoch中の
  checkpoint差し替え、履歴保護数と実行常駐数の混同を指摘された。固定slotの故障注入、
  Nativeの版差し替え拒否、元更新からの履歴復帰を対象検証した。
- 中核統合の `gpt-6.2-astra` / high は、コード目録 `e16f85a0…` の固定版を READY と判定した。
  実機G0の常駐評価、訓練の封印原本、訓練親の退役後に別GPU ticketを取得した最終D、
  旧版をRAM・PTから戻した原本を確認した。55件の対象CPU試験を再実行し、すべて通過した。
  [対象版の目録](/tmp/gfb-selfplay-snapshot-cold-d-eval16x256-v3/manifest.json) ·
  [中核の実行証拠](/mnt/gf_data/gfb-selfplay-cold-d-eval16x256-v3-_8ocs88s/)
- 全構成試験の初回GRUは、v1の制御設定がv2のModel4へ流入したため試合受付前に停止した。
  v2では確定設定を引き継ぐよう修正した。修正版 `80ca9a85…` はPythonの制御処理とテストのみ変更。
  独立アーキテクチャ適合レビューはREADY、設定の対象74件と固定版のcampaign試験15件は通過した。
  [失敗試行](/mnt/gf_data/gfb-selfplay-acceptance-q3zqif2o/gru-pair/train.log) ·
  [修正版目録](/tmp/gfb-selfplay-snapshot-acceptance-model4-v1/manifest.json)
- Model4の初回常駐評価は、コピー先の親ディレクトリが未作成で停止した。既定の監督方式で
  評価側を回収し、成功パネルを発行せず学習を終了した。コピー前に親ディレクトリを作る
  修正後、関連CPU試験68件と、固定版 `eca433c9…` のGRU実機試験を通過した。
  [異常時の退役receipt](/mnt/gf_data/gfb-selfplay-acceptance-pgvb_0jd/gru-pair/parents/campaign/supervision/744e7afe4ee245bf89265d5f485d958c/live-evaluation-84becaa4-8fcb-4e5e-a696-3e9966fdf2be.json) ·
  [再試行の独立監査](/mnt/gf_data/gfb-selfplay-acceptance-hklhuchn/gru-pair/independent-source-audit.json)
- 最終の独立アーキテクチャレビューは、Fresh評価が未取得の作業ディレクトリを削除できる
  条件を指摘した。排他的に作成できた領域だけを所有し、削除前にdeviceとinodeを照合する修正を
  確認してREADY。先に存在する領域、差し替えたディレクトリ、差し替えたシンボリックリンクを
  保護する回帰を含め、評価の対象CPU試験71件と独立再実行5件が合格した。
  [対応箇所](../../src/gf_cli/rust_player_eval_child.py) · [回帰試験](../../tests/test_rust_player_campaign_evaluation.py)
- 独立正当性レビューで、自動評価済みのG2の推論原本がG4で退役する条件を確認した。
  `gpt-6.2-astra` / high とアーキテクチャレビューは、固定世代の推論manifest・重みPTだけを
  v2の保存点として保護する設計をREADYとした。学習中の退役と終了監査の共通関数で適用し、
  既存v1・通常PPOに同じ保護を追加しない。関連265件と独立再実行98件が合格した。
  保持修正前の未公開v2計測原本は、作成時の固定コードと監査結果で参照する。
  [退役ルールと試験](../../tests/test_rust_player_retention.py)
- 実プロセスの監督試験で、評価子の終了後も子孫が存命の場合と、TERMで停止できず
  回収猶予内に強制終了する場合を照合した。成功を拒否し、子孫の回収を確認した。
  `cargo test --manifest-path native/Cargo.toml --bin gf-player-supervisor` は33件合格、14件ignored。
  [実プロセス試験](../../native/src/bin/gf_player_supervisor/live_evaluation.rs)
- Sourceの数値試験12件をピン留め済みSimulatorとのCPU試験で実行した。席別の手計算GAEと
  Return、各採用判断の旧log probabilityとvalue、PPO更新前の比率1、残予算1の有限損失を照合した。
  Transformerの更新拒否・再開試験では基点でもreadonlyのfixtureを直接書き換えていたため、
  GRUと同じくコピーした試験用のshardへ不正値を入れる形へ直し、元の試験が通過した。
  [Source数値試験](../../tests/test_hpo_selfplay_source.py) ·
  [Transformer回帰試験](../../tests/test_transformer_ppo.py)
- Rustライブラリの試験323件と正確な十進配分の統合試験2件が通過（別条件14件ignored）。
  旧HPOのCPU再開回帰2件はサンドボックス内で子のソケット生成が拒否されたため、
  同じ2件をテスト専用領域で再実行して通過した。ソースと同じNative型宣言を参照した
  `MYPYPATH=native .venv/bin/mypy src` は303モジュールで通過。
- 公開版のプリセット検査はHPO 22版・通常学習19版・固定ファイル86件を照合した。
  後継版は正式経路・対応wheel・受け入れ検証が揃ってから登録する。
- 通常PPOの構成と起動、旧保存データ、HPOの世代・resume、v2割合の合同ケース、
  Transformerと常駐状態比較の回帰を含む対象221件が合格した。Ruff、mypy 303モジュール、
  `git diff --check` が通過した。Model5のCPU試験34件は5窓幅を含み、W1の空履歴でも実際に
  採点し、各幅で窓から外れた最初のフレームがW＋1の結果に影響しないことを確認した。
  [窓履歴の境界試験](../../tests/test_model5_parallel_base.py)

### 最終受け入れ

`gpt-6.2-astra` / high が最終コード目録 `2426f4dd846954ebb4e2f0d21bbae25fb1ab9837c65af20a4de40d13d02d3be6`、
wheel `49b0f80b74a1f8d7827003be005c5789ca25c7875690e85d35d7013bdc7d6869` を照合してREADY。
19件の正式スモークで得た668学習席、数値照合、常駐評価と正式resume、
A〜F、G2の保存・再読込、実GPUのGraphとコピー故障を確認した。最後の混合進行試験は
テストだけの追加で、別ハッシュ `9a3dfcbd…` を記録した。既存の設計／中核レビューを再利用し、
作業領域の管理と世代保存の指摘は修正結果を追加照合した。必須項目にFAIL、NOT RUN、重大な
残存指摘はない。

N/Aは、公開W8におけるGraph captureと、全試合を同時投入したAの同一収集内の次回受付。
Graphの保持は対応するMLPで実GPU確認した。旧072dabb binaryを前提とする補助のHTTP試験は
そのbinaryがないため未実行で、同じ16ケースを別の承認済みSimulator版で実行して合格した。
[最終成果物の索引](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/) ·
[混合進行の実行ログ](/mnt/gf_data/gfb-selfplay-final-verification-0bKfVRDN/mixed-held-baseline-pytest.log)
