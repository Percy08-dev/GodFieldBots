# HPO6 の自己対戦、固定世代、常駐評価

設計基点は `e39daee7ced7ba184756aa16cba296e6189f86d0`。設計レビューは
bot_architecture_reviewer と bot_advisor（gpt-6.2-astra / high）が READY。
この記録は設計と検証条件を示す。実行結果は実測後に検証記録へ記載する。

## 実装経路

1. `gf_cli.hpo_config` で HPO6 の明示した training_opponents v2 を読む。
   設定全体の十進割合の和は厳密に1。有限性・範囲・名前は0の項目も検証する。
   v1 の mixed-refresh-16-v1 と省略時の設定・識別は保持する。
2. `gf_training.hpo_collection` と `RustHpoOperations.groups` が試合枠を決める。
   正の割合のうち未生成の世代だけを除外し、残りで再正規化する。切り捨て後の余りは
   最大割合に全て渡し、同率順は heuristic、heuristic_refresh、self、世代距離の昇順。
   収集開始時 u、間隔 G に対し gen-N の元更新は (floor(u/G)−N+1)G。
   0以前は未生成。生成済みの欠損は実行エラー。相手ごとに席交換と再現可能なseedを割り当てる。
3. `ppo_run._run_ppo`、Native game/writer、`RustPlayerCollector`、
   `RustPlayerSource`、HPO lineage と cold audit を同じ明示的な学習席契約で結ぶ。
   自己対戦は両席、それ以外は現在側1席。試合は一度だけ数える。正式Journal・Replay・
   sealを根拠に、試合順・viewer・席内判断順でPCG64が損失対象を選ぶ。
   GAE・GRU/KV/窓の文脈は各席の完全系列を用いる。Model5は canonical-rust、
   GRU・Transformerは canonical-python。empty_collectionは既存の未完了扱い。
4. `player_runtime/batch.rs`、`RustPlayerInference`、`RustRunRegistry`、device account
   で確定版ごとの論理キューと準備済みスロットを管理する。自己対戦の両席は同じキュー。
   状態は実行・試合・viewer・版ごとに隔離する。再割当はキュー、先読み、GPU処理の
   確認後。固定領域のin-placeコピー、Stream、Event、Graphと保存には既存Torchを使う。
   現在側の学習・推論を優先し、履歴はVRAM、RAM、ストレージの順。過去重みの保持と
   実行スロットを分け、必要な中間世代、保存・評価・再開の参照を保護する。
   v2の固定世代境界は既存の推論成果物の保存点として扱う。世代評価で選ばれた版を後で
   開けるように、推論manifestと重みPTを保持する。optimizerと履歴RAM／VRAMは既存の
   再開・対戦用プールと実際の参照で保持を判断する。
5. `gf_player_supervisor` と campaign/evaluation の既存監督処理を拡張する。
   学習親は元のロック・GPU利用権・スロットを保持して静止し、評価監督子が
   スコアラーと子孫を所有する。評価側GPU完了と正の退役証拠の両方で再開する。
   初期と学習継続中の世代・従来指定点でvalidation。判断予算Dに達した版は、
   学習親の終了・回収と正式Source監査の後で、既存の最終D評価を実行する。
   外側のexecution < term=kill < finishとパネルのadmission ≤ execution ≤ work < wallを保持する。

## 容量不足時の試合の実行順

利用者の指定に従い、GPUに収まらない過去世代はCPU側の不変重みを保持し、
使用時に既存のPyTorchコピーで互換スロットへ戻す。同じ元更新のRAM backingを使用し、
その保存済み原本と学習側のoptimizerを更新しない。

実行版がすべて収まる場合は従来どおり一度に試合を渡す。収まらない場合は
確定済みの試合枠を必要な過去版の組ごとに分け、一つの収集計画・Writer・正式Sourceの
下で段階的に実行する。各段階のNative actor・書き込みACK・推論とCUDAの完了を
確認してから、次段階で使わない版をGPUから外す。学習側は優先確保し、対戦割当、
seed、席、モデル版、正式Source上の試合順と学習席は最初の計画を使う。

## 正式試行

全8構成の自己対戦・単一過去世代スモークは、独立した設定ファイルに次を記載する。

```toml
[training_opponents]
version = "2"
generation_interval_updates = 2
weights = { self = 0.5, "gen-1" = 0.5 }
```

4相手スモーク用のHPO6設定は次のテーブルを使う。Refreshは既存version 1、
初期閾値12の方策を使う。

```toml
[training_opponents]
version = "2"
generation_interval_updates = 2
weights = { heuristic = 0.25, heuristic_refresh = 0.25, self = 0.25, "gen-1" = 0.25 }
```

| 対象 | B / G | 試合内訳 | 学習席数 / 判断予算 | 到達点 |
| --- | --- | --- | --- | --- |
| 全8構成 | 4 / 2 | self/gen-1 が 4/0 → 2/2 | 8,8,6,6 / 28,673 | θ4 |
| 全8構成 | 8 / 2 | 標準/Refresh/self/gen-1 が 4/2/2/0 → 2/2/2/2 | 毎更新10 / 40,961 | θ4 |
| 公開W8 | 10 / 2 | 標準/Refresh/self/gen-1/gen-3 が 2/2/6/0/0 → 2/2/5/1/0 → 2/2/4/1/1 | 16×2、15×4、14×2 / 122,881 | θ8 |

8構成はModel4 MLP・GRU・TransformerとModel5 W1/W4/W8/W16/W32。
各runは上限更新数で終了し、最終D資格とは別に判定する。
いずれもu=0から3まで収集し、u=1の収集後にθ2を保存する。u=2では重みが同値でも
役割に従って学習席を選び、u=3の収集後はθ4のPPO更新完了まで確認する。4相手では
過去版の生成後に相手ごとに2試合を受理し、現在側の席交換を照合する。
u=3でθ3/θ2、u=7でθ7/θ6/θ2を実際のcheckpoint identityで照合する。
予定、受理した相手、学習席、判断、損失endpointを論理試合枠・viewer・席内番号で結ぶ。
各epochで選択判断だけが損失に入ること、過去重みが固定であることを確認する。
両Heuristicの純粋指定と混合では既存方策を本人の同じ候補・可視履歴で再生する。
Refreshの初期閾値12、席ごとのreset、直近3自ターン、同一要求の冪等性を維持する。
独立した試合の受理が、別試合の保留中ベースライン判断を待たないことを代表試験で確認する。

## 比較と受け入れ

手計算GAE、旧log probability・valueの席別参照と比率1、残予算1・0判断、履歴の隔離、
Graph適格経路の A→B→A、常駐評価あり/なしと正式pause/resume/連続実行の次更新までを照合する。
GAEの固定系列ではγ=1、λ=0.95、終端bootstrap=0とし、勝者のvalueを`[0.2, 0.4]`、
報酬を`[0, +1]`、敗者のvalueを`[0.2]`、報酬を`[-1]`とする。期待する勝者の
GAEは`[0.77, 0.6]`、Returnは`[0.97, 1.0]`、敗者はそれぞれ`[-1.2]`、`[-1.0]`。
この例のReturnは正規化前のGAEとvalueの和。学習経路は既存のcritic target定義で照合する。
窓履歴はW−1、W、W＋1で確認する。W1の境界0は現在判断に付く過去履歴が空の状態を指す。
現在判断を含む入力と、判断を1件も持たない空系列はそれぞれ既存の入力契約に従う。
標準W8（256試合、seed17、Tokio16、幅32、形成待ち1ms）のA旧版、B同一要求の独立2版、
C自己対戦、D self/gen-1各0.5、E五相手、FはL=3で6世代の保持・退避・復帰を測る。
Dはselfと単一の過去世代を併用する構成。G=2で履歴生成前はself 256試合、
生成後はself 128試合とgen-1 128試合。u=3の収集を含め、θ3とθ2の元更新を記録する。
Eは標準0.2、Refresh 0.2、self 0.3、gen-1 0.15、gen-3 0.15。
短い間隔で発生する評価・保存の時間と、各収集の定常時間を別々に記録する。
代表3組、交互順。C/Eは同一採用判断数でも測定し、GPUプロファイルは通常計時と分ける。
起動物の版・ロード元、試合間の受付、終局からseal、次試合、評価から再開まで、
初回・定常・世代跨ぎの実時間、モデル別キュー、バッチ、CPU/GPUとRAM/VRAMを記録する。

計測入口は公開版の `gf-bots hpo run`。保存後は
`tools/rust_player_verify_operation.py --full-source-audit` を使用する。
pytest・Native cargo test・ruff・mypy・プリセット検査を実施する。中核実装でAstraの独立照合後、
全構成と本測定へ進む。最終差分の独立正当性・設計適合・Astraレビューを行う。
合格条件を満たした実行をPASS、実行済みの不合格をFAILとする。未実行とCUDAがないことによる
SKIPはNOT RUN、仕様上の対象外は理由を記してN/Aとする。GPU試験は実機の証跡で確認する。
必須のFAIL/NOT RUN、Aの再現する退行、回避可能な追加負荷が残る間は未完了とする。
