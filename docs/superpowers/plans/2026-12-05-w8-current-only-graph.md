# W8 現行方策に限定した CUDA Graph の検証

基点 `e39daee7ced7ba184756aa16cba296e6189f86d0` と HPO6 v2 の作業差分。RTX 5070 Ti、PyTorch 2.14.1+cu132、Simulator `2e8435ee…`。旧A/Bの差分・原本・Astraレビューを再利用する。 [既存の検証](../../verification/hpo-w8-optimization-adoption-followup.md)

## 世代境界の役割

`gen-1`が現在と同じ更新のsnapshotを指す境界では、スナップショットのdigestとNativeの`epoch`も同じになる。Nativeはこの場合、同一の実行・試行・digest・epochのキューを共有できる。学習対象の席は別の事実としてNative `GameSpec::records_learner`が元の試合計画から確定している。両席selfの両方、混合対戦の現在方策側が該当する。seed、他席の入力、要求到着順から席の役割を推定しない。

隔離試行のNative actorが既存のdispatcherに渡す制御情報に、上記の学習席の真偽値を追加する。既存のRequest Identity、キュー、RNG、履歴、入出力の数値、保存形式は維持する。PyO3は同じ要求行の制御欄としてその値を返す。学習側の採用判断の根拠は正式Sourceと既存の席指定。

最初の案ではC64/E16を同じ版でも席で分けた。元のEagerグループを17行に保ち、他席の私的な候補形状だけを交換して、過去席のグループを16↔17行にすると、対象席のvalueが24件中22件で変わった（最大`8.94e-8`）。既存の同じ17行では24件すべて一致。Astraとアーキテクチャの追加審査により、実際に予定された非学習席が現在と同じdigest・epochを使う収集は、開始前に全体をAの縮小Eagerへそろえる。Graphは保持可能でもcapture・replayせず、形状のグループ、先行転送、演算を既存どおりにする。別版ではNativeの既存キューが対応を区別するため、Pythonの役割分割も不要。Nativeの学習席は版整合の検証と計時の区分に使う。 [失敗した試験](/mnt/gf_data/gfb-w8-current-alias-dwxRqu6D/alias-parity.json) · [修正後の実GPU試験](/mnt/gf_data/gfb-w8-current-alias-fallback-4XgiG7dm/alias-fallback-parity.json)

## 比較する方式

- Aは採用済みの縮小Eager。Bは隔離した一律B32の既存方式。Cは現行のdigestとepochに一致する学習席のC64/E16だけを固定B32にする。Cの現行側はGraph有無・先行転送にかかわらず同じ数値演算。過去側は縮小Eagerで、転送済みの入力バンクは元の所有者を使い、演算は有効行に切り詰める。固定幅の追加容量を必要とする版を現行側に絞る。
- 物理領域は既存の`_slot_graphs`とdevice accountに最大2つ。停止・重みコピー・借用のフェンス、評価前の容量不足時の退役を前回の方式から引き継ぐ。Graphのcaptureは現行版の物理領域に限る。
- 正式比較の主対照は同じNative wheel・構成・seedでのA/B/C。同一バッチの固定再生も再利用し、該当する過去側の幅と採点時間でB→Cを確認する。旧A/Bは別wheelを使う場合、比較の背景に使う。短い満パネルで全工程を実測し、追加の対応試行は差、ばらつき、実際の処理量に合わせる。

変更範囲は隔離checkoutのNative要求搬送、既存Python採点・先行転送、実験計測とテスト。正式入口の動作を確認する前に、同一epoch・digestの両役割を混ぜた入力から、実先行転送、Eager/Graphの切替、数値、履歴、拒否、抽選を照合する。実際の境界を越えてSource・Numeric・PPO比率とslot寿命を確認する。旧版A/Bの合格条件を変更しない。
