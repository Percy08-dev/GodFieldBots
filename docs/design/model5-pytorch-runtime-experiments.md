# Model5 W8 の PyTorch 実行方式の比較設計

状態は実験計画。現行 W8、FP32 IEEE、決定論設定、G0、seed 17、Native 幅32・1 ms、通常保存の Simulator
`2205363` を対照にする。実験コードと出力は `/mnt/gf_data/model5-pytorch-runtime-20261129` に置く。
[前回監査](../verification/model5-pytorch-best-practices.md) ·
[共通ベース](model5-parallel-base.md) · [既存Graphの契約](../verification/model5-parallel-base.md)

1. 512試合の保存済み入力を形状、実行行、候補順、受理順、初期重みを固定して再生する。同じ公式Simulator
   HTTPテープを時間付きで別プロセスに再生し、無負荷と負荷ありを比較する。通常計時からCUPTI、詳細guardログ、
   数値照合のコピーを分離する。性能に必要な初回費用は別に記録し、初回の生成を含む時間も示す。
2. eagerを対照に、推論スレッドの `inference_mode`、別プロセス起動直後の `set_num_interop_threads(1/2/4)`、
   CPU affinity分離、現行テンソル採点の `torch.compile` defaultとreduce-overhead、
   候補採点を対象とする部分compile、頻出形状の明示CUDA Graphを単独で比較する。
   affinityはSMT同胞を分割しない実機トポロジから選び、採点TIDとSimulator／負荷クライアントを区別する。
3. Compileは履歴の受理、乱数、PyO3と容量契約を外側に保ったテンソル境界を使う。
   eagerと同じ投影済み有限履歴とパディング規則を使い、書き換えられ得る出力は保持前に複製する。
   Guardの失敗、動的形状、break、再コンパイル、コンパイラの例外とeager fallbackを記録する。
   ディスクキャッシュはattempt外の候補別ディレクトリで再起動時に照合する。
   明示Graphの形状・常駐数はテープから選び、既存Graph所有者、pool会計、履歴コピーを使う。
4. 固定入力のlog-prob・確率・価値を既存の `1e-5` atol/rtolで照合し、各行の抽選・次RNGをバイト一致で検証する。
   受理済みの履歴の順序・範囲・新世代を検証する。対照と候補で失敗・容量・メモリを区別し、
   数値や容量の未資格方式は採用対象から外す。
5. 固定再生の候補結果をもとに、256・512試合の正規収集を交互に比較する。Source監査とPPO・保存・公開が成功し、
   繰り返しのばらつきとピーク予約を含めて全経路の利益が再現した場合のみ採用を検討する。
   固定再生にRust/PyO3のexport・受理を含めるにはNativeで真正な行の証跡が必要なため、既存実験APIと
   保存テープの充足性を先に調べる。
6. カーネル・コピーのGPU活動和集合とホストのCPU時間・runnable待ち、コンパイルまたはcapture費用、
   GPU割当／予約とホストメモリを実測する。ハードウェアカウンターは利用可能な範囲を確認する。

固定再生から正規収集へ進めなかった方式も、根拠・実行範囲・再現手順を検証記録に残す。
新しい常用レシピ、コンパイル状態やGraphの寿命、CPU配置を採用する場合は、専用の設計レビューを先に行う。

## 正規経路を通す隔離Graph試験の容量条件

固定再生で選んだ形状は `(32,64,16)`。この形状で正規収集を試す場合は、固定再生で実測した
静的入力とprivate poolの合計をcapture前の資産見積りとする。既存sequence計画による受理済み
履歴とpendingの予約を先に取り、GraphはG0の単一公開重みにだけ結び付ける。候補ごとの最大scalar
fallbackと既存のgroup上限、およびGraphの履歴staging・D2H用scratchを計上する。常駐を足しても
既存上限を満たす場合にだけcaptureを許す。実測が事前見積りを超える場合または会計の境界を超える
場合は、そのGraphをフェンスして退役させ、既存Eagerを使用する。

capture中の一時資産は既存のbatch holdが所有する。成功したGraphは既存のcollection Graph予約と
退役経路で管理する。履歴の明示コピーと各グループのblocking D2Hは維持する。正常終了時は既存のsequenceとrouteの退役を確認し、
失敗時は元のサービスがjoinしてからGraphのfenceとclearを行う。実測データと試験ソースは隔離下のみに置く。
この実験で蓄積したプールの証拠を、他世代・他環境の通常経路へ外挿しない。

## W8 CUDA推論のinference_mode採用案

同じG0の8,225判断でlog-prob・価値・抽選と次RNGがEagerとビット一致した。256試合の自然終了から
Source・PPO・公開まで、`inference_mode` の有効3試行はEager3試行より速かった。512試合は両方式の
試行範囲が重なり、追加の短縮量は確定しない。512の推論CUDAピーク中央値はallocatedが1.0 MiB、reservedが8 MiB増えた。予約範囲は重なり、
有効な比較試行はすべて容量判定とSource監査を通過した。
適用はCUDAのModel5 parallel-window W8で、収集時に結び付けたcheckpointすべてがこの構成の場合に限る。

収集のbindingが完了した時点で推論用のコンテキストを選択し、実際のスレッドが既存のTorch lock内で
`inference_mode` に入る。収集を退役すると次のbindingに向けて選択を初期化する。履歴を保持する
テンソルは同じ推論スレッド内の演算で作成・参照し、成功行に限り既存の受理処理で保持する。
受理と退役は参照の更新・解放を行う。Actor・Critic・CPUの抽選・デバイス会計を既存通り呼ぶ。
学習ネットワーク、収集入力、保存契約、Nativeのレシピ識別子は従来の構成を使う。
採用後は適用範囲、autogradコンテキストの復元、保存済みの履歴を使う次フレームを試験し、
小規模な正規CUDA収集とSource監査で隔離実装から通常コードへの移植を確認する。
