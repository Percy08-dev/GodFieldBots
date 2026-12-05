# 公開W8の推論最適化の検証

[試験計画とReview 1・2](../superpowers/plans/2026-12-05-w8-inference-optimization.md) · [複数モデル推論の元の調査](hpo-w8-multimodel-throughput.md)

**採否**　公開W8の既定方式を維持する。Eagerの縮小は固定入力と4更新合計で改善し、事前登録の過去版混在区間では6組中1組が遅かった。条件付きGraphは席の独立性でFAIL。適応選択は同じ条件の固定候補に対して試算上の上積みを示さなかった。比較と暫定候補のコードは隔離checkoutに保存した。

これは当初の採用条件による判定記録。対応差の中央値、受理した仕事量、ばらつきを考慮する改訂後の判断と2領域保持・一律B32の追加試験は続報に記録する。 [採用再評価](hpo-w8-optimization-adoption-followup.md)

## 比較するEager方式

固定再生の約5.7%はNativeバッチ自体が幅未満のときだけ入力バンクを縮めた条件。約15.3%はすべてのEagerグループを対象にし、先行転送を使わない固定再生の条件。正式収集候補の `GF_BOTS_W8_EAGER_BANKS=compact` は先行転送済みの最初のグループを元のバンクで処理し、満杯のNativeバッチ内にある後続の小さいグループを含めて、先行転送されていないグループの物理バンクを縮める。

通常の最大幅は32。物理バンクは有効行数以上になる2の累乗で、最小幅2。転送ペイロードは実際に組み立てたバンクの幅から算出する。W8の既存Eagerはforwardの前に入力を有効行へ切り詰めるため、今回の変更範囲はバンクの確保、詰め込み、転送で、両条件のforward本体はいずれも有効行数で動く。先行転送済みバンクの物理幅と既存のCUDAメモリ見積もりも対照条件と同じ。
[固定再生の実装と数値確認](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/width-probe/width-results.json) · [Eager採点](../../src/gf_models/rust_player.py:143)

### 正式収集の6組

RTX 5070 Ti、Torch 2.14.1+cu132、IEEE FP32、同一Simulator・Nativeバイナリ・Pythonソース・初期重み。最大幅32、形成待ち1 ms、学習はTokio worker 16、同時試合256。対戦は`heuristic=.2, heuristic_refresh=.2, self=.45, gen-1=.15`、`G=2`。各腕で4更新の1,024試合を受理し、各15,000判断をPPOに使用した。操作をAB・BA交互で繰り返し、全12試行でJournalと正式Source、PPO更新・公開、世代評価、親終了後の最終D、cold auditまで完了した。収集に焦点を合わせた短縮パネルは両腕とも評価1 seed・同時ペア上限1を使った。公開の評価設定の時間には換算しない。実際に記録されたSimulatorのSHA-256は`8ccf0d8d…`（ソース`2e8435ee…`）、Native拡張は`74de8637…`。PythonとNativeの実ロード識別子も各親の実行記録で腕間一致を確認した。

| 比較指標 | コンパクト幅の対応差中央値 | 6組の範囲 |
| --- | ---: | ---: |
| 収集壁時計、4更新合計 | −5.38% | −8.58%～−1.33% |
| 異なる過去版が混ざる`u=3`の収集壁時計、事前登録の主指標 | −5.27% | −7.49%～+1.67% |
| 収集済み学習判断／収集秒、4更新 | +6.97% | +1.76%～+10.05% |
| 世代評価・親終了後の最終D・監査込みの壁時計 | −0.69% | −15.35%～+3.72% |

`u=3`の6組は順に−5.02%、−4.64%、+1.67%、−7.49%、−5.51%、−7.09%。収集された学習判断は1組当たり−203～+273件、4更新合計では−382～+323件の差があった。各試行で採用済みの15,000判断と受理試合数は一致した。短縮した5組と逆方向の1組を含め、事前に決めた全組短縮の条件は満たさなかった。

4更新の計時中央値は入力詰め込み0.501→0.242秒、H2Dを含むホスト側呼び出し1.858→1.359秒、forwardと結果のD2Hを含むホスト時間7.228→7.582秒。形状と実際のパック幅から積み上げた非先行転送のペイロードは7.46→0.89 GiB、先行転送は0.235→0.211 GiB（対ごとの要求分布も異なる）。これらのホスト計時は並行処理を含み、ペイロードはGPUバス上の転送実測値とは区別する。初回試行の0.407秒のH2D計時短縮を、そのまま収集壁時計の短縮に換算できない。
[12試行の設定・診断記録・正式成果物](/mnt/gf_data/gfb-w8-eager-repeat-Xqxnc4an/) · [反復比較と監査の集計](/mnt/gf_data/gfb-w8-eager-repeat-Xqxnc4an/repeat-final.json)

### 同一入力と先行転送条件を固定した6組

2,681判断・126 Nativeバッチの既存記録から、全バッチの所属と順序、モデル版、候補、履歴、seedを固定した。正式候補と同じ`evaluate_sequence()`と先行配置処理を使い、両腕とも同じ51バッチの最初のグループを先行配置した。計測用に同じ呼び出し元で直前に配置し、Nativeの再形成、非同期の先行転送の重なり、Simulator、Journalの時間を含まない。収集側の実装差のうち入力処理を切り出す診断。

全判断についてlog probability、value、抽選、次のRNG、返却先が一致した。6組とも速度が上がり、対応差の中央値+12.95%、範囲+10.98～+14.76%。腕別中央値は3,405→3,836判断/秒。6回のホスト計時中央値は詰め込み50.56→22.67 ms、H2Dを含む時間115.74→60.11 ms、forward＋結果D2H 488.51→482.44 ms、抽選50.99→50.91 ms。固定入力では効果が入力準備と転送に集中した。 [同一入力の結果と再現コード](/mnt/gf_data/gfb-w8-compact-fixed-Lg6SrOMu/)

## 形状分布と選択規則

各収集のチェックポイント別診断から現行版、先行転送済み、過去版を分離する。有効行数を入力バンクの最小幅に丸めてC/Eと組にし、現行版の非先行転送グループを今回のGraphの対象母集団とする。世代境界 `u=2` で現行版と過去版が同じダイジェストになる旧記録は別集計とし、固定候補の選定、費用回収の試算、次更新の予測から外す。実機のshadowでは要求のepochで現行版を識別する。独立した前回の予備収集を固定候補の較正に用い、反復比較の収集はホールドアウトとする。候補の各群は一度だけGraphへ割り当て、同一C/Eの別幅で覆える群は追加paddingとGraph群時間の差を計算する。幅が合うGraphが2個ある場合にも短縮を二重加算しない。

固定1・2個と直前1・3収集の統計を使う適応1・2個を、同じ費用と容量の条件で比較する。適応は空きがあり、予測した短縮額が構築・退役費を上回るときだけ追加する。既にあるGraphは同じ物理スロットに保持し、形状統計の見直し自体では再captureしない。交換候補では追加・退役するGraphにだけ費用を付ける。物理寿命の感度分析は同じスロットで継続、世代評価で退役、毎更新再構築の3条件を使う。過去版の形状は将来の候補を見落とさないため集計し、現行版だけを対象とする初期試行の利益には加えない。

前回のB2・B8・B16・B32/C64/E16の費用に加え、頻度の高いB4/C64/E16、B2/C128/E16、B2/C2048/E16を追加候補にする。実測費用がない形状は件数と形状だけを報告し、利益には加えない。 [前回のGraph費用と生データ](/mnt/gf_data/gfb-w8-optimization-planning-c102ZCIF/)

### 実測した形状の費用と連続収集の試算

同じNativeバッチと同じ判断を、縮小済みEagerとGraphで再生した。短縮はパック、転送、forwardと結果フェンス、抽選を含む対象グループ当たりのホスト経過時間。VRAMは独立した実行スロット1個の追加poolと静的入力。表の構築費は固定再生の準備後に観測した最大で、初回の未準備Graphの費用は後述する。

| B×C×E | 短縮 ms／群 | 構築／退役 ms | 追加 MiB |
| --- | ---: | ---: | ---: |
| 2×64×16 | 0.933 | 31.38／2.39 | 2.13 |
| 4×64×16 | 0.794 | 16.77／3.06 | 22.26 |
| 8×64×16 | 0.890 | 7.90／3.56 | 22.51 |
| 16×64×16 | 0.804 | 9.66／3.72 | 25.03 |
| 32×64×16 | 0.763 | 26.73／3.18 | 26.05 |
| 2×128×16 | 0.852 | 7.96／3.15 | 22.15 |
| 2×2048×16 | 1.684 | 12.17／3.49 | 22.86 |

観測母集団は、較正1試行と対応比較のコンパクト側6試行で、版を識別できた現行・非先行転送9,565グループ、48,824判断。対象区間のEager採点のホスト計時和は41.073秒。別に、現行の先行転送済み1,582群、過去版の非先行転送805群、現行・過去版をダイジェストで区別できない非先行転送3,393群を記録した。下表のカバー率の分母は現行・非先行転送。判断の少ない大候補群は群数に比べて判断カバー率が小さい。

| 較正で選んだ固定Graph | 群数／判断数／Eager計時のカバー率 | 追加padding行 | 同時pool等 |
| --- | ---: | ---: | ---: |
| 1個、B2/C2048 | 13.2%／3.3%／16.9% | 928 | 22.9 MiB |
| 2個、B2/C2048とB2/C64 | 27.1%／7.1%／26.1% | 1,730 | 25.0 MiB |
| 3個、B2/C128を追加 | 34.9%／9.1%／31.2% | 2,222 | 47.1 MiB |
| 4個、B32/C64を追加 | 44.1%／50.6%／44.5% | 10,230 | 73.2 MiB |

4個のGraphを同じC/Eの小さい群にも広げて1群1割当で計上すると、カバー群は4,221→4,874、paddingは10,230→23,148行。この広幅ルートは数値と席の独立性を正式に満たした構成には含めない。

構築と退役を引いたホールドアウト6試行の試算中央値は、同じ領域を持つ固定1・2個で288／430 ms。世代評価で一度退役する感度分析で273／381 ms、毎更新再構築で241／282 ms。固定と同じ事前統計で開始して維持する適応は1・2個とも固定と同値。直前1／3収集から毎回交換候補を選ぶ適応は2個で338／344 ms、初期統計なしで埋める方式は236 msだった。比較は採点時間の試算であり、選択処理の時間と正式収集の速度は算入していない。

次に同一尺度で観測できた12収集の予測誤差は、直前1／最大3収集でB2/C2048が9.25／8.54群、B2/C64が49.00／36.71群、B32/C64が8.17／7.54群。最大3収集で誤差が減っても交換する利益は固定2個に届かなかった。これは記録した初期4更新での比較で、長期運転での分布変化の保証には使わない。
[形状原本・候補・費用試算](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/) · [6試行の集計](/mnt/gf_data/gfb-w8-eager-repeat-Xqxnc4an/shape-final.json)

### 重み更新とGraphの寿命

実機の同じTorch Moduleと保持中のB32 Graphに、実際の初期重みA、4更新後の世代snapshot B、Aを`load_state_dict(assign=False)`で順にコピーした。Parameter storageのアドレスとGraphの同一性を直接確認した。BではvalueがAから最大0.6102変化し、Aへ戻すとlog probability、probability、value、受理履歴、抽選、次RNGがAにビット単位で一致した。Graphが重みを固定値として保持せず、同じ物理領域への更新を読めることを確認した。 [A→B→A原本](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/route-isolation.json)

別の正式試行では評価worker 16・並列ペア上限256・100 seed、学習256試合×4更新・15,000採用判断で、世代評価、保存・封印、次のPPO、親終了後の最終D、cold auditまで完了した。Graphはshadowで動かし、PPOへ渡した全判断はEagerで生成した。各更新の比較対象は現行版の非先行転送28／34／40／41群、合計3,372判断。既存の先行転送群は75／75／79／90群。比較で抽選と次RNGの不一致、非有限値は0件。最大差はlog probability `4.77e-7`、value `3.58e-7`、履歴投影 `9.54e-7`。

公式試行のプロセスID・開始tick、モデル版、GraphとParameter storageの識別子を照合すると、現行版のParameter storageは`u=0,2`と`u=1,3`の2領域を使用した。Graphを1個だけ保持する試行では、`u=1,3`の収集前に現行の物理所有先が変わり、前のGraphを退役させた。同じ`u=1,3`の収集後にも評価前に退役した。このため実行経路上の世代間再利用は0回で、captureは4回。診断A→B→Aで成立した同一領域の再利用と、公開経路で観測した寿命の差が分かった。

追加VRAMは1個26.05 MiB。初回の構築は322.65 ms、残る3回は10.17～10.54 ms、退役3.09～5.11 ms。固定再生の0.763 ms／群を使うと、初回の構築・退役を回収するには約427群、温まった再構築では約19～21群。初回28群の収集だけで回収できる条件ではなかった。2つの物理領域に保持する仮定ではB32で約52.1 MiBを見込み、同じ領域を訪れる複数更新で初回費を償却できる。評価時の解放をやめて保持する方式のGPU容量・正式経路の純益は、今回のshadowからは立証されない。
[正式shadowの4更新、評価と監査](/mnt/gf_data/gfb-w8-graph-shadow-8odIoM1J/) · [プロセス・物理寿命を照合した集計](/mnt/gf_data/gfb-w8-graph-shadow-8odIoM1J/shadow-report.json)

### 席の独立性と代替経路

対象席の可視入力、履歴、重み、seedを固定し、別席・別試合の要求を変更した。B32の候補では他の要求数により16行Eagerから17行Graphに切り替わると、24件すべてでlog probability、value、受理履歴のいずれかが変わった。既存の16→17行Eager同士でも22件でvalueに丸め差があった。Graphを使う経路は出力に差が出る新しい分岐を追加する。抽選とRNGは全件一致したが、非公開入力による経路変更と結果への影響はSimulatorの共有推論契約では許容されない。正式試行で使用した回答と履歴更新はすべて既存Eagerが担当した。 [席を固定した実測](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/route-isolation.json) · [Simulatorの共有推論契約](../../../GodFieldSimurator/docs/spec/07-external-interfaces-adapters.md:917)

費用上位のB2/C2048、B2/C64、B2/C128は空き行を含む条件で同一入力のEagerとビット単位で異なる群があった。B4/C64では、2行Eager→3行Graph、3・4行のEagerへの退避、別席の入力と順序の変更、受理した履歴からの次判断を各24件照合し、今回の固定入力ではすべて一致した。既存記録で該当したのは624群／21収集、群あたり0.794 msで収集当たり平均約23.6 msの粗い短縮額。準備後の構築・退役は最大19.8 msで、1領域あたり22.3 MiB。正式経路の採用計時は行っていない。 [空き行の比較](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/route-shortlist-padded.json) · [B4の後続判断](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/route-b4-continuation.json)

別案はC64/E16を一律B32にそろえ、GraphでもEagerでも同じTorch演算を使う。対象126群・2,309判断に1,723 padding行を入れた。実際の先行転送記録51群のうち対象形状50群だけをEagerへ回した固定再生では、最適化済みEagerに対する所要時間の対応差中央値−7.36%（−8.76～−6.59%）。全群Graphの診断は−14.26%（−16.00～−9.17%）、固定幅Eagerだけでは+4.21%（+2.14～+19.42%）。canonical Eager、全群Graph、Graph＋先行転送相当Eagerは全2,681判断で同じlog probability、value、抽選と次RNGを返した。先行転送の実バッファの貸出・GPUとの重なり、正式収集のJournalとPPOはこの固定再生の範囲外。公開経路に組み込むには、非該当形状や容量不足時を含めた同じ数値契約と、2物理領域で約52.1 MiBのpoolを評価・PPOと共存させる条件の実証が要る。 [固定幅の対照とpadding](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/canonical-staging-retry/report.json)

## 既存タイムラインから分けた発行・待機

旧正式診断u=3の136採点分のCUPTIを同じ単調時計上のNativeキューと合わせた。満バッチがありGPUが無活動だった1,772.5 msのうち、採点担当のカーネル発行APIが368.5 ms、D2D・D2H・H2DのAPI区間が計約111.5 ms、そのほかH2D後の同期が28.3 ms、Native返却が29.7 ms。採点区間内のCUDA APIに入っていない時間が1,120.3 msで、残りの主な区間は採点担当の計時範囲外にある。それぞれ入れ子を取り除いた和集合で、GPUカーネル実行時間とは別。CUDA Graphはカーネルを一括発行する部分を減らし得る。Python側の入力準備と抽選、受理前の転送・同期は個別に計測する。 [旧正式診断のCUDA原本](/mnt/gf_data/gfb-w8-multimodel-diagnosis-3jY2UkZw/)

### 正式収集の追加CUPTIトレース

別の正式キャンペーンでコンパクト幅の`u=3`を記録し、Source、PPO、保存、最終D、終了監査まで通した。観測窓2,114.1 msのGPU活動は130.7 ms。無活動1,983.4 msのうち1,653.6 msにNativeのどれかのキューで幅32以上が待っていた。全キュー空は16.4 ms、一方だけ空は386.2 ms。一方だけ空の分類と満バッチの分類は重なり得る。

| 満バッチ待ち中のGPU無活動、排他的な区分 | 時間 | 窓内の回数 |
| --- | ---: | ---: |
| forward内のCUDA発行API外、Torchディスパッチを含む | 693.5 ms | 388 forward |
| カーネル発行API | 355.5 ms | 59,964 |
| 入力パック、H2D呼び出しとその後の同期、先行配置の待ち | 241.6 ms | 非先行303群、先行85群 |
| D2D・D2HのホストAPI、D2H後の同期 | 74.3 ms | D2D 4,837、D2H 388 |
| 抽選、回答組立・返却データ生成、Native返却 | 138.0 ms | 抽選3,652判断 |
| その他、計時区間外、帰属不能 | 150.7 ms | ― |

GPUデバイス上はカーネル112.3 ms、H2D 14.13 ms、D2H 0.46 ms。カーネルとの重なりはH2Dが9.5 µs、D2Hは観測0。GPU側の転送時間とホスト側の`.to()`やフェンスの待ちを分けた。GPUに処理を供給できなかった主区間は次のカーネルに到達するまでのホストforwardとCUDA発行。H2Dの総計を縮めても、先行配置やNativeの試合進行と重なる分、採点担当が残すCPU処理、入力分布の変化があるため壁時計への影響は小さくなり得る。

既存コードは入力の先行準備と、試合状態が交差しない一部のNative返却を先行させている。抽選の約100 msは次の準備との重なりを増やす候補だが、単一GPU上の別Streamを増やすだけでは主区間のホスト発行を短縮できない。先行転送は今回も演算との実際の重なりが小さく、従来の1・2 Stream対照でも安定した改善を確認できなかった。CPU前処理と前バッチの出力処理を独立させるin-flight案は、返却・抽選を重ねられる一方、履歴・返却の順序、GILやTensor寿命、追加VRAMの実証が必要。今回は経路を変更せず、CUPTIから削減できる上限と実測成果を区別した。ハードウェア内のSM占有率や帯域、Pythonの中でのTorchネイティブとGIL待ちの内訳は未測定。
[追加トレースと再現コマンド](/mnt/gf_data/gfb-w8-supply-breakdown-yLN4DxTF/) · [範囲を排他的に集計した原本](/mnt/gf_data/gfb-w8-supply-breakdown-yLN4DxTF/ready-gaps-final.jsonl)

## 検証と独立レビュー

| 条件 | 判定 | 証拠 |
| --- | --- | --- |
| Eager入力バンク縮小の固定入力、正式保存、SourceとPPO | PASS | 同一判断の数値とRNG。6組すべての腕で正式結果と終了監査を確認 |
| Eager入力バンク縮小の事前指定の速度条件 | FAIL | 混在`u=3`で1組遅く、全体壁時計の増減も混在 |
| 条件付きB32の席独立性 | FAIL | 対象席の入力を固定して他の要求で経路を切り替えると、24件で値または履歴が変化 |
| B32の重み交換とEagerが回答する正式shadow | PASS | 固定領域A→B→A。実機4収集、3,372判断、世代評価と最終D。正式shadowでGraph再利用は0回 |
| 適応候補の正式な採点、B4・一律B32の正式な採点・速度 | NOT RUN | 適応は試算で固定を上回らず、B4と一律B32は固定再生の実機試験まで実施 |
| 評価をまたいだGraph保持、GraphのRAM／ストレージ復帰、長期償却 | NOT RUN | 正式shadowは評価前に解放。長期間にわたる実際の同一スロット保持を観測していない |
| 追加Stream・複数バッチ所有の本実装 | N/A | 既存の比較と供給トレースを根拠に今回の対象から外した |

RTX 5070 Tiを接続した対象pytestは218件PASS、66件SKIP。SKIPは外部の指定Simulatorまたは既存の計測アーカイブが必要な既存ケース。実行されたCUDA試験と、別実行の正式shadow・固定入力実機試行の原本を確認した。Ruffと差分検査もPASS。 [実GPUのテストログ](/mnt/gf_data/gfb-w8-graph-shadow-8odIoM1J/targeted-pytest-cuda.log)

独立レビュー担当は`gpt-6.2-astra`（high）。Review 1・2を再利用し、選択と物理所有の追加判断をReview 2追加として照合した。Review 3は実行差分`7d1e6791e867f0252c0900209f0039ab6f4f840a442c4342a5406c1014dd7f53`、実GPUのshadowとcold audit、分離用の固定入力を読み、条件付きB32昇格を阻む重大指摘とB4の追加照合を提示した。B4下側境界・受理後の次判断を測定し、正式経路へは昇格しなかった。Review 4は固定入力と正式の性能を分け、事前条件、物理寿命、待ち時間、容量と代替方式を照合して既定維持を支持した。ホールドアウトは同じ設定とseedでの反復であり、B4の624群には較正を含み、ホールドアウト単体は535群／8,257群。長期に同じ物理領域を保持する方式の利益は引き続き未確定。 [レビュー記録](../superpowers/plans/2026-12-05-w8-inference-optimization.md#レビュー記録)

## 正式試行と再現に使う原本

| 原本 | 内容とコマンド |
| --- | --- |
| [正式Eager 6組](/mnt/gf_data/gfb-w8-eager-repeat-Xqxnc4an/) | `repeat-eager.sh`。隔離checkout `hpo-w8-compact-pilot` で `gf-bots hpo run --config <run>/formal/hpo.toml --mode fresh --progress plain` をAB・BAで実行。`repeat-report.py <原本>`が集計とcold auditを照合。各腕の実行設定、PythonとNativeの版、時間、`worktree.patch`が同じ場所にある。 |
| [固定入力のEager 6組](/mnt/gf_data/gfb-w8-compact-fixed-Lg6SrOMu/) | `run-compact-fixed.sh` と `compact-fixed-replay.py`。`fixed/batch-staging.json`と固定Nativeバッチは候補のGraph再生でも使用。 |
| [Graphの範囲と費用](/mnt/gf_data/gfb-w8-graph-qualification-fCDgj4vP/) | `replay-after-eager.sh`、`run-shortlist-padded.sh`、`run-b4-continuation.sh`、`run-canonical-staging-replay.sh`。保存したRaw・Numeric・checkpointのパスは各コマンドに記載。費用モデルは `python3 shape-study.py --eager-root <正式Eager> --calibration /mnt/gf_data/gfb-w8-compact-pilot-8b5bLXFv/compact --probe-root /mnt/gf_data/gfb-w8-optimization-planning-c102ZCIF --extra-probe <Graph原本>/extra-shapes/graph-probe.json`。 |
| [正式shadow](/mnt/gf_data/gfb-w8-graph-shadow-8odIoM1J/) | `run-shadow.sh`、`config-shadow.py`、`shadow-report.py`、`runtime.patch`、`runtime.sha256`。`GF_BOTS_W8_GRAPH=shadow GF_BOTS_W8_EAGER_BANKS=compact`。最終Dの成功とポリシー版・収集receipt・物理領域を終了後に照合。 |
| [CUDA活動と供給待ち](/mnt/gf_data/gfb-w8-supply-breakdown-yLN4DxTF/) | `run-stage-trace.sh`、`instrumentation.patch`、`cupti-ready-gaps.py <原本>`。`metrics/mm-batch-000003-*.{host,cuda}.json`、集計`ready-gaps-final.jsonl`。速度反復とは別プロセスで記録。 |

シェルの再現スクリプトは、原本の同名ファイルを`/tmp/gfb-w8-completion`へ置き、記録済みの隔離checkoutと既存のCUDA環境で実行する構成。ベンチマークは新規出力を作る。集計は原本を読み取るだけで再実行できる。最初のshadowは実際の`ModuleDict`が`.get()`を持たず、2回目のbindで失敗した。実Registryを使う回帰試験で再現し、Torchの所属検査と添字参照へ修正して、上記の正式試行を最初からやり直した。 [失敗を保存した試行](/mnt/gf_data/gfb-w8-graph-shadow-l8X2rzX5/campaign.log)
