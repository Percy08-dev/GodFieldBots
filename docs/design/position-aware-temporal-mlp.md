# Position-aware Event Pooling と Temporal MLP

旧 B/C/D の設計記録。現行の仕様は [Model5 共通並列ベース](model5-parallel-base.md) を参照。

実装前の設計を独立レビューで承認し、実装と照合して更新した。
実収集、再開、性能および採用判断は検証記録に記載する。

## モデルと入力契約

| 構成 | 識別 | 区間イベント | 意思決定主幹 |
| --- | --- | --- | --- |
| A | `mlp` version `4` | `gru` | 現在フレーム MLP |
| B | `mlp` version `5` | `position-mlp-pooling` | 現在フレーム MLP |
| C | `mlp` version `5` | `gru` | `temporal-mlp` |
| D | `mlp` version `5` | `position-mlp-pooling` | `temporal-mlp` |

Model5 は `event.kind` と `temporal.kind` を独立に選択する。W は
`temporal.window_size` で指定する。既定は D、W=8、隠れ幅192、
mixer 2層、dropout 0、IEEE FP32。窓は1、4、8、16、32を受け付ける。
現在フレーム MLP を選んだ場合は非活性な窓指定を正規化する。
Model4 は既存の closed descriptor と初期化・state_dict・optimizer
順序・実行レシピをそのまま使う。HPO6 の既定構造は Model4。
Model5 は明示的な固定構成の診断実行を入口とする。B は既存
`batched-torch-graph-v1`、C/D は `batched-torch-temporal-mlp-v1`。
後者は有限窓付き MLP 専用で、既存 sequence dispatcher を使い
canonical Rust Source を維持する。これらの実行指定は重みの
architecture identity と別に親実行へ記録する。

両版とも `participant-structured-v2` と corrected CardInstance レイアウト
を使う。比較は [ADR0079](../adr/0079-simulator-v3-direct-defense.md)
の Simulator API v3、catalog schema 2、revision
`997a0de59a456dd84699605c178f12ec74addf84` に固定する。各行は
Simulator §21.1 の本人の投影と同一 revision の atomic hints を用いる。
Rust が現行規則で得た候補 ID、表順、使用カードの順序と参照を維持する。
SequenceOptions、rejection、相手の private view、未来、RNG 状態は入力に含めない。
Journal、Replay、正式 Source には当時のフレーム原本を保ち、潜在特徴は保存しない。

~~~mermaid
flowchart LR
    S[状態・手札] --> F[共有フレーム符号化]
    E[本人の区間イベント] --> P[GRU または位置付き MLP Pooling] --> F
    G[既存の可視履歴集約] --> F
    F --> T[現在 MLP または本人の有限窓 Temporal MLP]
    T --> H[共有 Actor と Critic]
    S -->|現在の符号化カード| H
    C[現在の Rust 候補表] --> H
    H --> O[全候補の log softmax と状態価値]
~~~

## テンソル計算

イベント幅はレイアウトから取得する。既定では `[B,E,405]` に
`log1p(j)`、`log1p(E-1-j)`、`j/max(E-1,1)` を3列足す。
ここで E は各行の実長。共有 Linear + GELU で64幅にし、平均、
最大、末尾、4区分の平均と4個の区分存在フラグを射影する。
区分は `floor(4*j/E)`。集約の `7*64+4` 幅を64、32へ射影
する。最大は無効枠を除外し、空行で明示的にゼロへ戻す。
空区間の32幅は厳密にゼロ。通常経路では既存のパックから実長を
取得し、固定枠のテンソル演算と可変長パックで同じマスク付き
reduction を呼ぶ。E バケットやチャンクで切り捨てない。
候補との複合ピークはフレーム staging と各バッファの所有期間に
基づき見積もる。結果・勾配の独立参照計算はテストに置く。

既定フレームは `64+128+32+387=611` 幅。各フレームを共有線形
射影し、既存の `temporal.activation` を使う。窓は `[B,W,H]` と
`[B,W]` を使う。単一窓の中で
LayerNorm、時間軸 `Linear(W,W) → GELU → Linear(W,W)`、残差、
LayerNorm、特徴軸 `Linear(H,H) → GELU → Linear(H,H)`、残差の順。
有効マスクは窓入力、各 LayerNorm 後、各残差後に適用する。
各窓の末尾だけを `[B,H]` として読む。Actor に使うカードは
その末尾の18枠。候補特徴幅は既定26、出力は `[B,C]` と `[B]`。

## 所有権と再利用

| 領域と既存実装 | 利用構成 | 追加の境界と理由 |
| --- | --- | --- |
| `gf_models/structured_network.py` 状態、カード、手札、履歴集約 | A–D、既存 GRU/Transformer | 固定フレーム部と結合を直接呼ぶ。イベント要約と時間主幹だけを差し替える |
| 同ファイルのイベント符号化 | A、C、旧モデルが GRU、B/D が MLP | GRU のパック、固定枠、単一行分岐を維持。Pooling は新規、通常のカテゴリ変換を共有 |
| 同ファイルの時間主幹と heads | A–D、旧モデル | 既存 MLP/GRU/Transformer を維持。有限窓射影と mixer を追加し、既存の位置別カード射影、候補チャンク、全候補正規化、Critic を直接呼ぶ |
| `gf_models/rust_player_sequence.py`、`gf_models/rust_player.py` | C/D と既存 sequence | 同一の dispatcher、受理・退役 ticket、checkpoint publication と GPU admission を使う。投影済みフレームの W−1 件と provisional current を管理する |
| `gf_training/rust_ppo_rollout.py`、`hpo_update_planning.py`、`hpo_update_execution.py` | A–D | 既存の Source の (episode, decision) から直近窓と現在の候補を選ぶ。有限窓用の行参照だけを加え、既存の native pack と分割 staging を呼ぶ |
| PPO、GAE、Journal writer、HDD 公開、Replay、Source 監査 | A–D | 保存ペイロードと公開責任を共有。閉じたモデル記述子・重み形状・producer capability の検証を Python/Rust の版分岐に追加 |
| CUDA Graph、バッファ、H2D/D2H、抽選 | A–D | 既存の shape 計画、固定バンク、候補全体の正規化と抽選を使う。C/D は固定 W の窓入力を追加し、既存 Graph の計測済み pool 契約を越える形状には Eager を使用 |

履歴は同一 run/trial/game/seat/epoch/checkpoint の昇順の本人行。
新しい行を一時領域に射影し、Rust 原本 dispatcher が要求と
同一性を照合して結果を配送したときだけ cache を進める。
この通知は Simulator Act ACK より先に届く。Rust の
`player_runtime/game.rs` では配送後に同一のコマンドを送り、
成功した active ACK の次にのみ次回の観測を取得する。
拒否、タイムアウト、aborted/terminal はその席を退役するため、
Act が成立しなかった行から後続窓は作られない。HTTP の再送は
同一コマンドを再送し、推論をもう一度発行しない。
試合とサービスの退役は既存の ticket と failure owner に従う。
独立したチェックポイントは別の入力バンクと cache key を持つ。
席の checkpoint は作成時に固定する。進行中の席を新しい
checkpoint に差し替える入口は設けない。
Python scalar の `TemporalCache` も有限窓を使い、重み変更時は
既存の parameter version 照合で拒否する。再開は更新境界の
既存の手順で新しい試合から始める。

native GameSpec は有限窓席を内部の追加フィールドで明示する。
既存の MLP policy kind を維持し、予定済みの checkpoint に
対応する model descriptor と runtime selection から決める。
新しい席には sequence の退役 ticket を要求し、GRU/Transformer
の canonical Python Source 条件は引き続き適用する。有限窓付き
MLP 席だけは既存 MLP learner の native 行原本を同時に保存する。
CUDA 計画は実際の有限窓席と既存の再帰席を数え、予定が
物理同時席数を越える場合は物理同時席数を上限とする。

バッチの形は checkpoint、本人の E/C bucket、固定の B/W、
実行 dtype/device に従う。窓の実長は行内のマスクにだけ使う。
計測後の Model5 有限窓レシピでは候補の区分下限を64、正の
イベントの区分下限を16にそろえる。E=0 は独立で、Pooling の
空きバッチ行の最終イベント位置には `-1` を置く。
空き行の候補、イベント、窓は初期化済みの値を使い、応答に含めない。
固定 Graph を測る場合、過去の射影と窓マスクは固定入力として
リプレイ前に全値をコピーする。Graph のクローザーや過去の
cache に capture 時の席を保持しない。確定する射影は
静的出力の view から切り離す。現行の Graph は測定・照合済みの
構造と shape に限り、Model5 はまず同じバッチ経路で Eager を使う。

同時に保持する cache の上限は1席あたり
`4 * (W - 1) * H` バイトとし、Python の識別子・参照は既存の
席メタデータ枠に所属する。更新候補の一時射影は1行
`4 * H` バイト。受理待ちの旧窓と pending は重なるため
別に認め、確定時は新しい射影を所有し直して古い枠を解放する。
グループ入力の `4 * B * W * H + B * W` と mixer 用の
残差、正規化、二つの Linear 中間値は group scratch。
学習では各 mixer block で backward まで保持する norm と
Linear/GELU の入力を見積もる。現行 GRU scratch は C だけが
継承する。Pooling にはイベント入力+位置の結合、埋め込み、
マスク、bucket reduce 中間値、射影、backward まで残る入力
を計上し、最大テンソルも照合する。固定フレーム、イベント、
窓および候補の共存期間は従来の phase 別見積もりを使う。

学習時、物理ミニバッチ内で (episode, position) が同じフレームは
一度だけ符号化する。各窓では左 PAD を専用ゼロ行へ割り当て、
現在位置を固定する。学習の gather は同じ
graph 内にあり、共有フレームの勾配は各窓の寄与を合計する。
計画時に確定したユニーク行の順序、staging チャンク、窓の
gather map を executor がそのまま使う。native Source の選択済み
endpoint から同じ episode の predecessor を導出する。
フレーム用 pack だけが選択前の履歴行を読める機能を加え、
候補と PPO vectors 用 pack は選択済み endpoint に限定する。
範囲、episode と W の照合を既存 native Source 所有者に残し、
学習経路には追加の候補・報酬を渡さない。
サイズで分割した場合も論理ミニバッチ、loss 分母、clip と
Adam の順序を維持する。現行の再帰モデルの TBPTT と shared-prefix
経路を維持し、C/D の窓は全フレームに勾配を流す。

Python/Rust で正規化済み Model5 記述子、最終の named parameter
shape と architecture identity を照合し、run、Source と
checkpoint の外側の版は同じ記述子と突合する。
現行 Model4 capability は履歴の再開経路用に維持し、Model5 の
利用は追加の native capability によって開始前に確認する。
Journal/Replay/数値配列の schema と policy label の照合方式は
既存の保存経路で処理する。Model4 の old run・checkpoint の
既存 descriptor、ファイル hash と再開条件を維持する。

## 実行と採否

1. Model4 の state_dict と生の設定、候補分布、PPO 更新、再開を
   既存の回帰試験と最適化済み対照で照合する。
2. イベント・窓の独立参照、空行と左 PAD、4096イベント、窓境界、
   過去フレームへの勾配、再試行・重み変更、全候補分布を検証する。
3. A/B/C/D の固定入力から、同一重みの参照と最適化の出力・勾配・
   optimizer step、CPU/CUDA、Eager/Graph、単独/バッチを確認する。
4. seed 17、幅192、batch 32、形成待ち1ms、実同時256試合を
   基準とし、通常の収集から保存、正式 Source、PPO、公開まで
   各3回を目安に再計測する。測定時の起動・Graph 費用と warm
   実行を分け、受理・保存を省いた診断は別の観測値にする。
5. 同じ意思決定数と同じ実時間で評価条件・席・seedを揃えて
   Heuristic / Refresh と評価する。評価の不確実性と使用した
   チェックポイント、測定していない領域を記録する。

候補 Graph の追加、学習幅32、GPU上の事前展開、イベント直パック、
Inductor は当該フローを測り、効果が固有に確認できた場合に再評価する。
速度・メモリ・品質、回帰試験と独立レビューの証拠が揃うまで、
Model5 の通常経路既定化や HPO 資格化は保留する。

## 追加検証計画

前回の比較は Bots `a4ee1be` に作業ツリー上の Model5 と
ADR0076/0077 を重ねた状態で行った。原本、初期重み、環境は
`/mnt/gf_data/model5-temporal-mlp` の監査記録に紐付く。
継続作業ではこれを開始点として保存し、追加計測は
`/mnt/gf_data/model5-followup` に置く。収集は引き続き
Simulator `997a0de59a456dd84699605c178f12ec74addf84` と API v3、
seed 17、幅192、W=8、固定枠32、形成待ち1ms、4 epoch、論理
minibatch 64、256試合自然終了を比較の基準とする。

| 検証 | 経路と採用条件 |
| --- | --- |
| 固定入力推論 | 保存済み A の Numeric8 から候補・イベントと本人の履歴を再生し、同じ順序・区分・幅で A–D を比較。ウォーム反復と別の CUDA events を採取する |
| 固定 Source PPO | A の同じ Numeric8 の全選択行、記録された行動と advantage/target を固定。各構成の凍結した初期重みで旧 log-prob と value を再計算し、同じ seed・シャッフル・epoch・step 数で計測する。既存の計画、テンソル pack、採点、loss、backward と Adam を呼ぶ。保存済み配列は読み取りのみ。診断に Source 認証や世代公開を与えず、Python 側の pack と live Rust staging の差を報告する |
| 推論 Graph | C64/E16/B32 から既存の Graph オーナーを使って計測する。B は区間0の初期値を現行 Eager に合わせる。C/D の履歴は明示的な固定枠入力に格納し、参加者キャッシュの更新と出力の所有は replay の外側に置く。過去の捕捉値が次の行に残らないことと、Eager の全候補採点・抽選との整合を調べる |
| 学習 Graph | 既存の更新単位の幅16固定フレーム prefix を使う。1回の forward に対する backward が終わってから次の入力を書き、初期 grad の alias 解除、pool の実測と退役を確認する。複数の history chunk が同じ静的出力を同時に保持する場合は Eager。複数 Adam step と固定 Source 全体で照合する |
| 追加最適化と W | 本人の履歴再利用と学習時の unique frame 数、E/C/T/B、Graph hit、CPU/GPU staging を計測。改善が得られる箇所に限定して共有経路を拡張する。W=4/8/16 の測定を分け、品質評価は対応する初期重みから行う |
| 実収集と品質 | 既存 HPO6 の収集・正式 Source・保存・評価を使用する。評価の同時枠だけを任意に指定する案を審査し、既存 fresh-worker 容量判定をそのまま適用する。4比較構成の共通の候補は幅8。評価 seed と両席・総試合数を固定し、学習判断数と累計学習時間の両方を保存する。最初の実評価を確認し、10更新を目安に比較可能な checkpoint を取得する |

固定 Source 診断の重みはディスクに発行せず、対戦評価に渡さない。
Graph は固定形状の数値資格、実運用での呼び出し、運用全体の改善を
別々に判定する。診断用 Graph だけが使ったプールやボトルネックを
通常集計に混ぜない。通常時の fallback、候補・イベント上限、
本人だけの履歴、Model4 の設定と過去成果物の読取互換を維持する。
各比較はなるべく3回、環境と結果を保存し、制約で完了しなかった
項目は [検証記録](../verification/position-aware-temporal-mlp.md) に残す。

最初の対戦比較は学習 seed 17、各方策自身の rollout から正確に
10,000判断を使う。評価は既定の検証 seed 順の最初の50組を
Heuristic と両席で実行する。初期と1/2/3更新の checkpoint、
最終判断数の checkpoint を評価する。時間比較は収集開始から
保存公開までの更新区間の和65秒を共通上限とし、その時点までに
公開した最新の評価済み checkpoint を採る。次の checkpoint
の実績も記録し、評価・休止・起動時間は学習予算に加えない。
A の既存 outside-control は比較から外し、宣言内の幅192を使う。
これは単一 seed の短期比較で、複数 seed と10/25/50更新を
使う長期の採否判定は別段階とする。

### 実収集 Graph の検証候補

固定入力の98/162バッチで B/C/D の Graph が有効で、全合法候補
の log-prob、value、抽選結果と RNG state が Eager と一致した。
実収集の候補は RTX 5070 Ti、既定の幅192、固定 C64/E16/B32、
C/D は W8 に限定する。B は既存の明示 Graph selector を使う。
C/D の既存の有限窓 selector では、測定済みプロファイルに限り
同じ収集単位の Graph オーナーで capture する。

Graph の identity と寿命は当該収集の checkpoint、geometry、
モデル構造、dtype/device、有限窓に従う。固定入力枠は既存 pack と
本人の prior/mask。padding も含めて毎回全枠を上書きする。
provisional current は Graph が返した view を独立 storage に
複製してから受理通知へ渡す。capture 内に dispatch、席所有、
受理処理、設定分岐を持たせない。

収集の cache/pending 予約を維持し、その後の物理・モデル予算に
計測済み Graph pool と static roots、同時に生存しうる Eager、
scalar fallback、replay temporary を収める。未計測構造や
容量不足は従来の Eager 扱い。成功時はゲームとサービスの通常の
退役を待って既存の fence・退役を使う。失敗時には当該 graph と
参照を既存 device failure owner に保持する。
幅16学習 Graph は同じ Source の計測で値・勾配・Adam と実際の
適用率を確認し、利益を示した経路に限り別途採用判断する。

固定 Source 全体の幅16 prefix は、B が433/927 replay で
13.567→12.176秒、D が9/927 replay で14.600→14.802秒だった。
B の実収集候補は計測と同一の Model5 イベント Pooling・現在
MLP プロファイルだけとし、既存 `PackedHpoFrameGraph` の
予約、更新所有、再計算と勾配保存を使う。通常の native 更新で
実測した replay 数と更新時間を収集診断に記録する。
C/D の学習 Graph は既定の Eager に置く。

### 評価監査のメモリ寿命

幅8の A では全100試合を保存した後、全候補・Journal の
独立監査が12 GiBの容量判定で停止した。途中の100試合パネルと
GPU 退役は別に確認済み。評価は最終的に manifest と照合証拠を
使うが、共通監査が全試合の復号済みフレーム・候補をオブジェクト
として保持していた。GPU またはパネル数の上限を増やさず対応する。

独立 pool を持つ Eval6 の読み取りだけで、既存の1試合の照合を
関数境界で完了し、復号済みの両席を持ち出さない。候補列、
Journal、Replay、結果、両席一致、全原本照合は維持する。
各試合境界で既存の `retire_decoded` を使い、ファイル同一性、
manifest、report、参照された列名と診断メタデータの持続量を
同じ予算に残す。既存の学習・データセットの行を返す経路と
他者 pool を借りる監査は変えない。旧実行の受領証を新規発行
せず、公開済み原本の独立再監査と以降の通常評価を行う。

### native PPO の計画と原本ビューの退役

最初の D Graph 再開では G2 の数値・更新・保存に到達し、推論
サービスと GPU は退役したが、native recording が52,711,738 B
残ったため終了検査が拒否した。物理グループを細分化する
`_packed_mlp_groups` のローカル再帰関数が自分自身と
原本の NumPy view を含む endpoint を循環参照する。
Python の参照カウントで直ちに退役する形にし、左・右の順序、
形状、容量判定、学習数値は維持する。GC 無効下での寿命を
確認し、新規の通常収集・保存・再開で標準監査を行う。

## 主幹簡略化と PPO 入力の再利用

優先順位は仕様と PPO の正当性、GPU の実行時間、演算経路の単純さ、
容量、コード再利用の順とする。区間・カード・候補の意味と保存契約を共有し、
構成ごとの物理配置は実測に応じて選ぶ。前回の固定 PPO では D が窓内 57,080 件を
55,837 回にまとめた。B の 10,484 回に対する比は 5.33 倍で、主幹の演算と別に
確認する。Mixer の `transpose` 自体は stride を変える view で、後段の Linear が
どこで実体化するかは演算トレースで確認する。

| 構成 | 識別 | 窓入力・主幹 |
| --- | --- | --- |
| E | `mlp` 版 `5`、`temporal.kind = "flatten-temporal-mlp"` | `[B,W,F]` を一度だけ mask して `[B,W*F]` に平坦化。`Linear → ReLU → Linear → ReLU` で `[B,H]` |
| F | `mlp` 版 `5`、`temporal.kind = "linear-compressed-temporal-mlp"` | `[2,W]` のバイアスなし時間方向線形射影を各特徴へ共有し `[B,2,F]`。`[B,2*F] → Linear → ReLU → Linear → ReLU` |

両構成は `position-mlp-pooling` を使い、初期比較を `W=8`、`H=192`、
2 層、ReLU とする。`F` は符号化後の盤面・手札・イベント要約・履歴集約の結合幅。
E はフレームごとの射影を省き、最初の Linear に各位置の特徴射影を持たせる。
別のフレーム射影を置く方式はパラメータとキャッシュ幅を減らす一方、表現を制限し
Linear と活性化を追加するため、短い GPU 診断で直接平坦化と比較する。
F の時間行列は位置ごとに学習可能で、現在枠を含む。後段の最初の Linear と
合成可能だが、学習中の合成は大きい重みの再生成を要するため、初期構成は factorized
のまま使う。両式は左 padding をゼロ化してから適用し、現在枠は末尾に置く。
E/F の構造差は等価最適化の結果と区別する。G の追加はイベント計測の結果で判断する。

E/F のモデル記述子とパラメータ形状を Python と Rust の閉じた検証へ追加する。
A–D の既定、設定、ハッシュ、形状、初期化順序は維持し、E/F の識別には既存の
記述子ハッシュを使う。入力・履歴の契約は `participant-structured-v2` および
`batched-torch-temporal-mlp-v1` を使う。原本や永続化の形式、Simulator との
やり取り、正規の候補、Actor/Critic、PPO は共有する。E/F のフレーム出力は
フレームの結合幅 `F`。履歴キャッシュ、Graph 固定枠、PPO 作業領域、
Python と Rust の容量証明をその幅に合わせ、パラメータ・Adam の増加も計上する。
Rust の既存 Model5 能力は保持し、新記述子を要求する場合の能力を別に宣言する。

履歴の確定は同一世代、試合、本人の既存受理 ticket に従う。過去フレームの
状態・手札・イベントを当時の入力から符号化し、推論の有限窓では各確定フレームの
結合ベクトルを再利用する。PPO では物理グループ内の固有行を現在の重みで一度
符号化し、窓をインデックス参照する。論理ミニバッチ全体の追加重複排除は、
同じ順序と候補・勾配を維持しながら増える活性化寿命を既存容量で扱える場合に比較する。
Block Shuffle は更新規則を変えるため、現行の固定 PPO 比較には用いない。

B の入力計測では事前に固定できる原本、候補参照、マスク、PPO ベクトル、
グループ計画を対象とし、重み依存の中間結果は同一 backward にのみ保持する。
同じ記録行動、シャッフル、4 epochs、ミニバッチ、optimizer step を固定し、
各構成の G0 で old log-prob を付け直す。診断に世代公開の権限は与えない。
CPU 事前構築、pinned、GPU 常駐、固定枠 Graph との併用を比較し、準備・転送・
退役も費用に含める。全グループを即時キャッシュする実験は同一診断の上限を記録する。
採用候補は原本照合と明示的な寿命・所有権を満たし、正規 Native Source と既存容量を
通過するものに限る。イベントの位置や区分を再利用する場合も時系列と全件数を保持する。

同じ固定テープ・Source と256自然終了の正規収集で比較する。A/B/D/E/F の
同じ入力条件で演算グラフを記録し、Actor/Critic への最長依存パス、Linear の形状、
LayerNorm、mask、view、copy を比較する。オペレータ数と GPU カーネル数は別に採取する。
Graph は既存形状・owner の診断から開始し、数値、割当、予約、退役、実運用の短縮を
確認した構成だけを実行プロファイルに加える。Eager fallback は全イベント、
全候補、履歴を処理する。等価変更は loss、勾配、Adam、重み、抽選と RNG を比較する。
新構造では Reference/Eager/Graph および固定重みでの ratio、因果性、全候補正規化、
標準 Source 監査、公開・再開を検証する。HPO 実行資格は通常採用から独立し、
現行の資格要件を満たした構成だけに付ける。構成ごとの調整前の対戦勝率は今回の採否に使わない。

実装では F の時間圧縮に、バッチ方向を `expand` した `bmm` を使う。
ランク2×3の `matmul` が作るフル窓と圧縮結果の実コピーを除いた。
学習時の分割経路は各チャンクから現在 Actor に必要な行だけを選ぶ。
旧経路の履歴カード全面結合を除き、複数チャンクの結合フレームと
端点インデックスの容量を実行前に確認する。
[実測・採否・再現手順](../verification/model5-simplified-temporal-trunks.md)

### HPO6 の固定アーキテクチャ探索

追加設計。現行 Model5 の CLI は空の探索空間と1試行だけを許可するため、
`training.epochs=4` を固定するだけでも設定が拒否された。
各構成を独立に調整できるよう、明示選択された Model5 の HPO6 で
既存の `training.*` 探索軸を使えるようにする。試行数、sampler、
条件付き探索、容量、予算、監査、資格は既存 HPO6 の検証を通す。
モデル記述子を変える `model.*` 軸は閉じる。W や主幹が異なる設定は
構成ごとに別 study を作る。`materialize_hpo_run` が model の完全一致を
検証する契約を使い、checkpoints、Source や評価の所有権を変えない。
既存の空空間・1試行の正規化値は同じとし、モデル別の設定許容幅変更も行わない。

機能試験では Model5 の有効な学習設定を提案に変換して materialize し、
モデル定義が固定されることを確認する。GPU実機の小さい1試行で
自分の rollout、終端評価1ペア、両 GPU 退役、Source 検証、Optuna COMPLETE
の連鎖を確認する。ここでの実行確認と、通常採用・大規模探索・対戦優劣の
判断は別とする。
