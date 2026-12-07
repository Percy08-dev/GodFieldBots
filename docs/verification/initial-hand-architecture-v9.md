# Model5 v9の初期手札予測におけるカード共有と相互作用

[初期手札の基準実験](initial-hand-outcome-v9.md)と
[カード行列の実験](initial-hand-matrix-v9.md)を引き継ぐ。
カードごとに重みを共有すること、手札の順列不変性、手札内・手札間のペア処理、
および既存のロジスティック回帰に対する非線形補正を比較する。

**共有カード処理で前回のFlatten MLPは改善した。終端報酬の予測では、
調整済みCountロジスティックを明確に上回る構成は確認できなかった。**
Residual Pairwiseは旧TestのLog Lossを0.00101改善し、報酬MSEと
残差分散は基準とほぼ同じだった。

## データと情報境界

保存済みのD1を使用する。両席で実行された方策が一致した試合を対象に、
収集時のrevision 0で観測した両席の手札を使う。通常時の初期手札は各9枚で、
重複する定義も別々のカード行として保持する。

| Train | Validation | 旧Test |
| ---: | ---: | ---: |
| 更新1〜800、54,546試合 | 更新801〜900、6,464試合 | 更新901〜1,000、6,464試合 |

旧Testの行番号、勝敗、Seedグループ、世代を先行実験の保存予測と照合する。
学習時は両視点を用い、評価はP1の1予測を1試合として扱う。
Game ID、GameSeed、方策ID、世代、途中状態はモデル入力から外した。
GameSeedと席交換ペアのグループを保ったまま、分割や少量学習の抽出を行う。

入力は前回の `[B, 2, 9, n]` と初期状態 `[B, 22]`。
Staticは136次元、全TrainのIDは237、Fullは373次元。IDの語彙は
学習に使う各部分集合から作る。静的属性は保存済みの `public-ja-v4`
（schema 2、[前回の定義と制約](initial-hand-matrix-v9.md#カード定義の出所)）から生成する。
成果物に固定する入力の指紋は以下のとおり。

- 抽出データのSHA-256 `4ecc731224aa6ba85551d44218625aead7bfb71eac1ce0cd41758913ee23ec05`
- 公開カタログの正規化本文SHA-256 `c27c3341dcb0dfdf998322071641c32e9b5f22c8651427ab81a1a49fcb15cb27`
- Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、ルール `true-match-1v1-v3`

既存のPPO runは1本で、旧Testは先行する2回の検証で参照済み。
今回はValidationだけでモデル設定を選び、固定後に旧Testを比較に使う。
採用判断に使う独立データは今後の課題となる。

## 比較手順

| 方式 | カードを扱う処理 |
| --- | --- |
| A 基準 | 保存済みのCountロジスティック、Count MLP、Matrix-Full、順序ランダム化学習。Countロジスティックの正則化を追加比較 |
| B Shared＋Flatten | 18行に同じCard MLPを適用し、各カードの埋め込みを原本順に連結 |
| C Deep Sets | 共有Card MLPの非線形出力を席ごとに合計し、役割の異なる2つの表現を連結 |
| D Pairwise | 各カードを変換し、手札内の36組を各席、手札間の81組を役割付きで評価。ペアの処理後に種類ごとに集約 |
| E Residual Pairwise | Trainで適合した固定Countロジスティックのlogitに、ペアネットのlogitを加算 |
| F Set Transformer | 2席の所属を持つ18トークンを位置埋め込みなしのAttentionで処理し、席別に集約 |

Dの手札内ペアは異なる行番号の組 `i < j`。同じ定義の別カードも含む。
同一手札でのペア入力には埋め込みの和、絶対差、積を使う。
手札間の入力は自分、相手、両者の埋め込みの積で、役割を区別する。
両方式とも2層のペアMLPで処理した後に種類別の平均を取り、カード単体の
席別の和と初期状態を連結する。C・Dの各条件は、
ペアなし、手札内のみ、手札間のみ、両方を比較するために用意する。
Eは補正の最終層を0で初期化し、加算直後のSoftmaxが基準と一致することを検証する。
基準の正則化の選択にValidationを使い、係数の学習にはTrainを用いる。

共有Card MLPは2層の全結合＋ReLU。予測ヘッドの隠れ幅は64、出力は
負・分・勝の3logit。Fは席埋め込みを加えた統合18トークンを1層・4ヘッドで処理し、
中間幅はカード埋め込み幅の2倍。学習はAdamW、バッチ512、最大14エポックで、
最良Validationから3エポック改善がなければ終了した。Eだけは分類損失に
補正logitの二乗平均の0.05倍を加え、初期の補正なしも選択対象に含める。

| 設定 | カード埋め込み幅 | 学習率 | Weight Decay | Dropout |
| --- | ---: | ---: | ---: | ---: |
| Compact | 16 | 0.002 | 0.01 | 0.10 |
| Wider | 32 | 0.0015 | 0.03 | 0.15 |

ロジスティック回帰のL2係数候補は0.0001、0.001、0.01、0.03、0.1。
B〜Eには同じ2設定、FにはCompactのみを使う。

モデル選択の主指標はValidationのMulticlass Log Loss。
完全に一致するときは終端報酬MSEで決め、各候補のMSEも記録する。
Testの結果による選択は行わない。B〜EのValidationを先に測り、
Fは軽量構成で続ける。主比較はStatic、特徴量比較はValidationで選んだ候補に限る。
追加のseed、少量条件、時間分割では語彙と必要なロジスティック係数を
その学習区間だけから作る。

評価には3クラスの確率を用い、Brierはクラス別二乗誤差の和の試合平均、
ROC-AUCはクラス別OvRの単純平均。終端報酬は勝・分・負の順に+1、0、−1。
期待報酬は `P(勝) − P(負)`、残差は実測報酬との差、残差分散削減率は
`1 − Var(残差) / Var(報酬)`。対応付き信頼区間は世代内で同一Seedをまとめて
再抽出し、更新単位の再抽出でも感度を調べる。

## 全量Trainと旧Test

ロジスティック回帰は、全量では前回と同じL2係数0.001を選び、
保存予測と一致した。主候補のうちValidation Log Lossが最小だったのは
Deep SetsのStatic（0.77034、報酬MSE 0.91461）。
同じValidationでロジスティックは0.77123、0.91352、Residualは
0.77077、0.91348。候補の選択は事前の基準どおりLog Lossで行った。
候補・エポックと保存モデルの目録SHA-256を固定してから、
前回の旧Test予測を読み込んだ。

| 方式 | パラメータ数 | 旧Test Log Loss ↓ | Brier ↓ | 報酬MSE ↓ | 残差平均 | 残差分散削減率 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Countロジスティック | 1,491 | 0.76270 | 0.49458 | 0.90988 | −0.01332 | 6.43% |
| Count MLP | 72,067 | 0.76620 | 0.49690 | 0.91445 | +0.00398 | 5.95% |
| Matrix-Full原本順 | 870,787 | 0.77187 | 0.50199 | 0.92429 | −0.00392 | 4.94% |
| Matrix-Static原本順 | 324,739 | 0.77174 | 0.50234 | 0.92523 | −0.00159 | 4.84% |
| Matrix-Fullランダム化 | 870,787 | 0.76804 | 0.49920 | 0.91905 | −0.02875 | 5.56% |
| Shared＋Flatten | 43,971 | 0.76246 | 0.49522 | 0.91172 | −0.01038 | 6.24% |
| **Deep Sets** | 11,203 | **0.76153** | 0.49474 | 0.91096 | −0.01303 | 6.32% |
| Pairwise両方 | 17,923 | 0.76160 | 0.49496 | 0.91144 | −0.00630 | 6.26% |
| Residual Pairwise | 8,643＋固定1,491 | 0.76169 | 0.49433 | 0.90985 | −0.01104 | 6.43% |
| Set Transformer | 8,435 | 0.76220 | 0.49491 | 0.91108 | −0.01264 | 6.31% |

表の新規モデルは、すべて主入力のStatic。前回の順序8通り平均は旧Test
Log Loss 0.76481で、保存集計を参照した。クラス別較正、Accuracy、
Balanced Accuracy、Macro-F1、ROC-AUC、混同行列は結果JSONに含めた。
Deep SetsのAccuracyは58.66%、Macro OvR AUCは0.63736。
上位クラスECEは0.00806、クラス平均ECEは0.00982だった。

| 比較 | Log Loss差 | Seedベース95% CI | 報酬MSE差の95% CI |
| --- | ---: | ---: | ---: |
| Shared＋Flatten − 旧Matrix-Full | −0.00941 | [−0.01325, −0.00547] | [−0.01867, −0.00589] |
| Shared＋Flatten − 同じStaticの旧Matrix | −0.00928 | [−0.01302, −0.00590] | [−0.01912, −0.00798] |
| Shared＋Flatten − 旧Matrix-Fullランダム化 | −0.00557 | [−0.00923, −0.00191] | [−0.01283, −0.00218] |
| Deep Sets − Shared＋Flatten | −0.00094 | [−0.00267, +0.00091] | [−0.00353, +0.00196] |
| Deep Sets − Countロジスティック | −0.00118 | [−0.00373, +0.00158] | [−0.00218, +0.00481] |
| D 手札内だけ − Deep Sets | +0.00041 | [−0.00066, +0.00146] | [−0.00061, +0.00249] |
| D 手札間だけ − Deep Sets | +0.00119 | [−0.00034, +0.00276] | [+0.00047, +0.00554] |
| D 両方 − Deep Sets | +0.00007 | [−0.00128, +0.00134] | [−0.00149, +0.00240] |
| Residual Pairwise − Countロジスティック | −0.00101 | [−0.00184, −0.00019] | [−0.00027, +0.00019] |

更新単位の感度分析で、ResidualのLog Loss差は[−0.00188, −0.00013]。
同じ比較の報酬MSE差は−0.000034、区間は[−0.000246, +0.000151]だった。
Deep SetsのLog Loss差は更新単位でも[−0.00375, +0.00149]。
同じrun・学習済みモデルに条件付けた区間であり、独立PPO run間の変動は含まない。

Shared＋Flattenは旧行列モデルより少ないパラメータで学習し、Validationの
最良点が前回の2エポックから7に延びた。同じStatic入力でも差がある。
比較には構造、モデル容量、学習条件の違いが残る。Deep Setsでは
エポック7から10にかけてTrain Log Lossが0.74484から0.74408に改善した一方、
Validationは0.77034から0.77200に悪化した。共有・集約後にも過学習は残った。
Dの同設定Ablationでは単体カードのみのCが最良で、手札内・手札間の
どちらにも追加価値を確認できなかった。
Fは精度の上積みを示さず、検討は事前に定めた軽量構成で終了した。

### 特徴量と相対的に希少なカード

| モデル | ID | Static | Full |
| --- | ---: | ---: | ---: |
| Deep Sets | 0.76476 | 0.76153 | 0.76125 |
| Residual Pairwise | 0.76270 | 0.76169 | 0.76270 |

表は旧TestのLog Loss。Deep SetsのStatic−IDは−0.00323
[−0.00594, −0.00027]、Full−Staticは−0.00027 [−0.00207, +0.00151]。
ResidualのIDとFullではValidationが補正なしのエポック0を選んだ。
この3特徴量比較はValidation上位の2構造を対象としている。

希少は従来どおりTrainの出現数で下位10%に当たる24定義（1,911枚以下）。
初期手札にいずれかを含む3,744試合では、Countロジスティック0.76131、
Deep Sets 0.76112、Residual 0.76140。Seedをまとめた各差の区間はゼロを含んだ。
全量Trainで未出現の定義は旧Testになく、未知カードへの汎化は測れない。

### 順列不変性と視点反転

| モデル | 同じ手札を行置換した平均TV | 行置換p95 TV | 両席を反転した平均TV |
| --- | ---: | ---: | ---: |
| 旧Matrix-Full | 0.06779 | 0.16624 | 0.03730 |
| Shared＋Flatten | 0.02587 | 0.06530 | 0.01076 |
| Deep Sets | 1.33e−8 | 4.75e−8 | 0.00656 |
| Pairwise両方 | 1.33e−8 | 4.84e−8 | 0.00894 |
| Residual Pairwise | 1.02e−10 | 0 | 0.00268 |
| Set Transformer | 1.41e−8 | 4.66e−8 | 0.00945 |

3クラスの全変動距離を8通りの行置換で測った。C〜Fの最大絶対確率差は
1.79e−7以下で、許容差2e−5を満たした。これは同じカードを予測器へ入れた
場合の一致で、Simulatorや運用中の方策の行順感度は残り得る。

Deep Setsの両視点を別々に推論し、勝・負を反転して確率を平均すると、
視点反転TVは0、Log Lossは0.76163になった。1回推論との差は
+0.00010 [−0.00012, +0.00032]で、対称性の改善と試合予測の改善を区別する。

### スコア帯と較正

Deep Setsの `P(勝)+0.5P(分)`。実測は勝1、分0.5、負0。

| 予測スコア帯 | 試合 | 平均予測 | 平均実測と95% CI | 残差分散 |
| --- | ---: | ---: | ---: | ---: |
| 0.0–0.1 | 0 | — | — | — |
| 0.1–0.2 | 46 | 0.173 | 0.174 [0.087, 0.283] | 0.570 |
| 0.2–0.3 | 390 | 0.263 | 0.300 [0.255, 0.342] | 0.804 |
| 0.3–0.4 | 906 | 0.355 | 0.345 [0.312, 0.379] | 0.872 |
| 0.4–0.5 | 1,818 | 0.454 | 0.444 [0.419, 0.468] | 0.952 |
| 0.5–0.6 | 1,876 | 0.546 | 0.540 [0.518, 0.562] | 0.965 |
| 0.6–0.7 | 986 | 0.644 | 0.639 [0.607, 0.671] | 0.886 |
| 0.7–0.8 | 366 | 0.741 | 0.709 [0.663, 0.754] | 0.806 |
| 0.8–0.9 | 74 | 0.828 | 0.824 [0.730, 0.905] | 0.579 |
| 0.9–1.0 | 2 | 0.913 | 1.000（1 Seed） | 0.000 |

スコアは実測とともに上昇する。最上位の2試合は同一Seedであり、最下位は
0試合だった。極端な帯で基準以上に識別できたという根拠はない。
各モデルの帯別勝・分・負の比率と残差の区間は結果JSONに収録した。

## 初期化seedとTrain内の時間分割

| 初期化seed | Deep Sets Log Loss | Deep Sets 報酬MSE | Residual Log Loss | Residual 報酬MSE |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 0.761526 | 0.910959 | 0.761694 | 0.909847 |
| 29 | 0.762477 | 0.912990 | 0.762638 | 0.909960 |
| 41 | 0.762103 | 0.911765 | 0.761727 | 0.909658 |

Deep SetsのLog Lossは3 seedで基準より小さい点推定だったが、いずれも
Seedグループの差の区間はゼロを含んだ。ResidualのLog Lossも3 seedで改善方向で、
seed 17・41の区間はゼロを含まず、seed 29は含んだ。報酬MSEは3 seedとも
区間がゼロを含む。Residualのseed 17で補正logitのクラス方向中心化RMSは
0.04778、試合ごとの最大絶対値のp95は0.03267。大半の補正は小さい。

Train期間内で学習、Validation、評価を時系列で分け直し、選択済みDeep Setsの
構造を固定した補助結果も得た。各区間で基準の係数と語彙を学習し直した。

| Train | Validation | 評価 | Count調整済み Log Loss | Deep Sets Log Loss | 報酬MSE差 |
| --- | --- | --- | ---: | ---: | ---: |
| 1–350 | 351–400 | 401–500 | 0.75065 | 0.74890 | +0.00017 |
| 1–600 | 601–650 | 651–750 | 0.75923 | 0.75527 | −0.00346 |

後者のLog Loss差は−0.00396 [−0.00673, −0.00145]、報酬MSE差は
[−0.00688, +0.00011]。指定した2区間での頑健性確認であり、
構成の選択に使った履歴と共通のrunから抽出している。

## 教師データ量

同じ入れ子のSeedグループを使用し、1,024・4,096試合はサンプリングseed
17、29、41、ほかは17。新規モデルの初期化seedは17で固定した。
モデル設定は全TrainでのValidation選択を引き継ぎ、各学習規模で
エポックとロジスティックのL2係数をValidationから選び直した。

| Train試合数 | 旧Countロジスティック | 調整済みCountロジスティック | 旧Count MLP | Deep Sets | Pairwise両方 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.95918 | 0.79343 | 0.79416 | 0.80110 | 0.80241 |
| 4,096 | 0.79350 | 0.77801 | 0.78634 | 0.77543 | 0.77685 |
| 8,192 | 0.77403 | 0.77289 | 0.78034 | 0.76575 | 0.77284 |
| 16,384 | 0.76613 | 0.76613 | 0.77377 | 0.76530 | 0.76612 |
| 32,768 | 0.76272 | 0.76272 | 0.76809 | 0.76096 | 0.76106 |
| 54,546 | 0.76270 | 0.76270 | 0.76620 | 0.76153 | 0.76160 |

表は旧Test Log Loss。1,024試合でL2係数0.1を選ぶと、
前回の固定係数0.001による不振は大幅に縮小した。4,096では0.01、
16,384以上では0.001。4,096〜8,192試合でDeep Setsの点推定が改善した一方、
1,024試合では調整済みロジスティックの方が良かった。
全量での両方式の差は上記の対応比較の範囲であり、8,192以上は各規模1回の抽出。

| 追加対照のLog Loss | 1,024試合 | 4,096試合 | 54,546試合 |
| --- | ---: | ---: | ---: |
| 旧Matrix-Full | 0.79910 | 0.79297 | 0.77187 |
| Shared＋Flatten Static | 0.80240 | 0.78253 | 0.76246 |
| Deep Sets ID | 0.80000 | 0.78928 | 0.76476 |
| Deep Sets Static | 0.80110 | 0.77543 | 0.76153 |
| Residual Static | 0.79197 | 0.77429 | 0.76169 |

少量の追加対照は主検証モデルを更新せず、別の選択記録に固定して評価した。
1,024試合のResidualは3サンプル中2つで補正なしのエポック0を採用した。
同数のStaticはDeep Sets IDを改善しなかった。4,096試合でStaticの
改善が見られ、静的属性への重み共有が役立つ範囲が観測された。
ペアを加えると必要試合数が減るという傾向は確認できなかった。

## 学習・推論コスト

| 全Trainの保存モデル | パラメータ | ファイルサイズ | 最良Epoch／Step | 最良点まで | 早期終了まで |
| --- | ---: | ---: | ---: | ---: | ---: |
| Countロジスティック | 1,491 | 12,436 B | —／75反復 | — | 1.48秒 |
| Shared＋Flatten | 43,971 | 179,333 B | 7／1,498 | 1.69秒 | 2.41秒 |
| Deep Sets | 11,203 | 48,219 B | 7／1,498 | 1.70秒 | 2.42秒 |
| Pairwise両方 | 17,923 | 77,193 B | 7／1,498 | 2.93秒 | 4.27秒 |
| Residual Pairwise | 8,643＋固定1,491 | 39,945 B＋基準12,436 B | 3／642 | 1.66秒 | 3.07秒 |
| Set Transformer | 8,435 | 40,794 B | 6／1,284 | 2.99秒 | 4.36秒 |

ロジスティックはCPU、ニューラルモデルはRTX 5070 Tiで学習した。
個別学習時間は選択された試行のもので、別設定の比較を含めた主実験は
104.19秒、プロセス最大RSSは2.33 GiBだった。
各エポックのTrain・Validation Loss、Validationの報酬MSE、Step数、
経過時間は結果JSONに含めた。

推論はCPU側のカードIDと初期状態から特徴を作り、3クラス確率をCPUで
受け取るまで計時。Residualの基準logitの計算も含む。CPUはRyzen 7
9800X3Dの2スレッド、GPUはRTX 5070 Ti。各条件で5回の準備後、
CPUは50回、GPUは100回計測した。

| モデル・デバイス | Batch 1 | Batch 256 | Batch 1,024 |
| --- | ---: | ---: | ---: |
| Countロジスティック CPU（調整済み） | 0.075 ms | **0.508 ms** | 1.841 ms |
| Shared＋Flatten CPU | 0.038 ms | 0.773 ms | 2.995 ms |
| Deep Sets CPU | 0.036 ms | 0.760 ms | 2.750 ms |
| Deep Sets CPU・カード出力事前計算 | 0.022 ms | 0.628 ms | 1.547 ms |
| Deep Sets CPU・両視点2回 | 0.069 ms | 1.067 ms | 7.594 ms |
| Pairwise両方 CPU | 0.094 ms | 2.010 ms | 24.837 ms |
| Residual Pairwise CPU | 0.245 ms | 2.213 ms | 8.240 ms |
| Set Transformer CPU | 0.101 ms | 1.627 ms | 5.923 ms |
| Shared＋Flatten CUDA | 0.264 ms | 0.545 ms | 1.573 ms |
| Deep Sets CUDA | 0.313 ms | 0.601 ms | 1.586 ms |
| Deep Sets CUDA・カード出力事前計算 | 0.198 ms | 0.524 ms | 1.563 ms |
| Deep Sets CUDA・両視点2回 | 0.448 ms | 0.786 ms | 1.827 ms |
| Pairwise両方 CUDA | 0.623 ms | 0.807 ms | 1.947 ms |
| Residual Pairwise CUDA | 0.794 ms | 1.544 ms | 3.762 ms |
| Set Transformer CUDA | 0.449 ms | 0.810 ms | 2.006 ms |

表は中央値。既存のCountロジスティックも同時期にCPUで測り直し、
Batch 256は0.550 msだった。前回の0.523 msは別回の測定。
今回の調整済みロジスティックのBatch 256 p95は0.649 ms、
Deep Setsの未キャッシュCPUは1.224 ms、Residual CPUは3.511 ms。
各条件の特徴生成・推論単体・全体のp95は計測JSONに収録した。

Deep SetsとPairwiseのカード表現を同じ保存モデルの評価モードから
事前計算した。表は37,888バイトで、両視点と全バッチで未キャッシュとの差は
CPUで0、CUDAで最大1.19e−7。Batch 256のDeep Sets CPUは
0.760 msから0.628 msへ短縮した。推論プロセス全体の最大RSSは
CPU 1.07 GiB、CUDA 1.57 GiBで、アーカイブやライブラリを含む。
CUDAのBatch 256のPyTorch割当は、計時開始時の常駐分と増分ピークが
Deep Sets 32.20＋3.54 MiB、Pairwise 32.23＋21.04 MiB、
Residual 32.19＋11.74 MiB。確保済みの予約と実割当は計測JSONで区別した。

## 判断

1. **カード共有には価値があった。** 同じStaticを使う旧FlattenよりLog Lossが
   0.00928低く、パラメータ数も大きく減った。行順への感度はShared＋Flattenに残る。
2. **順列不変性は低コストで実現できた。** Deep Setsは1.12万パラメータで
   行置換に対して数値誤差内で一致した。Shared＋Flattenに対する精度の差は小さい。
3. **明示的な手札内ペアの追加価値は確認できなかった。** CとDの同設定比較で
   Log Lossと報酬MSEの改善を示さなかった。
4. **手札間ペアの追加価値も確認できなかった。** 手札間ペアだけのDは
   Deep Setsより報酬MSEが0.00296大きかった。
5. **Residualは確率予測で小幅に改善した。** 終端報酬MSEと残差分散の
   改善は確認できなかった。小標本では補正なしを選ぶ場合がある。
6. **静的属性の価値はDeep Setsで確認できた。** 全量と4,096試合で
   IDに対する改善が見られた。Fullを追加する有用性は確認できなかった。
7. **初期化に対する再現性は限定的。** Residualの3 seedはLog Lossの
   改善方向で一致した。対応区間がゼロを含まなかったのは2 seedで、
   報酬MSEでの改善は3 seedのいずれでも不明確だった。
8. **終端報酬予測の費用対効果ではCountロジスティックが基準に残る。**
   Deep Setsは軽量な順列不変候補として独立データで比較できる。今回の
   数値だけから、ResidualやAttentionの追加費用を正当化する報酬精度の
   上積みは測れなかった。ここでの評価対象は教師ありの予測性能である。

## 再現と成果物

リポジトリルートでPython 3.14.10、NumPy 2.5.4、SciPy 1.18.1、
PyTorch 2.14.1+cu132の既存環境を使用する。`runs/initial-hand-v9/` の
抽出データ・基準予測と `runs/initial-hand-matrix-v9/` の公開カタログ・
基準予測が入力となる。オプションで入力先や結果ディレクトリを変更できる。
今回の実行は、本体に事前に定めた小標本の追加対照を
`--stage small-controls` で収録した。現在の既定の全量実行にはこの対照を含む。

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m tools.initial_hand_study.set_study --device cuda
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m tools.initial_hand_study.set_benchmark --device cpu
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m tools.initial_hand_study.set_benchmark --device cuda
.venv/bin/python -m pytest -q -n 0 tools/initial_hand_study
.venv/bin/ruff check tools/initial_hand_study
```

描画にはMatplotlib 3.11.2を使用した。

```sh
plot_deps=$(mktemp -d)
uv pip install --python .venv/bin/python --target "$plot_deps" matplotlib==3.11.2
MPLCONFIGDIR="$plot_deps/cache" PYTHONPATH="$plot_deps" .venv/bin/python -m tools.initial_hand_study.set_figures \
  runs/initial-hand-architecture-v9/set-study.json runs/initial-hand-architecture-v9/figures
```

- [全評価結果](../../runs/initial-hand-architecture-v9/set-study.json)、
  [選択記録](../../runs/initial-hand-architecture-v9/set-selection.json)、
  [少量追加対照の選択記録](../../runs/initial-hand-architecture-v9/set-small-data-selection.json)、
  [保存確率](../../runs/initial-hand-architecture-v9/set-predictions-D1.npz)、
  [モデル目録](../../runs/initial-hand-architecture-v9/models/manifest.json)
- [Train・Validation推移](../../runs/initial-hand-architecture-v9/figures/epoch-curves.png)、
  [データ量別学習曲線](../../runs/initial-hand-architecture-v9/figures/learning-curve.png)、
  [較正曲線](../../runs/initial-hand-architecture-v9/figures/calibration.png)、
  [CPU計測](../../runs/initial-hand-architecture-v9/architecture-benchmark-cpu.json)、
  [CUDA計測](../../runs/initial-hand-architecture-v9/architecture-benchmark-cuda.json)
- [モデル定義](../../tools/initial_hand_study/set_models.py)、
  [学習と選択](../../tools/initial_hand_study/set_study.py)、
  [評価](../../tools/initial_hand_study/set_eval.py)、
  [ベンチマーク](../../tools/initial_hand_study/set_benchmark.py)
