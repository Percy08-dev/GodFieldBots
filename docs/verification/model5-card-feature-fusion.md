# Model5 W8 カード特徴のGPU融合

カード特徴を作るGPUカーネルを融合すると、その部分の暖機後時間は112 msから33 msに短縮した。正規収集の中央値は567.5から578.7判断/秒に上がったが、3組のうち1組は遅くなった。通常経路は現行のPyTorch実装を維持する。

## 対象と数値照合

RTX 5070 Ti（Compute Capability 12.0）、Ryzen 7 9800X3D、WSL2、ドライバー610.88。Python 3.14.10、PyTorch 2.14.1+cu132、Triton 3.8.0、決定論的FP32・TF32無効。Model5 W8/G0、学習seed 17、Bot Tokio 16、単一TestServerのTokio 1、形成幅32・待ち1 ms。ベースのBotsは ec4fe6b04c9c6b42950c859a51ce0d5d165f4afb、Simulatorは 2e8435ee912bd0bf0587c33e16fb1172ce4737a7、Gameplay v3、Sourceスキーマ13。通常のtmpfs作業域から正式Sourceへ保存した。

試作は既存のGPUバンクからカードのカテゴリ、数値、存在フラグ、マスク、順序を読み、FP32の特徴[B,18,151]と付随情報[B,18,7]を出力する。手書きカーネルは一度の呼び出しでasinh、9ビット展開、所属のone-hot、無効位置のゼロ化を行う。候補生成・行列積・CPU抽選は元の経路を通す。隔離したNative W8 CUDA採点経路で有効にし、同一ネットワークのPPO学習にも独立したPython評価にも試作を適用していない。[実装](../../benchmarks/inference/model5_card_fusion/card_impl.py)・[合成試験](../../benchmarks/inference/model5_card_fusion/qualify_cards.py)

- 試行10は766バッチ・1,256採点グループ、試行12は786バッチ・1,281グループ。各8,225判断でバッチ順、形状、履歴受理・退役、通常転送と先行転送を再生した。各テープともビット展開、所属、存在フラグ、マスクのチャネルは完全一致、asinh数値・順序の最大絶対差は 2.39e−7 以下。全行でlog-prob・valueが既存のatol=rtol=1e-5を満たし、選択行動・前後の参加者乱数状態は一致した。[実入力の中間特徴](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/intermediates-deterministic.json)・[全行照合](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/fixed/balanced-v2.json)
- 合成試験は5種類のB（1、3、7、17、32）× 全無効・混在・全有効 × 通常・別のコピーストリームの30条件。元のバンク内オフセットを使い、無効位置に非ゼロ値やNaN/Infを置いた。離散チャネルは完全一致、数値はatol=rtol=1e-6で照合。別ストリームはコピー完了イベントを採点側が待つ。[合成試験結果](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/synthetic.json)

## カード部分の測定

試行10の実入力を記録どおりのグループに戻し、元と同じ型別バンクのオフセットを持つGPUビューを作成した。1,256グループを元の順番で処理した暖機後3回の中央値。初回と各計時末尾ではGPU同期まで含む。詳細なカーネル計時は幅別の別試行で取得したもので、カーネル時間の和をホスト時間に足し込まない。

| 方式 | 初回の生成＋テープ1周 秒 | 暖機後1周 ms | GPUカーネル合計 ms | 起動数/グループ | CUDA追加割当ピーク |
| --- | ---: | ---: | ---: | ---: | ---: |
| 現行PyTorchカード式 | 0.192 | 112.0 | 18.75 | 13 | 637,440 B |
| カード式だけtorch.compile | 2.725 | 68.8 | 3.85 | 2 | 364,544 B |
| 手書きTriton | 0.937 | 33.1 | 3.57 | 3 | 364,544 B |

手書きTritonは特徴生成1回に加え、PyTorchの決定論的な未初期化メモリ充填が出力2個に各1回走る。全体で現行16,328回、compile 2,512回、Triton 3,768回。B=1、2–4、5–16、17–32いずれも上表の起動数だった。compileでは2つのDynamoグラフと4個のInductor生成カーネルを観測。手書きカーネルは試験幅で1つの特殊化を使用した。先行したPyTorch既定設定での予備値（現行11回、手書き1回）はこの比較から除いた。[幅別のCPU・GPU計時](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/summary.json)・[計測コード](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/microbench.py)

通常の512試合にカード部分だけの時刻を付けた別試行では、1,376グループ・8,225判断のホスト合計は0.861秒、採点スレッドCPUは0.712秒。初回1グループが0.377秒を占める。カード処理時間の大きさをそのまま実収集の短縮量に換算できない。[基準試行](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/card-baseline.json)

## 採点全体の固定再生

| 方式 | テープ10 判断/秒 | テープ12 判断/秒 |
| --- | ---: | ---: |
| 元の採点経路 | 2,800.7 | 2,781.9 |
| 同じ実験用経路のeager対照 | 2,796.7 | 2,765.2 |
| torch.compile | 2,778.9 | 2,759.4 |
| 手書きTriton | 2,686.7 | 2,792.9 |

各テープの4方式を同一プロセスで交互に3回計測。行動・乱数・数値照合は独立の非計時試行で済ませ、各計時の前に新しい採点スレッドを暖機した。通常の形状選択、CPU抽選、履歴受理・退役を通す。実験用の形状・経路の確認は収集へのバインド時に行う。オリジナル対照は元メソッドを直接呼ぶ。CUDA allocatedピークはテープ10が各方式93,469,696 B、テープ12が92,490,752 B。reservedは同一プロセスの先行試行のアロケータキャッシュの影響を含む。

最初の別プロセス比較では、Tritonは現行比で+0.37% / +2.42%、compileは−3.07% / −3.83%。収集時に1回だけ経路を選ぶ版に揃えた上表では、Tritonは−4.07% / +0.39%、compileは−0.78% / −0.81%。compileはどちらの比較でも採点全体を短縮しなかった。Tritonには最初の両テープで短縮した実績があるため、採否は単一TestServerの対戦でも確認した。[測定順・反復・各方式のメモリ](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/fixed/balanced-v2.json)・[実対戦への選定記録](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/live-schedule.json)

## 正規収集と採否

すべて別プロセスのfresh開始で、計時前の固定再生で作ったディスクキャッシュを共有した。各組で同一の初期重み、対戦シード・席・抽選シードの順序、Simulator・製品Native wheelを照合。全6試行で8,225モデル判断、全ポリシー10,469受理行動、512自然終了、PPO 1更新・公開、sealed Source監査を確認した。Tritonは実ホストの採点グループ・行数と試作の実行レシートを照合した。

| 組・実行順 | 現行 判断/秒 | Triton 判断/秒 | 判断/秒の差 | 収集時間の差（Triton − 現行） |
| --- | ---: | ---: | ---: | ---: |
| 1・現行→Triton | 563.2 | 579.5 | +2.89% | −0.410秒 |
| 2・Triton→現行 | 590.0 | 574.7 | −2.59% | +0.371秒 |
| 3・現行→Triton | 567.5 | 578.7 | +1.98% | −0.281秒 |

| 3回の中央値 | 現行 | Triton |
| --- | ---: | ---: |
| 判断/秒 | 567.5 | 578.7 |
| 収集秒 | 14.493 | 14.212 |
| 収集開始から公開まで 秒 | 37.203 | 36.752 |
| 動的採点グループ数 | 1,355 | 1,335 |
| 採点中CUDA allocated / reservedピーク MiB | 89.2 / 124.0 | 88.6 / 124.0 |

判断/秒は8,225をコミット済み更新の収集秒で割った。公開時計にはPPO更新・保存を含む。動的なグループ数が変わっており、allocatedの差を融合によるメモリ削減には帰属できない。中央値では約2.0%上がったが、固定再生の方式や実対戦の組ごとに速度差の向きが変わった。この構成の標準推論への採用は保留し、手書きカーネルと数値試験を隔離ベンチマークとして残す。[6試行の集計](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/live-results.json)・[通常のSource監査例](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/runs/live-1-baseline-512-32/verify.json)

## 起動コストと再現

実対戦を使った別の計時では、Tritonの初回カード呼び出しはディスクキャッシュ再利用時0.292秒、空キャッシュ時0.971秒だった。2グループ目以後の合計は0.196 / 0.194秒、各試行の収集速度は581.6 / 540.2判断/秒。キャッシュ状態ごとに各1回でグループ数も異なるため、収集速度差のすべてをコンパイル費用には換算しない。現行版の参考値は初回0.377秒、以後の合計0.484秒。現行は元のカードブロックのソース行、Tritonはオペランド受取後の融合関数を計時したもので、厳密に同じホスト命令範囲ではない。[キャッシュ再利用](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/card-live-51.json)・[空キャッシュ](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/card-live-52.json)

リポジトリ版を使った独立のJIT診断では、手書きカーネルの最初の同期呼び出しが空キャッシュ0.870秒／ディスク再利用0.307秒。内側のTritonコンパイルまたはロード関数は0.346／0.261秒だった。Inductorは最初のB=1と次に新しいグラフを必要としたB=4で2グラフを生成し、Dynamoのcompile_inner合計は空キャッシュ3.17秒、ディスク再利用1.18秒。別プロセスの初期化とディスク再利用、同一プロセスの暖機後の値を区別する。[独立したJIT計時](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/durable/cold_compiler.py)・[コンパイル記録](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/durable/compile-cold.json)

リポジトリ版は実験コードを整形し説明文を整理したもの。手書きカーネルと基準関数についてdocstring・ソース位置を除いたASTの一致を確認し、整形後のコードでもGPUの30条件と両テープのTriton全行照合を再実行した。実験データ、隔離コード、キャッシュ、プロファイル、各試行の監査は [証拠ディレクトリ](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V) に保存した。[リポジトリ版の合成試験](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/durable/synthetic.json)・[リポジトリ版のテープ10](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/durable/proof-10.json)・[テープ12](/mnt/gf_data/model5-card-fusion-20261130-NyyK1V/durable/proof-12.json)

合成試験は、CUDA版のGodFieldBots環境でリポジトリルートから次のように実行できる。出力は新しいファイルを指定する。固定テープ・正規収集の再現には上記ディレクトリの専用ドライバーを使う。cache warm/cold の別を再現する場合はキャッシュの保存先を試行ごとに指定する。

```bash
python -I benchmarks/inference/model5_card_fusion/qualify_cards.py --out /mnt/gf_data/card-fusion-qualification-repeat.json
```
