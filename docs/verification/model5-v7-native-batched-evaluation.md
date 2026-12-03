# Model5 v7 の Rust バッチ評価を実機で検証する

2026-12-03 に、RTX 5070 Ti、Bots `737f99c072fc4cfa17a533a418a4feb293442749`、
Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7` で検証した。評価は Gameplay v3、
catalog schema 2、Journal 6、candidate-columns-v2、GroupPack 1を使用した。
学習 seed 17、Model5 W8 の G0、100シードの席交換200試合、標準・手札更新型 Heuristic 各50組を揃えた。
凍結重みと推論記述子、全200試合の順序と席の配分が3条件で一致した。
[各条件の実効設定、評価 receipt と測定値](/mnt/gf_data/gfb-native-eval-verification-OVBIVy/metrics.json)

## 200試合の比較

| 指標 | Fresh 8組 | Rust 8組 | Rust 16組 |
|---|---:|---:|---:|
| 評価開始から原本監査・終了証跡まで | 184.40秒 | 47.19秒 | 48.77秒 |
| 保存後監査の開始を観測するまで | 147.31秒 | 12.07秒 | 13.38秒 |
| GPU 全体の観測ピーク | 5,707 MiB | 3,192 MiB | 3,216 MiB |
| 観測したプロセスツリーのピーク PSS | 9.88 GiB | 2.12 GiB | 2.22 GiB |
| 観測できたプロセス CPU 時間の合計 | 717.83秒 | 55.30秒 | 55.73秒 |
| 実バッチの最大有効判断数 | — | 6 | 11 |
| 実バッチの件数 | — | 1,222 | 825 |

各条件を1回測定した。CPU 時間はプロセスを100 msごとに観測して得た差分の合計で、短命な
プロセスの全処理時間を保証しない。PSS は1秒ごとの完全な観測を、GPU は250 msごとの
デバイス全体のサンプルを使う。保存後監査の開始時刻は250 msごとの進捗観測による。
起動後から結果集計までの Rust 評価子の計測は8組で6.09秒、16組で5.15秒だった。
これにはそれぞれ1.45秒、1.46秒の子内起動処理を含む。パネルの起動前後に確保された GPU 受付と
原本検証は、上段の確定時刻までの計測に含む。16組では Torch のピーク予約が92 MiBで、
デバイス全体のサンプルとは別の観測値である。

自然終了200件、両席の Journal と Replay 各400件、ペアスコア0.0275を全条件で確認した。
このパネルでは全試合の勝敗と受理済み判断数が一致した。Rust 16組は12 GiBの評価枠で完了し、
Fresh 8組より評価全体を73.6%短縮した。Rust 8組と16組の確定時間はこの1回では1.58秒差で、
両条件とも保存後の監査が約35秒を占めた。

## 経路と互換性

- 実機 CUDA で G0・G1・G2 の各4試合と、評価後に同じ run の学習が再開することを確認した。
  TensorBoard の HTTP API から学習更新1・2と確定評価 G0・G1・G2 を読み出した。
  [短い定期評価 run](/mnt/gf_data/gfb-native-eval-verification-OVBIVy/checkpoint/parents/campaign/)
- 最終 D の初回試験では、試合ごとの未計測時間が目的値の集計で拒否された。
  `737f99c` で修正して新規の隔離 run を完走し、D=32の4試合の最終評価、Optuna の
  `COMPLETE`、確定済みの評価記録を確認した。
  [最終 D の保存記録](/mnt/gf_data/gfb-native-eval-verification-OVBIVy/final-fixed/parents/campaign/proposals/000000/tell.receipt.json)
- Model5 W8 の実 CUDA で同じ判断を単独処理と幅8・16で採点し、対数確率と価値を
  `atol=rtol=1e-5` で照合した。同じバッチにいる別試合の入力を変えても、
  対象の選択と乱数状態は一致した。既存の CUDA 数値・参加者分離と両 Heuristic の
  v7 公開候補の対象試験8件も通過した。
- v3 の `uv sync --locked --project configs/uv/model5-v7-native-eval --extra tensorboard` と
  同じ環境での `gf-bots hpo validate` が通過した。専用環境の `gf-bots hpo run` で
  v3 から作った短い隔離 run の最終 D を確定し、同じ環境の `hpo watch` から学習更新1、
  チェックポイント G0 と最終評価 G1 を読み取った。
  [v3 専用環境の実行記録](/mnt/gf_data/gfb-native-eval-verification-OVBIVy/release-smoke/result.json)
- `tools/check_config_presets.py --base-ref c464dd3` は HPO 23版、通常訓練19版、
  90ファイルの照合を通過した。設定・集計・ブラウザ監視の対象回帰試験167件も成功した。
  [v3 の起動設定](../../configs/hpo/model5-w8-grouped-v7-native-eval.toml)
