# 単一共有TestServerの実機検証

[移行設計](../design/single-shared-testserver.md) · [ADR0090](../adr/0090-single-shared-testserver.md)

## 実装と版の照合

- Simulatorは `2e8435ee912bd0bf0587c33e16fb1172ce4737a7` を別の作業領域で
  `cargo build --release --locked --offline --features test-support --bin gf-test-server` した。
  バイナリSHA-256は `8ccf0d8d0ded5f48cb071727aeb19a5fe36fab5b3eebe688bae429a1a05cbefb`。
  版付きplan v1、共有起動info v1、認証管理API、通常Gameplay V3を照合した。
  [固定版のビルド](/mnt/gf_data/simulator-releases/2e8435e/build.log)
- 新しい明示選択のNative PPO／HPO学習は1収集1プロセス。試合枠は既存episode IDで、
  seedペアと履歴の所有権は既存scheduleに従う。GameIdは各Nativeアクターの実際のCreate
  receiptに結び、通常処理では全件の終端を受理してから子を停止する。正常停止の圧縮確定を
  通過した収集だけがSourceへ進む。旧プリセットの版とハッシュ、Model4 Aの既定、採点・PPOの
  更新経路は維持した。
- 学習収集と独立したHPO評価のPython Environmentは同じ固定版のrepeated起動を使用する。
  再開は同じ共有学習preset、同じrun IDとSimulator・wheelを使用する。過去のSourceは元の
  presetと実行証跡で監査する。

## 正当性

| 試験 | 結果 |
| --- | --- |
| Python回帰 | 207合格、61スキップ。共有管理・Source・プロセス・HTTP診断、Model5設定、既存Native Source |
| Rust回帰 | 265合格、14スキップ。共有Createのreceipt・再試行、既存アクター・Source |
| 固定Simulatorでの小規模HTTP確認 | 異なるseedの並行枠、同一枠PUTで同じGameId、正常停止の圧縮2件。実際の応答消失を注入した試験は未実施 |
| 学習・再開 | 1サーバー、8試合登録、Bots同時上限4を2収集。freshとresumeで世代2まで更新・公開、両収集各8試合が自然終了。全Journal・Replay・Python数値監査が合格。短い検証予算での動作確認 |
| HPOと評価 | 1提案・学習seed 17の実機スモーク。共有学習8試合と、独立した評価2試合が自然終了し、campaignが完了した。結果区分は `exploratory-only` |

独立レビューで、通常HTTPログと異なる共有管理503のメタデータ形式、診断設定がある場合の
証跡欠落、正常停止と実際のNative終端receiptの照合を指摘された。管理ログは固定ルートの閉じた
形式に限って数え、ゲームHTTPのrequest/response照合を維持した。診断の欠落・失敗、正常停止証跡の
欠落、枠・GameIdの不一致を拒否する。修正箇所は回帰試験と独立再レビューを通した。

[Pythonログ](/mnt/gf_data/model5-single-testserver-20261129/python-regression.log) ·
[Rustログ](/mnt/gf_data/simulator-releases/2e8435e/shared-native-check/all-native.log) ·
[2枠の実HTTP](/mnt/gf_data/simulator-releases/2e8435e/python-shared-startup-e2owu0pm) ·
[再開後の全件監査](/mnt/gf_data/model5-single-testserver-20261129/runs/live-1-baseline-8-3/resume/verify.json) ·
[HPO・評価スモーク](/mnt/gf_data/model5-single-testserver-20261129/hpo-smoke/run.log)

## 計測条件と再現

RTX 5070 Ti、WSL2、Ryzen 7 9800X3D、CUDA 13.2、PyTorch 2.14.1+cu132、Python 3.14、
Model5 W8/G0、FP32 IEEE、CUDA inference modeを使用。PPO有限値検査を含む学習経路は既存。
seed 17、通常512試合の256種のseedと席交換、Native幅32、形成待ち1 ms、BotsのTokio 16。
SimulatorだけのTokioワーカー数を変えた。旧方式の対照にも同じ新Simulatorバイナリを使う。
同じ試合履歴・アーカイブ・スナップショット、HTTP errors、通常のtmpfs→正式Sourceの保存経路を通す。
診断成果物の保存先は `/mnt/gf_data/model5-single-testserver-20261129`。

### 通常計時

512試合の主比較は旧方式の試行2–4と共有1ワーカーの試行3–5を、組ごとに順序を入れ替えて測った各3回。
全6件で10,469受理行動、8,225判断、全512自然終了、1 PPO更新、公開と標準Source監査を確認。
G0重みSHA-256、順序付きGameSeed、ペアID、席、各Botの乱数seedも一致した。
256試合は各1回の確認。起動数は実行ファイルとPIDの観測でも照合済み。

| 条件 | 試行 | 受理行動/秒 | 推論判断/秒［最小–最大］ | 完了試合/秒 | 収集 秒 | PPO 秒 | 収集開始〜公開 秒［範囲］ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512・旧256プロセス | 3 | 657.7 | 516.7［512.1–522.3］ | 32.17 | 15.918 | 14.981 | 37.901［37.862–38.157］ |
| 512・共有1ワーカー | 3 | 724.8 | 569.4［560.9–577.9］ | 35.45 | 14.444 | 15.182 | 36.555［36.479–36.672］ |
| 512・共有16ワーカー | 3 | 748.8 | 588.3［578.3–602.4］ | 36.62 | 13.981 | 15.081 | 35.929［35.728–36.866］ |
| 256・旧128プロセス | 1 | 634.5 | 491.1 | 31.92 | 8.019 | 7.746 | 20.094 |
| 256・共有1ワーカー | 1 | 673.1 | 520.9 | 33.87 | 7.559 | 7.777 | 19.746 |

512の主比較では判断/秒が約10.2%上がり、収集開始〜公開が約3.6%短くなった。PPO更新そのものに
短縮は見られない。公開時計はホストの収集開始からsave完了。試合率は受理時計における512自然終了を
分子とする。256の+6.1%は1組の結果。

| 512の観測資源（中央値） | 旧256プロセス | 共有1ワーカー | 共有16ワーカー |
| --- | ---: | ---: | ---: |
| Simulator数 | 256 | 1 | 1 |
| Simulator全スレッドの観測ピーク | 5,147 | 18 | 73 |
| Simulator PSSの観測ピーク MiB | 804.0 | 131.1 | 172.0 |
| 全プロセスツリーPSSの観測ピーク MiB | 4,261.3 | 4,092.4 | 4,049.6 |
| Simulator CPU秒の観測下限 | 14.55 | 9.05 | 10.91 |
| ホストの収集区間CPU使用率 | 36.1% | 32.3% | 33.1% |

スレッド数にはTokio blocking pool、ログ、圧縮、stdin等を含む。Simulator行は収集区間の
サンプルで、CPU秒は最後のサンプルまでのプロセスtick。全ツリーPSSは監督下実行全体のピーク。
同じ監視器を使用し、観測対象PID数に応じて変わる監視負荷も計測に含まれる。
共有2・4・8ワーカーの予備各1件の判断/秒は572.7、591.3、
582.5、公開秒は36.752、36.027、36.616。4ワーカーの開発中の2試行は自然終了と更新までは進み、
監督下のcold資格化で失敗したため除外した。失敗原因は記録から確定できず、最終コードの再試行は合格。

16ワーカーの公開中央値は1より0.63秒短く、試行範囲は重なる。初期推奨は両規模で検証した1ワーカー。
通常プリセットの切替と旧方式の廃止は行わず、新しい共有用ベースから明示選択する。
[通常計時の生ログ](/mnt/gf_data/model5-single-testserver-20261129/final-clean.log) ·
[確定集計](/mnt/gf_data/model5-single-testserver-20261129/results-clean.json)

### HTTP・CPU・GPUの詳細計測

隔離wheelのCUPTI／PMUは各1件。通常計時には加えていない。共有1ワーカーは全512件で
第2Join応答を確認し、最初の終端Actを送る前に全512試合が同時Activeだった。旧方式では
Join応答から終端応答までの重なりは512、終端Act送信前までを使う保守的な実同時数は511。
正常停止後、両方式で圧縮ファイル512件、sealed raw／進行中ファイル0件を実ファイルから確認した。
Botsの正規成果物では各試合のReplayを保持する。別の恒久アーカイブを重複保存する経路は追加していない。

| HTTP・工程（ミリ秒はp50 / p95 / p99） | 旧256プロセス | 共有1ワーカー |
| --- | ---: | ---: |
| Create応答 ms | 16.1 / 36.8 / 47.8 | 129.6 / 183.7 / 184.8 |
| Join応答 ms | 14.3 / 43.3 / 59.8 | 35.0 / 108.2 / 165.8 |
| Action応答 ms | 1.11 / 4.68 / 14.79 | 2.61 / 7.65 / 24.42 |
| 観測応答 ms | 0.59 / 5.08 / 37.18 | 1.47 / 9.64 / 30.48 |
| Replay応答 ms | 3.52 / 7.52 / 9.26 | 4.09 / 8.99 / 13.73 |
| サーバー起動の全体包絡 秒 | 1.481 | 0.008 |
| Createの全体包絡 / Joinの全体包絡 秒 | 0.329 / 0.317 | 0.355 / 0.476 |
| 最初のActive〜最後の終端応答 秒 | 11.391 | 10.680 |
| 正常停止の1プロセスあたり中央値 ms | 5.4 | 318.8 |
| FIFO滞留 ms | 222.5 / 720.6 / 1,040.7 | 27.6 / 623.2 / 825.6 |

各包絡はその処理の最初の開始から最後の完了。並行している区間なので足し合わせない。
旧方式はペアの完了ごとに停止し、共有方式の停止時間には全件の圧縮とログflushの最終確認を含む。
1プロセスへ集約すると起動は短くなり、各HTTP要求の待ち時間の多くは長くなった。

| 採点・GPU | 旧256プロセス | 共有1ワーカー |
| --- | ---: | ---: |
| 採点グループ / 判断数 | 932 / 8,225 | 1,052 / 8,225 |
| 採点TID CPU / OS実行待ち 秒 | 8.565 / 0.558 | 8.224 / 0.237 |
| 採点グループ内TID CPU 秒 | 7.835 | 7.530 |
| Forward内ATenホスト / CUDA発行 秒 | 4.124 / 1.509 | 3.974 / 1.484 |
| GPU活動 / アイドル 秒 | 0.570 / 10.748 | 0.561 / 9.969 |
| 採点TID cycles / instructions（十億） | 32.05 / 25.09 | 31.26 / 26.25 |
| 採点TID IPC / cache misses（百万） | 0.783 / 709.5 | 0.840 / 716.3 |

PMUは採点TIDのユーザー空間、LLC専用カウンターはWSL2で取得不可。グループサイズ・形状の
分布はJSONに保存。採点CPU時間は約4%、OS実行待ちは約58%減った。GPUアイドルは引き続き
約10秒で、共有化後も主要な待ち時間。動的なグループ構成が異なるため、以前の同一グループ
Native固定再生との約2.45倍をこの結果から換算しない。共有版の固定再生との倍率再測定は未実施。
CUPTIの初回は隔離フックが二重登録され空トレースとなり、登録を一度に修正して両方を再採取した。

[旧方式の詳細](/mnt/gf_data/model5-single-testserver-20261129/profile/runs/live-legacy-trace-512-92/profile-summary.json) ·
[共有方式の詳細](/mnt/gf_data/model5-single-testserver-20261129/profile/runs/live-1-trace-512-92/profile-summary.json)

### コマンド

```bash
r=/mnt/gf_data/model5-single-testserver-20261129
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
"$r/runtime/bin/python" -E "$r/run_live.py" baseline 512 20 --workers 1
"$r/runtime/bin/python" -E "$r/run_live.py" baseline 512 20 --workers legacy
"$r/runtime/bin/python" -E "$r/run_live.py" baseline 8 20 --workers 1 --concurrency 4
"$r/runtime/bin/python" -E "$r/resume.py" "$r/runs/live-1-baseline-8-20"
```

[通常計時ドライバー](/mnt/gf_data/model5-single-testserver-20261129/run_live.py) ·
[専用プロファイルの再現手順](/mnt/gf_data/model5-single-testserver-20261129/profile/README.md)
