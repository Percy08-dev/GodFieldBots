# 試合終端での Journal 変換の検証

Model5 W8/G0、学習seed 17、RTX 5070 Ti、単一共有TestServer 1ワーカー、Bots Tokio 16、推論幅32・形成待ち1 ms。Simulatorは `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。比較用のクリーンなコードは現行版 `f3ccd6f` と変更版の計測スナップショット `4f9f8b9`。変更版のNativeソースインベントリは `3b4f1cdc3b30ec9e2f533b16f5d9689a4c82dde65977b66bcdb62dd14b7a8494`。Journal 6、candidate-columns-v2、HPO Source 13、Native HPO rollout 10を使用した。

## 通常の実収集

各版とも新規プロセス・新規runでG0から1更新を完了した。各組で同一ホストを順番に使用し、A（現行）先行とB（変更）先行を3組ずつとした。通常版の収集時計は既存の `collection_seconds`。全12試行で512試合が自然終了し、モデル判断8,225、全ポリシーの受理行動10,469を記録した。1組目は現行試行と変更試行の間に変更版の最終資格確認が入った。テープ採取・Rust各工程の詳細計時は下の独立した診断試行で行った。

| 組 | 実行順 | 現行 決定/秒 | 変更 決定/秒 | 増減 |
| ---: | --- | ---: | ---: | ---: |
| 1 | A→B | 651.6 | 660.9 | +1.4% |
| 2 | B→A | 701.6 | 816.2 | +16.3% |
| 3 | B→A | 714.4 | 863.4 | +20.9% |
| 4 | A→B | 710.1 | 811.3 | +14.2% |
| 5 | A→B | 723.3 | 766.5 | +6.0% |
| 6 | B→A | 692.1 | 779.5 | +12.6% |

| 6試行の中央値 | 現行 | 変更 |
| --- | ---: | ---: |
| モデル判断/秒 | 705.8 | 795.4 |
| 収集秒 | 11.65 | 10.34 |
| 収集開始から世代公開まで 秒 | 31.13 | 30.47 |
| プロセス群の観測ピークPSS GiB | 3.58 | 3.55 |
| 記録予算の予約ピーク GiB | 0.68 | 2.37 |

6組すべてで収集が速くなり、ペアごとの改善率の中央値は13.4%。記録予約には保持するJSONのヒープ見積もりが含まれる。今回の予算で全試行を実行できたが、小さい記録予算ではこの見積もりが制約になり得る。PSSはホスト上のプロセス群の標本値で、記録予約の内訳を測る値ではない。実機で別の予算により有効な仕事が拒否されたときは、拒否時の保持グラフと同時生存量を測定して見積もりを再検討する。[各組の集計](/mnt/gf_data/model5-terminal-encoding-JhN5L8/release-paired-summary.json) · [再現資料・ビルドとチェックサム](/mnt/gf_data/model5-terminal-encoding-JhN5L8/reproduce)

## 診断試行

詳細計時は両版各1回。512自然終了、10,469受理行動、8,225モデル判断を確認した。ホストの単調時計と同期区間のスレッドCPU時計を記録した。次表のCPU時間は全試合または全行動の合計で、異なる試合の処理は重なる。

| 工程 | 中央値 現行→変更 | p95 現行→変更 | CPU合計 現行→変更 |
| --- | ---: | ---: | ---: |
| フレーム構築 | 0.162 → 0.038 ms | 0.334 → 0.091 ms | 1.81 → 0.46秒 |
| 候補生成 | 0.518 → 0.058 ms | 4.969 → 3.153 ms | 13.44 → 7.20秒 |
| Journal pending受理 | 2.276 → 0.007 ms | 5.126 → 0.048 ms | 22.05 → 0.16秒 |
| Simulator Act往復と応答検証 | 3.932 → 5.559 ms | 13.060 → 35.457 ms | 非同期区間 |
| Journal ACK受理 | 0.048 → 0.003 ms | 0.186 → 0.004 ms | 0.66 → 0.03秒 |
| 変更版の試合単位の終端変換 | 24.15 ms/試合 | 81.90 ms/試合 | 15.14秒 |

この診断での最後の自然終端の認識から収集時計の終了までは2.701 → 2.444秒。ActにはSimulator処理、HTTP転送、Tokioの再開待ち、応答の検証が入る。個別寄与は未分離。タスクローカルの診断では、変更版の512試合でCreate成功からplay終了までのプロジェクト内SHA-256呼び出しが0回だった。現行版の8試合の陽性対照では同じフックで5,156回を記録した。計数対象はRustの試合タスクである。[現行版の診断](/mnt/gf_data/model5-terminal-encoding-JhN5L8/stock-stages-summary.json) · [変更版の診断](/mnt/gf_data/model5-terminal-encoding-JhN5L8/release-stages-summary.json) · [陽性対照](/mnt/gf_data/model5-terminal-encoding-JhN5L8/stock-hash-control/rust-stage-samples.json)

### 同じ入力・グループでの固定再生

各試行で実際のNativeバッチ、形状グループ順、G0重み、座席別RNG、履歴受理・退役順を記録した。対応するテープを新しい採点スレッドで暖機後3回再生した。別の照合パスで全行の選択・RNG・グループ、logprob・valueの完全一致を確認した。

| 計時区間（モデル判断/秒） | 現行固定 | 現行実収集 | 変更固定 | 変更実収集 |
| --- | ---: | ---: | ---: | ---: |
| forward＋出力転送 | 5,585 | 1,965 | 6,051 | 2,105 |
| evaluate_sequence | 3,767 | 1,272 | 4,030 | 1,385 |
| 再生ループ全体／診断収集全体 | 3,554 | 683 | 3,800 | 764 |

現行版は817採点グループ、変更版は829。各版の固定と実収集の列が同じグループを使う。通常の対照計時ではテープ出力を切る。[現行の対応テープ検証](/mnt/gf_data/model5-terminal-encoding-JhN5L8/stock-stages/replay.json) · [変更後の対応テープ検証](/mnt/gf_data/model5-terminal-encoding-JhN5L8/release-stages/replay.json)

## バッファと正当性

release Rustの独立校正では、実収集の原本長の分位点に合わせた合成Serde入力をpending・ACK各256件使い、同じ出力を確認した。初期確保をpending 32 KiB・ACK 2 KiBにした場合、最終長に詰めるpendingの確保回数は3,881 → 811、CPU中央値は20.64 → 22.27 msだった。ACKは2,768 → 720、0.96 → 0.94 ms。余裕を制限した比較も含め、固定容量によるCPU時間短縮は再現しなかった。製品には動的確保を使用する。

8試合の変更版は自然終了8、受理行動149、モデル判断118で、1回のPPO更新後にJournal・Replay・Python数値の完全監査とファイルハッシュ照合を通過した。[変更版の完全監査](/mnt/gf_data/model5-terminal-encoding-JhN5L8/release-smoke/verify.json) · [現行版の完全監査](/mnt/gf_data/model5-terminal-encoding-JhN5L8/stock-smoke/verify.json)

512試合の全12試行で、`verify-storage --verify-hashes` によるSQLite・圧縮Packの物理監査が通過した。6組それぞれで、run固有のID・カーソル・検索時間を正規化した行動・観測・候補・探索乱数・終端結果が一致した。各組の102,751個のトークン・索引配列、学習に使用した5,381判断の選択、初期重み14テンソルが一致した。PPOの4種の浮動小数値の最大絶対差は `9.54e-7` 以下。比較許容差は既存の `atol=rtol=1e-5`。[全組の検査完了記録](/mnt/gf_data/model5-terminal-encoding-JhN5L8/postchecks.json) · [5組目の数値照合](/mnt/gf_data/model5-terminal-encoding-JhN5L8/pair-5-numeric.json) · [物理監査例](/mnt/gf_data/model5-terminal-encoding-JhN5L8/pair-6-release/verify-storage.json)

## 回帰チェック

- Python 3.14の共有ライブラリをリンクして `cargo test --offline --locked --manifest-path native/Cargo.toml -- --test-threads=1` を実行。ライブラリ、supervisor、統合テストの合計342件成功、28件ignored。受理済みの未 ACK 行動、元のバイト列、別の履歴所有者・表の拒否、予算不足、終端失敗時の予約解放を含む。[Rustログ](/mnt/gf_data/model5-terminal-encoding-JhN5L8/checks/native.log)
- 変更版wheelで `test_rust_rollout_terminal`、`test_rust_player_storage`、`test_rust_player_matches`、`test_rust_player_collection`、`test_rust_ppo_live_source`、`test_native_rollout_metadata` を実行。99件成功、22件スキップ、1件失敗。失敗は2席の設定辞書をテスト中に変更すると、もう一方の席も変化する既存の `test_contexts_validate_each_used_policy_once_with_distinct_seat_data`。対照版の単独実行でも同じ行で同じ値の不一致を再現した。スキップには履歴版Simulatorの実行ファイルと保存済みModel4親の不足が含まれる。[Pythonログ](/mnt/gf_data/model5-terminal-encoding-JhN5L8/checks/python.log) · [対照版での再現](/mnt/gf_data/model5-terminal-encoding-JhN5L8/checks/stock-context-test.log)
- 初回の開発途中の8試合では、数値トークンの出力が保存用 `frame_hash` を要求し、正常な世代として確定しなかった。型付き入力から数値列を作る経路を修正し、上記の最終版で測定した。
