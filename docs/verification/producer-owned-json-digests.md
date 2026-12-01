# 収集・学習の JSON ダイジェスト再利用の検証

2026年12月1日の Native 実収集には Model5 W8/G0、学習 seed 17、RTX 5070 Ti、
単一共有 TestServer を使った。実行した Simulator は
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。比較対象の Bots は
`b12ca069725d1018369eb336f3777b9a0567cb9e`、変更版の計測用スナップショットは
`772b5763e8486e2d3807d132f92a2caa0cfb0938`。スナップショットの `src` と `native`
の追跡対象437ファイルを最終作業ツリーと比較した。Journal 6、
candidate-columns-v2、HPO collection 13、Native HPO rollout 10 を使用する。

## Native の実収集

各試行で新規 run を起動し、512試合と世代0からのPPO更新1回を完了した。
全6試行で512試合が自然終了し、モデル判断8,225、両方策を合わせた受理行動
10,469を記録した。決定/秒の分母は既存の `collection_seconds`。

| 組 | 実行順 | 変更前 決定/秒 | 変更後 決定/秒 | 増減 |
| ---: | --- | ---: | ---: | ---: |
| 1 | 変更前 → 変更後 | 801.6 | 742.8 | −7.3% |
| 2 | 変更前 → 変更後 | 767.8 | 758.9 | −1.2% |
| 3 | 変更後 → 変更前 | 714.1 | 738.0 | +3.4% |

| 3試行の中央値 | 変更前 | 変更後 |
| --- | ---: | ---: |
| 実収集のモデル判断/秒 | 767.8 | 742.8 |
| 収集時間 | 10.71 s | 11.07 s |
| `_inspect_native` による封印済み収集の確認 | 96.53 ms | 11.55 ms |
| Source の数値ファイル保持 | 6.63 ms | 0.35 ms |
| 保持した `rollout.json` に対する `OriginalFile.hash` | 5回 | 1回 |
| PT・メタデータ・証跡を含む Source の保存 | 2.132 s | 2.087 s |
| 収集開始から世代公開 | 31.23 s | 32.41 s |
| プロセス群の観測ピーク PSS | 3.54 GiB | 3.54 GiB |
| 記録予算の予約ピーク | 2.41 GiB | 2.39 GiB |

SQLite 制御514件は、各行に書くバイト列に対する SHA を1件につき2回から1回に
した。収集の後で行う Source の確認・ファイル保持は高速化した。3組の収集速度の
ペア内変化率は中央値 −1.2% で、実収集全体の高速化は確認できなかった。
収集の時計は Source 確認より前に止まる。上表の `OriginalFile.hash` の回数は
保持した記述子の読み出し分で、変更前の writer によるパス再読は別に行われていた。
[全試行の値](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/regular-pairs.json) · [変更版の計測用ソース](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/experiment-source.bundle)

## 最終版で同じ判断列を固定再生した場合

別の512試合の実収集で、8,225判断の入力、841採点グループ、G0の重み、各席の
サンプラー、履歴の受理・退役順を記録した。同じ機材で暖機した採点スレッドに
その入力を渡した3回の中央値と、テープを採取した実収集の値を比較する。

| 計時区間 | 固定再生 決定/秒 | 同じ判断列の実収集 決定/秒 |
| --- | ---: | ---: |
| forward と出力転送 | 5,632 | 2,013 |
| `evaluate_sequence` | 3,763 | 1,394 |
| 再生ループ全体／収集全体 | 3,558 | 641 |

8,225判断すべてで選択、RNG 状態、グループが一致し、log-prob と value の
最大絶対差はともに0。実収集の全体時間には Simulator・行動提出・終端処理・テープ記録
が入る。通常計測の変更版中央値は前表の742.8決定/秒。
[固定再生と照合結果](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/candidate-matched-fixed/replay.json) · [対応する実収集](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/candidate-matched-fixed/summary.json)

## 同じ rollout.json での保存と照合

Model5 W8 の実収集512試合から得た、7,197,541バイトの数値メタデータを使った。
各試行の前に入力を読み込んでパースし、新規のローカルディレクトリに保存した。
変更前後の実装をそれぞれの Python 3.14 プロセスで実行した。先行版を交互にした
8組から最初の1組を暖機として除き、7組の壁時計の中央値を示す。

| 工程 | 変更前 | 変更後 |
| --- | ---: | ---: |
| JSON の保存、ダイジェストの発行、Source によるファイル保持 | 130.04 ms | 26.69 ms |
| 学習開始前の JSON 照合 | 52.49 ms | 3.11 ms |
| 合計 | 182.79 ms | 29.79 ms |

全16試行で書き出したバイト列を原本と比較し、計算したSHA-256も照合した。
入力の読み込み時間、PT の保存、GPU 更新、Simulator との通信は計時範囲外。
個々の工程と合計は各列で独立に中央値を取っている。
[試行ごとの値](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/rollout-pairs.json) · [工程の再現コード](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/rollout_case.py)

## Python の構造化入力を同じ判断で比較

変更前の512試合の SQLite から `b000000-p0-seat0` の参加者1の判断（インデックス4）
を取り出した。可視イベント28件、判断区間の開始位置25、候補1,151行、参照スロット
1,206件。両版で同じバイト列から再構築し、フレームと候補表のハッシュが原本と
一致することを確認した。CPUコアを固定し、暖機後31回のスレッドCPU時間の中央値を示す。

| 処理 | 変更前 | 変更後 |
| --- | ---: | ---: |
| `DecisionFrame.from_input` | 1.276 ms | 0.513 ms |
| 行動列から `CandidateTable.from_actions` | 16.170 ms | 8.307 ms |
| 提案列から候補表を作る `_table` | 1.929 ms | 1.528 ms |
| `EventBank.view` | 153.0 µs | 2.7 µs |
| `frame.bank_view` | 148.3 µs | 1.3 µs |
| `EventBankView.prefix` | 147.1 µs | 1.2 µs |

各行は同じ判断に対する単独の呼び出しで、`frame.bank_view` は内部で `prefix` を使う。
Python 参加者は選択を返すときに wire 上のフレームと候補表を照合する。
[入力と全試行](</mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/structured>)
最新の Native 実収集に用いた試合タスクの経路は [ADR0096](../adr/0096-actor-journal-terminal-encoding.md) に従う。

## 回帰検証

- 通常計測の全6試行で SQLite・圧縮 Pack の物理監査が成功した。3組とも run 固有の
  ID・カーソル・検索時間を除いた行動、観測、候補、終端結果が一致した。
  各組で学習対象の5,381判断、102,751個のトークン・索引配列、初期重み14テンソルが
  一致した。PPO の比較対象4種の浮動小数値の最大絶対差は `8.35e-7` 未満だった。
  [1組目](</mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/parity512>) · [2組目](</mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/parity512-pair2>) · [3組目](</mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/parity512-pair3>)
- 両版8試合の独立実行で、Journal、Replay、Python 側で再生成した PPO 数値および
  ファイルの完全監査が成功した。512試合の変更前1試行では、追加の完全 Source 監査が
  設定予算を1,349,169バイト超えて停止した。同じ成果物の通常検証と物理監査は成功した。
  [8試合・変更前](/mnt/gf_data/gfb-redundant-hash-b12ca06-hook-20261201/b12-smoke/verify.json) · [8試合・変更後](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/candidate-smoke-final/verify.json) · [512試合の完全監査の停止記録](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/b12-pair1/verify-full-audit-failed.json)
- 構造化入力の pytest は533件成功、保全した過去の実データを必要とする4件がスキップ。
  Python フレームの生成と厳密な再取得、4種類のレイアウト、候補列、イベント履歴、
  wire、構造化入力と履歴の互換性を検査した。可変の入力辞書、読み出し時に内容が変わる
  辞書派生型、外部フレーム・バンクの派生型、破損した SHA の回帰例を含む。
  [テスト結果](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/structured-final.log)
- 実 Simulator 接続を許可した Native・SQLite・PT 関連15ファイルの pytest は
  309件成功、35件スキップ、1件失敗。失敗は席をまたいだ設定辞書の共有を検査する
  `test_contexts_validate_each_used_policy_once_with_distinct_seat_data` で、
  変更前の隔離環境でも同じアサーションを再現した。
  [変更版のテスト結果](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/native-final-host.log) · [変更前の再現](/mnt/gf_data/gfb-redundant-hash-b12ca06-512-20261201/checks/baseline-seat-context.log)
- 対象ファイルの Ruff と `git diff --check` は成功した。mypy の既存エラー1件は
  `card_instance_source.py:1238` の `**dict` 引数型で、変更前にも再現した。
