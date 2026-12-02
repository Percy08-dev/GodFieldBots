# v7のJournal一括登録の検証

旧版は `5d82468454ba43cff546100d0b39042130dd221d`、新版の実装は
`89e4567a1c7ac0cff1c0a139a130b31a4330f1a6`。Simulatorは
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。両版でCPython 3.14 GILのrelease Native wheelを使い、
Model5 W8、単一共有TestServer、学習seed 17、Bots Tokio 16 worker、推論幅32、形成待ち1 msで
単独Native HPO6のv7を実行した。Journal 6、candidate-columns-v2、GroupPack 1、HPO Source 13、
Native HPO rollout 10を使った。 [設計](../adr/0100-actor-journal-cohort-registration.md) ·
[wheelと再現資料](/mnt/gf_data/v7-journal-cohort-adoption-20261202/reproduce)

## 起動・保存・再開

- 新Pythonと旧v7 wheelの組み合わせは、Journal一括登録の能力がないため起動前に拒否された。
  [旧wheelの試験](/mnt/gf_data/v7-journal-cohort-adoption-20261202/candidate-8/old-wheel-rejected.json)
- 旧v7 wheelで作成し一時停止したrunを新版で再開すると、実行元の照合で拒否された。親runの
  `run.json` のSHA-256は試行前後で一致した。
  [旧runの試験](/mnt/gf_data/v7-journal-cohort-adoption-20261202/baseline-8/foreign-producer-rejected.json)
- 新版の新規8試合と再開後8試合はすべて自然終了した。停止した更新1から同じwheelと設定で
  更新2まで進み、両更新のJournal、Replay、Python再生成の学習入力と保存ハッシュが完全監査を通過した。
  [初回](/mnt/gf_data/v7-journal-cohort-adoption-20261202/candidate-8/verify.json) ·
  [再開後](/mnt/gf_data/v7-journal-cohort-adoption-20261202/candidate-8/verify-resume.json)

## 512試合の実収集

同じ試合・席・サンプリングseedと初期重みで2組を交互の順序で比較した。各試行で512試合が
自然終了し、PPO更新1を含む標準Source監査と保存ファイルのハッシュ検証が通過した。
速度計測は両版とも登録の入口・出口に同じ計時フックを使った。

| 指標（各2回の中央値） | 旧版 | 新版 | 変化 |
| --- | ---: | ---: | ---: |
| Journal登録 | 0.480秒 | 0.263秒 | −45.2% |
| Rust側の登録 | 0.259秒 | 0.096秒 | −63.0% |
| 収集開始から初回のモデル判断返却 | 1.845秒 | 1.526秒 | −17.3% |
| 収集全体 | 9.796秒 | 9.280秒 | −5.3% |
| 観測ピークPSS | 3.68 GiB | 3.58 GiB | −2.6% |

Rust登録の呼び出しは各試行512回から1回になった。両組の全10,795行動、候補、終局結果を照合し、
8,477モデル判断の対数確率と価値の最大絶対差はそれぞれ `4.77e-7` と `6.56e-7` だった。
Journalヘッダー1,024件を試合・席で対応付け、seed、方策、ルール、レイアウト、候補契約を含む
項目が一致した。実行ごとの識別子とチェックポイントの来歴は、それぞれの実行記録と照合したうえで
比較から正規化した。 [性能と一致の集計](/mnt/gf_data/v7-journal-cohort-adoption-20261202/paired-summary.json)

## 回帰試験

Rustライブラリは301件成功、14件ignored。一括登録の全件確定、mailbox閉鎖時の登録・Ready拒否、
最短期限、両席の正規ヘッダー、旧形式の初回受理におけるJournal・候補列・乱数の一致を含む。
固定ヘッダー試験には既存の旧Model4 fixtureを用い、実際のModel5 v7の両席は512試合で照合した。
[Rust試験](/mnt/gf_data/v7-journal-cohort-adoption-20261202/reproduce/gfb-v7-cohort-adopt-rust-full.log)

配布wheelを使ったPython対象試験は90件成功、21件skip。除外した5件は同じ条件で個別に
実行し、旧版と新版で同じエラーを再現した。Ruffと `git diff --check` は成功した。
[対象試験](/mnt/gf_data/v7-journal-cohort-adoption-20261202/reproduce/gfb-v7-cohort-adopt-python-focused.log) ·
[旧版での再現](/mnt/gf_data/v7-journal-cohort-adoption-20261202/reproduce/excluded-baseline.log) ·
[新版での再現](/mnt/gf_data/v7-journal-cohort-adoption-20261202/reproduce/excluded-candidate.log)
