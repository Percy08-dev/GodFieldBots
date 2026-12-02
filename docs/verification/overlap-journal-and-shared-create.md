# v7のJournal登録とCreate先行の検証

旧版は `49922615050bb7b7f79925dfa7b3d223344e74a3`、新版の実装は
`17d10701e0a4fd7311a34ee59798d9231b7bd6b1`。Simulatorは
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。両版ともCPython 3.14 GILのrelease Native wheel、
単一共有TestServer、Model5 W8、学習seed 17、Bots Tokio 16 worker、推論幅32・形成待ち1 msで
単独Native HPO6のv7を実行した。Journal 6、candidate-columns-v2、GroupPack 1、HPO Source 13、
Native HPO rollout 10を使った。 [設計](../adr/0101-overlap-journal-and-shared-create.md) ·
[wheelと再現資料](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/reproduce)

## 起動・保存・再開

- Create先行対応を持たない旧wheelは、新Pythonとの組み合わせで起動前に拒否された。
  [旧wheelの試験](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/candidate-8/old-wheel-rejected.json)
- 旧版で一時停止したrunを新版で再開すると、実行元の照合で拒否された。親runの `run.json` の
  SHA-256は試行前後で一致した。
  [旧runの試験](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/baseline-8/foreign-producer-rejected.json)
- 新版の新規8試合と再開後8試合は自然終了した。更新1から同じwheelと設定で更新2に進み、両更新の
  Journal、Replay、Python再生成の学習入力と保存ファイルのハッシュが完全Source監査を通過した。
  [初回](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/candidate-8/verify.json) ·
  [再開後](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/candidate-8/verify-resume.json)

## 512試合の実収集

同じ試合・席・サンプリングseedと初期重みで、旧版、新版の順に各512試合を実行した。
両版の全試合が自然終了し、PPO更新1、標準Source監査、保存ファイルのハッシュ検証が通過した。

| 指標（各1回） | 旧版 | 新版 | 変化 |
| --- | ---: | ---: | ---: |
| 初回モデル推論開始まで | 1.054秒 | 0.868秒 | −17.7% |
| 初回モデル判断返却まで | 1.575秒 | 1.342秒 | −14.8% |
| 収集全体 | 9.417秒 | 9.175秒 | −2.6% |
| 観測ピークPSS | 3.60 GiB | 3.69 GiB | +2.7% |

両席のJournalヘッダー1,024件、全10,795行動、候補、終局結果が一致した。8,477モデル判断の
対数確率と価値の最大絶対差はそれぞれ `4.77e-7` と `5.96e-7`。試行ごとの識別子とチェックポイントの
来歴は各実行記録との照合後に正規化した。
[正式版の比較](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/paired-summary.json)

## Join解放と異常終了

Rustライブラリは305件成功、14件ignored。後続Journalの照合不一致、割り当て途中の失敗、mailbox閉鎖、
最短期限切れでJoinを解放しないことを検証した。配布wheelのPython対象試験では旧wheelの拒否、
失敗時のActor待機とサーバー停止の順序、待機期限切れ時の元のエラー保持が通過した。
[Rust試験](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/reproduce/rust-all.log) ·
[Python試験](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/reproduce/gfb-v7-prejoin-python-final.log)

配布wheelの実行でJournal登録失敗を注入した。Createの受領証跡がある8試合のActorが取消で終了し、
判断、保存受理、後始末エラーはいずれも0件だった。Joinの解放は呼ばれず、SourceとPPO更新が
作成されなかった。 [登録失敗の実行証跡](/mnt/gf_data/v7-journal-prejoin-adoption-20261202/registration-failure-8/failure-proof.json)
