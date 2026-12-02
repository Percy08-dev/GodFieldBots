# グループ探索v7の検証

実行コードは `3b38344c8c0e48a4c97f209fc82fc02fc437d437`、Simulatorは
`2e8435ee912bd0bf0587c33e16fb1172ce4737a7`。CPython 3.14 GIL版の正式Native wheelで
Model5 W8の単独HPO6を実行した。学習seedは17、単一共有TestServer 1ワーカー、Bots Tokio
16ワーカー、推論幅32、バッチ形成待ち1 ms、チェックポイント評価は無効。保存形式は
Journal 6、candidate-columns-v2、HPO collection 13、Native HPO rollout 10を使用した。
[行動設定](../../configs/actions/card-instance-v3-shared-server-grouped-v7.toml) ·
[ビルドと再現資料](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce)

## Simulatorと固定入力

固定したSimulatorでクロスボウ、神の剣、木属性の木の剣の3条件を比較した。直接防御できる
同じ定義の防具2枚を交換し、別の防具をその前または後ろに固定した。各組で両席の公開イベントと
観測、乱数を含む試合状態、次のActionOptionsが一致した。内部イベントは使用順に物理IDを持つ。
[Simulator比較](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/simulator-equivalence.log)

旧v6の10,464判断と、上限5枚・同型除去の試作版10,795判断の保存フレームから、新wheelで
各版の候補表を再生成した。該当版の表ハッシュ、提示・発見件数、探索回数、完了・打ち切りが
すべて一致した。探索乱数と時計を固定した別の97判断では、v7と試作版の39,104候補の列・順序と
探索後の乱数も一致した。
[v6全件](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/fixed-v6.json) ·
[v7全件](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/fixed-v7.json) ·
[固定時計での比較](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/summary.json)

## 保存と再開

新規実行8試合と再開後の8試合はすべて自然終了した。更新1と2のJournal、Replay、Python再生成の
学習入力、および保存ファイルのハッシュが完全Source監査を通過した。再開設定の生成器だけを
v6に替えると拒否され、親 `run.json` のSHA-256は一致した。
[初回監査](/mnt/gf_data/grouped-search-v7-adoption-20261202/v7-qualification-8/verify.json) ·
[再開監査](/mnt/gf_data/grouped-search-v7-adoption-20261202/v7-qualification-8/verify-resume.json) ·
[別生成器による再開拒否](/mnt/gf_data/grouped-search-v7-adoption-20261202/v7-qualification-8/mixed-generator.json)

## 実収集の比較

同じwheel、初期重み、試合・席・探索seedのスケジュールで、v6からv7の順に512試合ずつ
新規実行した。両試行の全試合が自然終了し、PPO更新1と標準Source監査が通過した。

| 指標 | v6 | v7 | 変化 |
| --- | ---: | ---: | ---: |
| 収集時間 | 11.793秒 | 10.569秒 | −10.38% |
| モデル判断/秒 | 694.5 | 802.0 | +15.48% |
| 試合/秒 | 43.41 | 48.44 | +11.58% |
| 候補数（全方策） | 3,263,675 | 1,761,137 | −46.04% |
| 観測したピークPSS | 4.10 GiB | 3.69 GiB | −9.99% |

v7の候補表には、通常の捨て札6枚以上と、対象防具を隣接して降順で使う防御候補が0件だった。
上の値は正式wheelの1組の実測で、モデル判断数は8,191と8,477だった。方策の選択によって
後続の判断が変わる。学習成績と方策強度は未測定。
[比較の全件集計](/mnt/gf_data/grouped-search-v7-adoption-20261202/paired-summary.json) ·
[v6の監査](/mnt/gf_data/grouped-search-v7-adoption-20261202/p1-v6/verify.json) ·
[v7の監査](/mnt/gf_data/grouped-search-v7-adoption-20261202/p1-v7/verify.json)

## 回帰試験

Rustライブラリは297件成功、14件ignored。正式wheelのPython対象試験は839件成功、14件skip、
5件失敗。失敗した5件は旧v6でも同じ理由で再現した。モデルカタログは21ページ、14図を確認し、
対象PythonのRuffと `git diff --check` も成功した。
[Rust](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/gfb-adoption-implement-rust.log) ·
[Python](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/gfb-adoption-implement-python-release.log) ·
[旧v6での再現](/mnt/gf_data/grouped-search-v7-adoption-20261202/reproduce/gfb-adoption-implement-python-v6-baseline.log)
