# Model5 平坦化・時間軸圧縮の検証

旧 Model5 の検証記録。記載の構成を再実行する場合は当時のコード・設定を使う。凍結アーカイブは `/mnt/gf_data/model5-parallel-base/legacy-workspace.tar.gz`。[現行の共通ベース](model5-parallel-base.md)


[設計と比較契約](../design/position-aware-temporal-mlp.md) ·
[ADR0083](../adr/0083-model5-simplified-temporal-trunks.md)

計測は seed17、幅192、W8、IEEE FP32 の A/B/D/E/F を対象とする。
固定推論は A の同じ保存入力を使い、GPU だけのトレースと入力・転送・抽選込みの
wall time を区別する。固定 PPO は A の認証済み Numeric8 を読み取り専用で再生し、
各構成の旧方策で記録行動の確率を再計算する。正規の実収集・Source・保存公開は別計測。
以前の [Model5 Graph 実測](position-aware-temporal-mlp.md#最新-a-と固定入力の-graph) は
設定選定の参考値として用いる。入力事前構築の評価は準備から退役までを比較する。
全計測の一時データを `/mnt/gf_data/model5-simplification` に置く。

## 設定・構造・固定推論

RTX 5070 Ti 16,303 MiB、driver 610.88、Torch 2.14.1+cu132、
CPython 3.14.10、Rust 1.99、Ryzen 7 9800X3D、WSL2 6.18.58。
IEEE FP32、OMP/MKL 各1、seed17。Simulator pin
`997a0de59a456dd84699605c178f12ec74addf84`。Bots HEAD は `a4ee1be` の
作業ツリー。実行ごとの Python、native、config、checkpoint、Source の
ダイジェストを監査済み JSON に保管した。新 native ソース
`22860f9eaafe3fef6dc83aa18a8cf7900dfbe2957961baf9abb028fba15ef396`。

実設定のフレーム幅は675、Actor 密特徴換算は1496。
E は `[32,8,675] → [32,5400] → [32,192] → [32,192]`。
F は `[2,8]` を stride 0 の batch view として使い、
`[32,8,675] → [32,2,675] → [32,1350] → [32,192] → [32,192]`。
F を最初に `matmul` で試すと、時間軸レイアウトの変換でフル窓と圧縮結果の
clone が発生した。明示的な `bmm` ではこの2コピーが消え、`expand` は view。
E/F の `flatten` もこの配置では view。D の `transpose` 自体は view で、
実際のコピーは後続演算に生じる。

| 構成 | パラメータ | FX 全ノード / オペレータ | Actor / Critic の最長依存 | 主幹のオペレータ | CUDA kernelイベント / launch API | 固定 Eager / Graph decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,739,906 | 754 / 608 | 115 / 107 | フレーム側に含む | 514 / 413 | 1,998 / 3,389 |
| B | 1,755,010 | 624 / 536 | 115 / 107 | フレーム側に含む | 465 / 422 | 2,443 / 3,696 |
| D | 1,868,002 | 723 / 611 | 173 / 165 | 78 | 525 / 471 | 2,148 / 3,262 |
| E | 2,662,210 | 632 / 542 | 119 / 111 | 12 | 470 / 426 | 2,098 / 3,230 |
| F | 1,884,626 | 635 / 544 | 120 / 112 | 14 | 471 / 427 | 2,363 / 3,532 |

トレースは全構成で同じ32行、64候補、16イベント枠。依存深度は FX の
テンソル辺数で、in-place を機能化した別グラフでも同値。カーネル数は
単一の実 Eager グループで、cuBLAS や GRU 内部を含む。D の主幹には
LayerNorm が4回、clone が2回。E/F の主幹には両方とも0回。
演算名、入出力形状、各中間の論理バイト数と依存先、GEMM の CUDA 時間は
`profile-{A,B,D,E,F}.json` と相方の `.trace.json` を参照。

固定推論は各3回のウォーム中央値。2,621判断、162グループ、頻出 C64/E16/B32 は
98グループ・2,231判断。Graph と Eager で全候補の log-prob、確率、価値、抽選と
RNG は各構成内で一致した。E/F の capture は24 ms、専用プールは54 MiB、
固定入力は1,376,576 B。Graph 試行で対象形状に入らない入力は、全件を採点する
Eager に戻した。
候補数の p50/p95/p99 は9/905/1540.6（最大2,827）、イベントは7/12/15（最大21）、
履歴実長は6/8/8。全形状合計の候補 padding は87.9%、イベント padding は78.1%、
要求行の充填率は50.6%。固定 tape は到着分布と形状を再現する。
入力構築の Eager 中央値 A/B/D/E/F は67.3/64.8/61.2/63.6/59.1 ms。
Eager の物理 H2D は全構成で455.9 MiBの入力バンク。F の処理段階診断は
frames 579 ms、窓構築込み主幹99 ms、heads 215 ms。D の窓構築込み主幹は
183 ms。CUDA events で囲った区間には CPU の発行待ちも含まれる。

固定リプレイの E の中央値は D に近い。履歴フレーム全体の保持幅は D の192に
対して E/F は675で、1回の C64/E16/B32 prior は172,032 Bから604,800 Bに広がる。
この配置では主幹の短縮を収集全体の短縮へ比例換算できない。
F は大きな E の最初の GEMM を時間圧縮と幅1350の GEMMに分ける。
単体診断の E 直接／射影ありは Forward 0.101/0.130 ms、Backward 込み
0.616/0.678 ms。射影ありは窓全体を射影する条件なので、推論で射影済み
履歴を保持する場合の費用は別。F の factorized／毎回の重み合成は
Forward 0.087/0.177 ms、Backward 込み0.686/0.838 ms。
合成の前向き誤差は最大9.54e-7。チェックポイントごとに一度合成した
推論方式は未計測。通常の F は1回の `bmm` を利用する。

## B の入力再利用と履歴

同じ固定 Source の既存 Python pack と PPO を利用し、セットアップから
退役までを計時。常駐方式は学習可能な符号化結果と optimizer の graph を保持しない。
PPO の loss、最終の名前付き勾配・重み・Adam は比較内で一致した。

| B 固定 PPO、3回 | 中央値秒 | 範囲秒 | H2D MiB | peak reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| 現行 packing、Eager prefix | 14.435 | 14.058–15.300 | 385.9 | 178 |
| 現行 packing、学習 Graph prefix | 13.293 | 12.697–14.320 | 385.9 | 268 |
| CPUでグループ事前構築 | 14.443 | 13.677–16.501 | 385.9 | 178 |
| Pinned CPU 事前構築 + 非同期 H2D | 14.387 | 14.121–15.728 | 385.9 | 178 |
| GPU 事前配置 | 14.177 | 13.711–17.866 | 385.9 | 558 |
| GPU 事前配置 + 学習 Graph prefix | 14.155 | 13.068–15.677 | 385.9 | 648 |

全グループ事前配置は epoch の異なる順序ごとに raw padding つきで386 MiBを
保持し、転送を先に移す。表の H2D は転送バイト数。Pinned の `.to` ホスト時間は
投入時間であり CUDA コピー時間とは区別する。
別の compact index 診断は固定列と可変長offsetをGPUに約73.2 MiB保持し、
927グループを index 指定で組み直す。既存 Graph prefix の中央値12.687秒、
index 参照付きは12.840秒。H2D は2,781→954回、385.9→73.3 MiB、
reserved は266→342 MiB。前処理の中央値2.70秒と GPU gather を含めると
全体の短縮は見られない。
この診断は認証済み A 原本の保存済み配列を Python から読み取り、B の旧確率を
再計算した固定 PPO。正規 Native Source に GPU bank を追加する判断は見送った。
既存の B 固定フレーム学習 Graph は継続する。

D/E/F とも現行物理グループ内で57,080参照を55,837符号化へ集約した。
論理ミニバッチ全体の理論的な固有数53,357はさらに4.44%少ない。
同じ64判断を一括保持する計画は164ミニバッチすべてで現行の容量条件を
超えた。順次 backward と同じ並びを保ち、物理グループ間の活性化保持と
Block Shuffle は見送った。複数チャンクが必要な長入力では、現在判断の
Actor カードだけを各チャンクから集めるよう変更した。以前は2 MiB上限の
再現例で2,126,592 Bのカード結合が発生していた。修正版はこの割当を除き、
元の判断順、重複、候補確率、PPO loss と勾配を保持する。

イベント診断は空入力の厳密ゼロ、E=1/4/16/128の出力・勾配一致、
E=4096の全件処理を確認した。短系列の位置表は Event MLP 単体の
E16 Forward で0.678→0.438 ms、Backward込み2.292→1.883 ms。
Max を除く試作のE16は0.345/1.516 ms。Max の削除は表現変更なので
等価最適化の採否に含めない。全 PPO での位置表の効果は別に計測する。

B の全 PPO 診断では既存 Graph prefix の中央値12.608秒、位置表つき
12.420秒で、範囲12.441–12.850秒と12.254–12.501秒が重なった。
初期 ratio と更新後の勾配・重み・Adam は同じ条件で一致した。
位置表は927グループ中873グループに適用できた。
短系列位置表の通常経路への追加と、Max を削る新構成 G は見送った。
構成追加の判断に使える実収集・学習全体の短縮は確認できていない。

## 固定 Source PPO

A の確認済み原本2,621判断、行動・advantage/return固定、各構成の凍結 G0
で旧 log-prob と value を再計算、共通 PCG64 順序。4 epochs、64論理
ミニバッチ、164 Adam step。採用済み FP32 の packed Eager prefixを
比較の全構成に適用し、各回 G0 と空の Adam に戻した。

| 構成 | PPO 中央値秒 | 範囲秒 | フレーム符号化 | スラブH2D回数 | alloc./reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 14.943 | 14.861–14.976 | 10,484 | 2,781 | 147.80 / 178 |
| B | 13.639 | 13.482–13.943 | 10,484 | 2,781 | 147.36 / 178 |
| D | 14.628 | 14.484–14.634 | 55,837 | 5,562 | 154.07 / 192 |
| E | 13.293 | 13.145–13.312 | 55,837 | 5,562 | 166.29 / 208 |
| F | 13.099 | 13.066–13.468 | 55,837 | 5,562 | 153.47 / 192 |

更新前の最大 `|ratio−1|` は各構成とも `4.77e-7`。同一構成の3反復では
重み・Adam がバイト一致。E は D 比9.1%、F は10.5%短く、符号化件数・
物理グループ・更新順序が等しい。E は最初の密層でパラメータと固定 PPO の
割当量が増え、F は D と同程度の reserved で時間主幹を簡略化できた。
これは認証済み Native 原本の保存済み配列を既存 Python pack に通す診断。
構造をまたいだ固定 Source の PPO は正規の on-policy 学習と区別する。

幅16の学習 prefix Graph を別に1組ずつ比較した。Eager→Graph は
E が13.337→13.491秒、F が13.600→13.386秒。いずれも9/927グループで、
重み・勾配・Adam は全比較テンソルが一致した。reserved は E が208→326 MiB、
F が192→312 MiB。E/F の学習 Graph は通常経路で有効化しない。

## 再現手順

既存の CUDA 環境とは別の venv を使い、同じ native ソースから wheel を作る。
Simulator は上記の revision、Action profile は `card-instance-v3-shared-defense`。
RTX で `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8`。
診断ファイルと保存先は `/mnt/gf_data`。標準収集の Journal と tmpfs→ext4 の
保存契約は既存経路に従う。

```console
python tools/build_rust_player_wheel.py --out /mnt/gf_data/model5-test/wheels --python <venv>/bin/python
python tools/model5_comparison_config.py F /mnt/gf_data/model5-test/f --updates 2
python -m gf_cli hpo validate --config /mnt/gf_data/model5-test/f/config.toml
python -m tools.model5_graph_qualification --config <config.toml> --numeric <A-G1-Numeric8> --output <fixed-infer.json> --mode inference --repetitions 3
python -m tools.model5_operation_profile --config <config.toml> --numeric <A-G1-Numeric8> --output <operation-graph.json>
python -m tools.model5_fixed_ppo --source <A-parent> --policy <model-parent> --mode packed-eager --repeat 3 --output <fixed-ppo.json>
```

`/mnt/gf_data/model5-simplification/` の `environment.log`、`runtime-build-info.log`、
`fixed-inference-matrix.sh`、`run-final-matrix.sh`、`run-live.py`、
`run-more-evidence.sh`、`run-hpo-and-final-checks.sh` が実行時の記録。
正規収集の Graph 試行を再現する場合は診断用ソースのコピーに
`graph-trial-allowlist.py` を `_rust_player_graph.py` として配置する。
`b-operand-reuse.py`、`b-indexed-reuse.py`、
`b-event-lookup.py` と相方の JSON に入力方式の生計測とテンソル照合がある。
実収集の `live-*/verify.json` は標準監査、`telemetry/` と `observer/` が
原記録。時刻と source SHA を含む集計は `live-summary.json` と `live-all-modes.csv`。
`hpo-smoke-v3.py` は別設定の最小動作確認を行い、`verify-hpo-smoke.py` が
学習・原本・両GPU退役・席交換評価・Optuna受領証の連鎖を照合する。

## 既存最適化と互換性

| 経路 | 今回の処置と確認 |
| --- | --- |
| Rust の候補生成、CardInstance・使用順、全候補確率、候補256チャンク、位置別射影 | 共通 Actor/Critic を使用。D/E/F の4,096イベント・1,025候補試験、固定 tape 最大2,827候補の Graph/Eager 一致 |
| B32/C64/正イベントE16の区分、固定幅 Graph、幅外の fallback | E/F の試行は既存プール管理・形状検査・静的窓入力を利用。通常は Eager。過去の接合フレームは ACK 後に保管 |
| PPO の FP32 scatter・候補1チャンクの直接 backward・native Source パック | 既存のパスを適用。有限窓の全履歴は現重みで符号化、共有済みフレームを窓ごとに参照。長入力は既存 staging を利用 |
| H2D と抽選 | 通常の入力は既存のブロッキング H2D、参加者別 CPU 抽選。同一構成の抽選結果・RNG 一致を確認。GPU 抽選は既存運用の採用項目に含まれない |
| 常駐入力・事前展開・コンパイル | B の常駐構成は総時間・予約量を比較して見送り。既存のピンと容量境界を使う追加 Graph が先に有効だったため、Inductor の再試行は NOT_RUN |
| A–D の記述子・既存重みと Adam | 独立レビューで旧スナップショットと同じ seed、可視入力の CPU 推論と2 step の重み・Adam をバイト比較して一致。Rust の形状回帰は A–F で Actor 幅を検証 |

Python 広域回帰は361 PASS、22 skip。最終 CLI・Graph・Model5 の独立 CPU
回帰は50 PASS、物理 CUDA 11 skip。同じ対象を実機で実行すると61 PASS。
Rust の CPython リンク設定を使う lib 回帰は262 PASS、14 ignore。
モデルカタログは22ページ・15 SVG、Ruff、mypy、`git diff --check` を確認した。
設計、バッファとSource所有、正当性を別担当が独立レビューした。
初回指摘の Rust Actor 形状、F のコピー、分割 Actor カード結合上限、
FX の出力深度を修正し、変更後の試験と独立再レビューを通過した。

## 正規収集と Graph の採否

各行3試行の中央値。試行ごとに256試合すべてが自然終了し、
正式 Native Source、保存、公開、独立監査を通過した。
収集速度の分母は保存済み `collection_seconds`。公開秒は host の収集開始から
保存完了までで、collectorのseal、正式原本取得、PPO、世代公開を含む。
VRAM は収集プロセス内の Torch allocated/reserved。固定 PPO のピークは前掲。

| 構成・推論 | actions/s | decisions/s | PPO 秒 | 収集〜公開秒（範囲） | 推論 / 学習 Graph グループ率 | 収集 alloc./reserved MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| A　既存 Graph | 492.94 | 381.86 | 13.518 | 27.716（27.447–28.260） | 60.0% / 有効・率未計測 | 245.72 / 464 |
| B　既存 Graph | 488.39 | 378.27 | 12.252 | 26.920（26.565–34.233） | 61.1% / 47.6% | 244.33 / 438 |
| D　既存 Graph | 423.47 | 327.76 | 16.035 | 34.021（32.396–34.061） | 54.2% / 0% | 246.43 / 440 |
| E　採用する Eager | 451.85 | 349.78 | 14.139 | 30.170（28.968–31.335） | 0% / 0% | 221.20 / 248 |
| E　Graph 試行 | 431.35 | 333.91 | 14.298 | 31.508（28.463–33.169） | 56.9% / 0% | 254.45 / 462 |
| F　採用する Eager | 446.60 | 345.66 | 14.269 | 30.422（29.865–30.839） | 0% / 0% | 215.25 / 278 |
| F　Graph 試行 | 423.83 | 328.04 | 14.289 | 31.310（28.872–31.696） | 54.9% / 0% | 248.71 / 390 |

A/B はCPU回帰と時間が重なった各2回目を別集計に置き、第4試行を補充した。
その2回の公開は A 38.948秒、B 30.844秒。証拠は `live-summary.json`
の `background_cpu_trials` に保持する。E/F の Eager 2–3回目は
E/F の試行用 allowlist だけを外したスナップショット。実行した
`eager-control/source-files.json` と `graph-trial-allowlist.py` を保管した。
初回の Graph/Eager は E/F で G0/G1 の推論重み・Adam・RNG の保存ファイルが
一致した。構造をまたぐ同一方策や同一試合長は仮定しない。

各試行の行動／学習判断／step は A 5,081/2,621/164、B 5,078/2,620/164、
D 5,088/2,625/168、E 5,091/2,626/168、F 5,088/2,625/168。
Graph は同じ固定テープで短縮し、正規収集の初回も E/F とも短縮した。
3反復では両構成の範囲が重なり、公開中央値は Eager の方が短かった。
E/F の通常経路は Eager。固定診断の capture/replay は引き続き使える。
全HTTP診断では2人目の Join と最後の成功 Act の時刻境界から、実同時稼働
下限を E 256試合、F 255試合と確認した。両方の要求値は256。F については
ログ時刻の精度内で256試合すべての重なりを確認できていない。
`concurrency-{e,f}.json` に時刻と128ペアのログ SHA を保管した。

E/F は D に対し、固定 PPO と正規収集の全体時間に改善が見られた。
E/F は互いに正規収集の範囲が重なる。F はパラメータ・固定 PPO・Torch
予約量で小さい配置を実現した。A は既定のまま。B の入力方式は維持し、
G は追加しない。対戦能力による選定は今回の範囲外。

## PPO 段階計測と実機 HPO6

単独診断パスは固定 Source PPO 1回につき、2番目の論理ミニバッチに
CUDA profiler を付けた。host の pack 累計は転送・待ちを含み、
forward 累計は pack と loss を包含するため、そのまま足し合わせない。
計時済み3反復の中央値には混ぜない。計測付き更新の重み・Adam は全構成で
計時用の固定 Source 更新とバイト一致した。

| 構成 | pack 回数 / host 秒 | H2D MiB | 計画 host秒 | forward・pack・loss host秒 | optimizer発行 host秒 | 診断 step CUDA kernel数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 927 / .947 | 385.9 | 2.143 | 7.044 | .240 | 6,614 |
| B | 927 / .924 | 385.9 | 2.299 | 6.276 | .238 | 5,725 |
| D | 1,854 / 1.787 | 895.6 | .311 | 8.109 | .263 | 6,932 |
| E | 1,854 / 1.807 | 895.6 | .289 | 7.389 | .220 | 5,935 |
| F | 1,854 / 1.750 | 895.6 | .286 | 7.356 | .230 | 5,964 |

`ppo-profile-*.json` と `.trace.json` に host/device の時間と出力形状を保存した。
この trace の optimizer、forward、backward は同じ診断 step 内で追跡できる。
実競合を切り分けるため全HTTP診断は通常の比較から外した。
250 ms 間隔の全デバイス使用量標本は E 222点・最大4,005 MiB、F 218点・最大4,254 MiB。
GPU 使用率と温度の時系列は `live-{e,f}-profiled-04/gpu-device.csv`。
全GPU標本には描画系が含まれ、プロセスの Torch 予約量とは別。

E/F の Graph 試行で初回と再開後の更新前確率を正式原本から再計算した。
E は2,626／2,643判断で最大 `|ratio−1|` が両方4.77e-7。
F は2,625／2,587判断で4.77e-7／9.54e-7。価値の最大差は1.20e-6以下。
データは `owned-ratio-{E,F}-{1,2}.json` と `verify-resume.json`。
通常 Eager でも E/F とも再開から256試合自然終了、G2 公開と標準監査を通過。
再開世代の最大 `|ratio−1|` は E が2,643判断で4.77e-7（累計336 step）、
F が2,587判断で9.54e-7（累計332 step）。
`live-{e,f}-eager-check-02/verify-resume.json` と `eager-owned-ratio-{E,F}-2.json`。

実機 HPO6 は A–F すべてで seed17、学習64判断、学習率のカテゴリ軸を持つ
study の in-space control 1試行、自然終了の評価1ペアを実行した。Model5 は
収集8並列、A は既存対照設定に合わせ16並列。評価は4枠以内。
各試行の正規 Source、公開 checkpoint、評価の固定重み、学習・評価の
GPU退役、提案ハッシュ、Optuna `COMPLETE` が一致した。
`hpo-smoke-receipts.json` と `hpo-smoke-*-v3/` に検証結果と受領証を保存した。
Model5 の2枠目に別学習設定を materialize する検証も CPU で実施した。
ここで確認した実行資格はこの HPO6 の機能スモークと、既存の型・容量・
原本検査を通る固定アーキテクチャの学習設定に限る。正式条件の長期探索、
外部 seed 取り込み、品質比較、通常採用の判断は未実施。
