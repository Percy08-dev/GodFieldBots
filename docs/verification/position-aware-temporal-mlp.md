# Model5 Position-aware Event Pooling と Temporal MLP の検証

旧 Model5 の検証記録。記載の構成を再実行する場合は当時のコード・設定を使う。凍結アーカイブは `/mnt/gf_data/model5-parallel-base/legacy-workspace.tar.gz`。[現行の共通ベース](model5-parallel-base.md)


平坦化 E・時間軸圧縮 F と B の入力再利用は
[Model5 主幹簡略化の検証](model5-simplified-temporal-trunks.md)を参照。

対象は Model4 A、Event MLP の B、Temporal MLP の C、両方を使う D。
通常採用と HPO 資格化は保留。固定入力と実収集の計測はそれぞれの
母集団と分母で報告する。 [設計](../design/position-aware-temporal-mlp.md)

## 実行条件

- Bots ベースは `a4ee1be` と計測開始時に作業ツリーにあった
  ADR0076/0077 の採用変更。Simulator は Git revision
  `997a0de59a456dd84699605c178f12ec74addf84`、API v3、
  catalog schema 2、direct-defense Action profile。Journal6、
  candidate-columns-v2、canonical Rust PPO Source。 [Simulator 採用記録](simulator-v3-direct-defense.md)
- RTX 5070 Ti（16,303 MiB）、driver 610.88、Torch 2.14.1+cu132、
  IEEE FP32、AMD Ryzen 7 9800X3D 16論理CPU、CPython 3.14.10、
  Rust 1.99.0、native system allocator。seed 17、256試合・同時枠256、
  Tokio 16ワーカー、形成待ち1ms、推論幅32、候補チャンク256、
  4 PPO epochs、論理 minibatch 64。HPO の上書き後は意思決定・
  Actor/Critic の隠れ幅192、手札要約192。実フレーム幅675、
  Actor の展開相当幅1,496。D の W=8。
- 設定、固定リプレイ、raw timing、テスト、停止済み親は
  `/mnt/gf_data/model5-temporal-mlp`。アプリ内部の SQLite 原本と
  Simulator の staging は通常経路の tmpfs を使い、耐久原本と正式
  Source を指定ドライブに公開する。

## 共通実装と性能改善の棚卸し

| 現行実装・採否の根拠 | Model5 への適用 | 確認方法 |
| --- | --- | --- |
| 局面・カード・位置別射影と候補256チャンク。 [ネットワーク](../../src/gf_models/structured_network.py) | A–D が同じ actor/critic、候補全体の正規化と無効候補 mask を共有 | 参照の forward と backward、候補境界の回帰 |
| Rust dispatcher、幅32、64候補／16イベントの床、Graph の固定枠。 [推論の採用記録](rust-player-cuda-batch-inference.md) | A は計測済みの Graph、B は同じステートレス配線と Eager fallback、C/D は同じバンク・採点経路と受理 ticket | B/E/C 固定入力。C/D の窓は checkpoint、B/W、dtype と所有席で分離 |
| ブロッキング転送と CPU `torch.multinomial`。pinned/nonblocking 試作は詰め込み費用で見送り。 [比較記録](../superpowers/plans/2026-11-21-rust-cuda-inference-performance.md) | A–D は既存の送信と結果の一括 D2H、参加者別抽選を共有 | レシピと数値試験で同一。GPU 抽選は既存運用の採用項目に含まれない |
| native Source の直接ビュー、padding group 計画と ordered fallback。 [PPO 採用記録](ppo-update-adoption.md) | A/B は同じパック、C/D は固定窓の同一フレーム参照を整理して一度符号化。候補と PPO vectors は現在の selected endpoint | 旧順序・Source の回帰、選択外履歴への限定アクセス、CPU Adam 再開 |
| FP32 カテゴリ一括 scatter、単一候補チャンクの直接 backward。 [ADR0076](../adr/0076-packed-hpo-mlp-training-operands.md) · [ADR0077](../adr/0077-packed-hpo-fixed-frame-graph.md) | 同じカテゴリ処理と候補スコアリングに接続し、複数チャンクは既存再計算に従う | 固定フレーム prefix と mixed E、履歴 gather の出力・勾配 |
| 幅16固定フレーム学習 Graph。 [ADR0077](../adr/0077-packed-hpo-fixed-frame-graph.md) | A は採用済みプロファイルで利用。B/C/D は同じ prefix の Eager。Model5 で Graph を有効化できる実測・pool の資格確認は未実施 | Model5 の Eager と参照計算を照合。Model5 の推論・学習 Graph parity は NOT_RUN |
| GRU/Transformer の shared-prefix と TBPTT。 [ADR0074](../adr/0074-rust-player-sequence-hpo.md) | C はイベント GRU を共有。C/D の有限意思決定窓には hidden state の TBPTT が不要 | 既存 sequence を回帰し、窓内各フレームの勾配を確認 |
| Rust 原本生成、HTTP 検証とキャッシュ、Journal の一括受付、tmpfs→ext4、Replay、Source。 [ADR0075](../adr/0075-rust-rollout-journal.md) | 同じ原本から学習し、各 Model5 記述子の入出力・重みと版を照合する | 実収集と独立監査の結果を下記へ記録 |
| 候補等の追加 Graph はプール占有と効果、学習幅32は元採用との差、GPU事前展開は保持量で見送り。 [推論比較](../superpowers/plans/2026-11-21-rust-cuda-inference-performance.md) · [PPO 比較](ppo-update-adoption.md) | 追加の候補 Graph・幅32学習・GPU常駐展開は適用対象外。Inductor、イベント直パックは Model5 での実測差が未確認 | 現行の固定 prefix と Eager の区別を記録 |

## 再現手順

```console
python tools/model5_comparison_config.py D /mnt/gf_data/model5-temporal-mlp/example-d --updates 2
run_id=$(python -c 'import uuid; print(uuid.uuid4())')
experiment_id=$(python -c 'import uuid; print(uuid.uuid4())')
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/rust_player_operation.py \
  --config /mnt/gf_data/model5-temporal-mlp/example-d/config.toml \
  --run-id "$run_id" --experiment-id "$experiment_id" --learning-seed 17 \
  --mode fresh --pause-after-update 1
```

Model5 の運用試行は同じソースから作った
`tools/build_rust_player_wheel.py` のホイールを使う。再開
は同じ ID と設定で `--mode resume` を使う。構成を変更する場合は
生成手順に B、C または A を指定し、別ディレクトリを使う。
`tools/model5_fixed_inference.py --help` の入力は実収集の
`numeric/batch-000000`。候補・イベントの値と履歴は全構成で
固定し、各人の決定順に再生する。仮想のゲーム進行または
キュー待ちを持たない診断であり、GPU Eager の壁時間を比較する。

## 独立レビューと検証の状況

- 事前アーキテクチャレビューは READY。配送と Act ACK の境界、
  退役 ticket、履歴アクセスの権限、記録上の版の一致、Graph 入力や
  射影の所有権を確認した。
- 独立実装レビューでは、再開と評価・Replay が Model5 の版を
  正しく処理するよう修正した。アーキテクチャ適合レビューでは、
  CPU staging が backward まで保持する全履歴スラブと、推論時の
  一時テンソルの重なりを容量判定に加えた。修正版の再レビューは
  READY。B の上限変更も同一入力テストと両方の再レビューを通過した。
- Rust 回帰 `cargo test --locked --offline --manifest-path native/Cargo.toml --lib --quiet`
  は262 PASS、14 ignored。最終 wheel の対象 Python 回帰は295 PASS、
  5 SKIP。Model5 の独立参照、B/C/D 構成、保存・Adam 再開、評価、
  Model4 の既存の数値・Source 経路を含む。Ruff、mypy 49ファイル、
  モデル一覧20ページ・SVG13点、`git diff --check` が PASS。
- RTX の最終 wheel で `GF_RUN_CUDA=1` の有限窓 PPO 数値照合と
  W=1/8/32 の実割当量試験は4 PASS。
- 最終検証 wheel SHA-256 は
  `9efb41afcd01fb11f7a1eba28bd6602624f819d4ce45998a5b1d925bfbc64f84`。
  ネイティブソース fingerprint は
  `679d5c589307c5041a907c33dff0032e8bd855d700f47772eb4c6d37ee22c367`。
  過去の比較用 wheel と最終 wheel を `wheels/` と `wheels-final/`
  に保持した。 `native-rust-tests-final.log` と `native-wheel-final.log`
  に各実行のログがある。
- A の標準 sealed-pack SHA-256／正式 Source 監査は PASS。
  任意の完全再構築は1試行で12 GiBの scan budget を越えて失敗し、
  その数値は A の標準収集の適格性と別に記録する。

## 実収集と PPO

actions/s は全席の受理済み行動を、decisions/s は native 推論サービス
が受理した方策要求を、それぞれ保存された collection 秒で割る。
収集〜公開は host telemetry の collection と update と save の
境界。VRAM は当該プロセスの Torch アロケータの allocated 最大値。
各試行で全256試合が自然終了した。実同時枠は256。別の D 試行で
成功した2人目の Join の応答時刻上限から最後の成功 Act の要求
時刻下限までを集計した。128個のペアログから各回256区間が得られ、
実同時稼働の確認下限は初回・再開とも255試合だった。

| モデル | パラメータ数 | actions/s | decisions/s | PPO 更新秒 | 収集〜公開秒 | Torch peak MiB | 評価勝率 | 採否 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A 現行最適化済み | 1,739,906 | 494.87 | 383.35 | 13.024 | 27.704 | 256.2 | NOT_RUN | 対照 |
| B Event MLP＋現在 MLP、初回実装 | 1,755,010 | 417.13 | 323.07 | 55.439 | 72.394 | 211.6 | NOT_RUN | 容量計算の対照 |
| B Event MLP＋現在 MLP、容量修正後 | 1,755,010 | 464.86 | 360.04 | 12.503 | 30.725 | 211.6 | NOT_RUN | 保留 |
| C Event GRU＋Temporal MLP | 1,852,898 | 389.53 | 301.80 | 17.259 | 35.765 | 213.4 | NOT_RUN | 保留 |
| D 共通 Eager 経路、細かい区分 | 1,868,002 | 247.28 | 191.39 | 15.021 | 40.089 | 213.5 | NOT_RUN | 計測対照 |
| D Eager、区分を最適化 | 1,868,002 | 447.86 | 346.63 | 15.474 | 32.506 | 213.5 | NOT_RUN | 通常採用は保留 |

A は3回の中央値。actions/s は472.27–526.01、PPO更新は
13.004–13.075秒、収集開始から公開の実時差は27.384–29.138秒
（各 phase の純計時合計は27.223–28.985秒）。3回とも
5,081行動、推論3,936行、学習2,621判断、Adam 164 step。
変更開始前の A1 と固定スナップショットの3回は初期・更新後の
重み、Adam state、時間以外の PPO 指標が一致した。
生データは `baseline-a-results.json` と `baseline-a-0{1,3,4,5}/`。

B の初回実装は1回、5,078行動、推論3,933、学習2,620。
C は3回とも5,075行動、推論3,932、学習2,619。C の範囲は
364.71–430.73 actions/s、更新17.239–17.461秒、公開まで
35.440–35.900秒。Adam は B/C で各164 step。各試行の標準
sealed-pack／Source 監査は PASS。C の最終2回は履歴バッファの
容量修正を入れた wheel で計測した。 [検証コード](../../tools/rust_player_verify_operation.py)

B の初回試行は Source とグループに単一判断推定上限（933.6 MiB）
を使っていた。保存された2,620件で形状計画を再実行したところ、
Source 常駐64 MiBと仮定した診断では453グループ、163 staging。
実際の宣言と物理 admission に収まる範囲では227グループ、
staging 0だった。この計画診断の常駐量は推定であり、VRAMの実測
ではない。raw は `live-b-01/shape-planner-diagnosis.json`。
修正版の native B はモデルと binding の宣言済み上限の小さい方
を使う。グループの推定、実デバイス allowance、個々のテンソル、
native pack の実容量は従来の判定を使う。実行と監査は共通の
上限計算を呼ぶ。固定16行の比較では per-endpoint loss、
pre-clip 勾配、Adam state と更新後の方策・価値を照合した。
Actor の最後のスカラーバイアスには丸め差があり、全候補への
一様シフトが正規化で打ち消される。初回試行は旧 producer に
結び付いた実験記録として保存した。 [学習容量](../../src/gf_models/learner_cuda.py)

修正版 B は3回とも初回と同じ5,078行動、3,933推論、2,620判断、
Adam 164 step、標準監査 PASS。451.13–485.09 actions/s、
PPO 12.442–12.974秒、公開まで30.454–32.314秒。生データは
`live-b-0{2,3,4}/`。PPO時間は A の中央値を下回り、収集から
公開までの全体時間は A の中央値を上回った。

D の最初の対照2試行は5,088行動、推論
3,938行、学習2,625判断。本人 C/E の区分下限を1/1から64/16へ
変更し、E=0は独立区分のままとした。2,034→465バッチ、
61,150→10,942空き行、同期を含む forward が15.411→6.484秒。
全2,625の保存済み学習行動インデックスは一致し、保存された
選択 log-prob 差の最大は `2.38e-7`、value は `1.37e-6`。
同じ初期重みを使い、各実行由来の旧確率を用いた更新後の重み
ハッシュには差がある。 [実装](../../src/gf_models/rust_player.py)

区分変更後の D は上の1回に容量修正後の2回を追加し、3回とも
5,088行動、推論3,938、学習2,625、Adam 168 step。
409.47–471.15 actions/s、PPO15.172–15.906秒、公開まで
32.230–33.195秒。すべて標準監査 PASS。生データは
`live-c-0{1,2,3}/`、`live-d-0{2,3,4}/`。

細かい区分の D は1更新後に停止し、同一親を再開して2更新目を
公開した。2回目は5,032行動、推論3,905、学習2,607判断、
収集23.514秒、PPO14.951秒、累積 Adam 332 step。
標準監査は両方の Source と保存ペアを検証した。生データは
`live-d-01/`、`live-d-02/`。Source proof の `context_costs` は
従来の全履歴／TBPTT 会計。有限窓の実符号化行数は learner の
計測項目で読む。

最終の D も、全 HTTP ログを採取する別試行を同じ親から再開し、
2更新と両世代の標準監査を通過した。各回256試合が自然終了し、
累積 Adam 332 step。初回の5,088行動と再開後の5,010行動を
確認した。この試行の時間は通常比較の中央値に含めない。
生データは `live-d-concurrency/`、標準監査は
`verify-standard.json` と `verify-resume-standard.json`。

| D 初回 PPO | approx KL | entropy | policy loss | value MSE | clip fraction | mean / max grad norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 細かい区分 | .002563 | 2.37060 | −.00347 | .49047 | .01076 | 8.34 / 69.40 |
| 64・16区分 | .002394 | 2.37083 | −.00313 | .49053 | .01010 | 8.31 / 69.40 |

独立レビューでは D の実収集から初期重みを照合した12判断を
抽出し、CPU の学習用 packed forward で保存済み CUDA 選択確率
を比較した。最大 `|ratio−1|=2.39e-7`、value 差 `1.67e-6`。
続く全2,625判断では `|ratio−1|=4.77e-7`、value 差 `4.29e-6`。
保存元の checkpoint hash、選択表、Numeric8 ハッシュを照合して、
CPU の学習用 planned window で再計算した。raw は
`live-d-01/frozen-parity-cpu.json`、コマンドは
`tools/model5_frozen_parity.py <parent> <output> --update 1`。
この診断は保存配列の比率を照合し、Journal 原本からの完全再構築
には既存の別の source 監査を使用する。

## 同じ固定入力を使う推論

A の初回 Source から2,621判断、候補261,247件、イベント18,242件を
発生順で再生した。各構成の同じ初期 seed を使い、Eager、B=32、
ウォーム1回前の cold 計測と warm 3回を分けた。C/Eの床64/16の
162バッチで全構成は同じレイアウトを使う。D の細かい区分は同じ
判断で502バッチ。以下の throughput は入力準備、H2D、採点、D2H、
CPU抽選を含むローカルリプレイの値。

| 構成 | cold 秒 | warm 秒の範囲 | warm decisions/s 中央値 |
| --- | ---: | ---: | ---: |
| A Eager | 1.349 | .963–.983 | 2,698 |
| B Eager | 1.342 | .948–.976 | 2,751 |
| C Eager | 1.488 | 1.125–1.150 | 2,296 |
| D Eager、細かい区分 | 3.463 | 3.008–3.151 | 843 |
| D Eager、64・16区分 | 1.504 | 1.104–1.116 | 2,370 |

CUDA events を使った別のプロファイルでは、A/B/C/D のフレーム
処理は計614/563/655/565 ms、C/D の有限窓は187/168 ms。
D の再開時 `forward-window-v1` の範囲では、GPU kernel 833、
memcpy 44、CUDA stream synchronize 10。範囲は少数の推論バッチ
に限る。固定 Source 全体での PPO の A–D 同一入力比較は NOT_RUN。
詳細な shape、padding、p50/p95/p99、転送とアロケータ計時は
`fixed-{A,B,C,D}/inference*.json`、集計は
`model5-comparison-results.json`。

## 評価予算

A–D について、同じ256試合同時設定で既存の Eval6 ランタイムの
メモリ admission を実行した。4件とも GPU worker の集計上限を
超えて拒否された。対 Heuristic / Refresh の勝率、同一意思決定数
・wall time での学習曲線と信頼区間は NOT_RUN。評価側の同時枠を
固有に admission できる実行設定と、同じ評価 seed・席のパネルが
必要。1更新の学習指標を勝率や収束の根拠に用いない。

小規模の D は既存 `gf_cli hpo run` の Eval6 をおこなった。
学習側は8試合、4同時、4使用判断、1更新。評価側は4 seedを
両席で実行し、G0 と G1 の各8試合が自然終了した。Heuristic
に対しどちらも0勝・8敗・0分。4対の機能確認なので強さの
比較には使用しない。G0 の保存原本と G1 の正式 Source・評価
受領記録を検証し、campaign の結果は `exploratory-only`。
設定・ログ・パネルは `evaluation-d-smoke/` に保存した。

## 採否

Model5 は明示選択式の診断構成として保持する。D の区分変更と
B のグループ予算修正は実測で改善した。D の区分変更後も通常の
収集から公開までは A の中央値を17%上回った。B の PPO 更新は
A より短く、収集から公開までは A より長かった。A を引き続き
既定とし、Model5 の通常採用・Graph・HPO 資格化は保留する。

## 継続検証の開始点

追加検証は前回の raw JSON と現行コードを照合して開始する。
固定 Source での A–D 更新、Model5 の推論・学習 Graph 資格、
同一サンプル数・学習時間での比較品質は開始時点で NOT_RUN。
前回の幅4の D 評価は機能確認として保持する。
[継続計画](../design/position-aware-temporal-mlp.md#追加検証計画)

### 最新 A と固定入力の Graph

現行 A は seed 17、256試合で5,081行動、3,936推論、収集10.769秒、
PPO13.035秒。標準 Source と telemetry の監査は PASS。
この試行の Numeric8 の全2,621判断を固定入力とした。E=0 は128、
E=1 は0、E≤16 は2,610、最大 E=21、最大候補数2,827、
W8 が埋まる判断は1,033だった。
`live-a-01/verify-standard.json` と `fixed-input-distribution.json` に保存。

| 固定入力 | Eager warm 秒 | Graph＋fallback warm 秒 | 専用 pool MiB | 固定入力 B |
| --- | ---: | ---: | ---: | ---: |
| A | 1.013 | .638 | 52 | 771,520 |
| B | .936 | .602 | 54 | 771,520 |
| C | 1.135 | .742 | 52 | 943,808 |
| D | 1.103 | .724 | 54 | 943,808 |

各3回の中央値。B32/C64/E16 の98/162バッチ、2,231/2,621判断
に Graph を適用した。全バッチの候補 log-prob、確率、value、
抽選、RNG state はビット一致。capture は22–26 ms、退役は4–5 ms。
64バッチは対象外の形状を完全な Eager 経路で再生した。
Eager の全再生時間に占める対象形状の割合の中央値は A/B/C/D
で54.7%/53.6%/55.8%/55.6%。件数の60.5%とは分母が異なる。
GPU 実行ログと生タイミングは `graph/{A,B,C,D}.json`。
この観測は fixed tape の資格と性能であり、実収集の利用率とは別。
E=1、長いイベント及び候補チャンクは別途試験する。

幅16の共通学習 prefix は4構成で3 Adam step の出力と更新後
の数値照合を通過した。専用 pool は24 MiB、capture と最初の
forward は約18 ms、warm の prefix＋backward＋Adam は
Eager 約4.6–6.6 ms、Graph 約1.8–3 ms、退役は約75 ms。
Torch の AccumulateGrad ストリーム警告が発生した。
固定 Source 全体での時間と適用率は別に評価する。

### 固定 Source 全体の PPO

最新 A の Numeric8 の全2,621判断を読み取り、記録行動、
advantage、target を固定した。各構成の自身の凍結 G0 で
old log-prob と old value を付け直し、初期 Adam、seed17、
同じ4 epoch・論理64行・164 optimizer step を使った。
実行は共有 learner と Python packing。正式 native Source の
学習権限や世代を発行せず、live Rust staging の時間を測っていない。

| 構成 | Eager 更新中央値 秒 | 範囲 秒 | 符号化フレーム実数 | 参照窓内フレーム数 |
| --- | ---: | ---: | ---: | ---: |
| A | 15.787 | 15.699–15.877 | 10,484 | 10,484 |
| B | 14.619 | 14.399–14.904 | 10,484 | 10,484 |
| C | 17.614 | 17.537–18.168 | 55,837 | 57,080 |
| D | 15.422 | 15.319–15.786 | 55,837 | 57,080 |

すべて3回。初期 `|ratio−1|` 最大は `4.77e-7`、
各構成内の反復では更新後重みと Adam のダイジェストが一致した。
A の保存済み旧値との差は log-prob `4.77e-7`、
value `8.34e-7`。B の旧単判断 envelope を流用した最初の診断は
途中終了し、live B と同じ planner の予算に直して3回完了した。
raw は `fixed-ppo-{A,B,C,D}.json` と
`fixed-ppo-B-old-envelope-not-run.json`。

固定推論では、現在 MLP のままイベント符号化を替える A→B が
約77 ms、有限窓を使う C→D が約32 ms短縮した。PPO の C→D
は約2.19秒短縮した。C/D は4 epoch で A/B の約5.33倍のフレームを
符号化し、物理グループ内の同一フレーム共有で1,243符号化を
避けた。固定計測で D の更新は A と同程度なので、前回の
通常収集〜公開差を PPO 演算だけで説明できない。

幅16 prefix の全 Source での対照は1組ずつ。B の packed
Eager→Graph は13.567→12.176秒、replay 433/927。
D は14.600→14.802秒、replay 9/927。両方とも更新後の重み、
grad と Adam tensors は全件一致した。専用 pool は24 MiB。
B の allocated/reserved は147.36/178→216.27/268 MiB、
D は154.07/192→221.72/314 MiB。
実測から、B に既存 prefix を適用し、C/D の学習は Eager に置く。
raw は `fixed-ppo-pair-{B,D}.json`。

W=4/8/16 の同じ論理 minibatch で参照するフレーム数は
35,900/57,080/72,740。論理 minibatch で完全に共有できるときの
unique 数は34,724/53,357/65,398。W8 の現行物理グループ内
共有からさらに減らせる上限は2,480回。これは重複構造の診断で
あり、グループをまたぐ勾配・staging の容量や速度を実測した
結果ではない。raw は `fixed-window-counts.json`。

### Graph を使用した通常収集

同じ seed 17 の各3回、256試合自然終了で標準 Source 監査が
通過した。A の初回は `live-a-01`。追加試行は A/D/B/C と
D/A/C/B の順序で、`live-{a,b,c,d}-graph-0{1,2,3}` に保存した。
一連の試行は後述の planner の参照寿命修正前の計測で、完了した
初回更新だけを集計した。

| 構成 | actions/s 中央値 | PPO 秒 中央値 | 収集〜公開秒 中央値（範囲） | 推論/学習 Graph 率 | alloc./reserved MiB |
| --- | ---: | ---: | ---: | --- | ---: |
| A | 512.93 | 12.924 | 27.173（26.320–29.157） | 61.4% / 有効、率未計測 | 256.2 / 410 |
| B | 501.95 | 11.419 | 25.655（25.076–25.771） | 59.0% / 47.6% | 266.6 / 466 |
| C | 445.14 | 17.450 | 32.272（31.719–33.508） | 55.0% / 0% | 246.3 / 412 |
| D | 482.83 | 15.050 | 30.313（29.796–30.543） | 58.1% / 0% | 246.4 / 414 |

Graph 率は推論バッチ／学習物理グループを分母とする。B の
学習 Graph は実際に434/911回再生した。D の初回では340/595、
C は330/582回推論 Graph が再生された。各構成の行動数は
A/B/C/D で5,081/5,078/5,075/5,088。
Torch 指標はプロセスの割当・予約ピークで、全 GPU 容量は含まない。
従来の D Eager の公開中央値32.506秒より D Graph が短い。
D の公開時間は現 A より長い。B はこの条件で A の公開時間を下回る。

### 評価容量と原本監査

100試合の Eval6 に学習256・評価8を用いる。既存 fresh worker
の12 GiBの集計予算内で、推定ピークは A/B/C/D それぞれ
10,823,037,056 / 7,831,784,960 / 7,752,001,024 / 7,870,244,480 B。
GPU 予算とは別に、A の100試合の独立保存監査で CPU 予約が
12 GiBを超えた。旧監査で保持中12,855,840,546 B、次の要求
53,737,920 B。独立 Eval6 pool だけを対象に、試合を照合した後に
既存の退役処理で復号を返す。候補列・Journal・Replay・両席の
照合と、保存スキーマを保持する。

修正後の A 原本の読み取り専用完全再監査は100試合全件、
両席 Replay 200件、2,341受理行動で PASS。予約ピークは
2,020,569,388 B、39.276秒。旧受領証の再発行は行っていない。
`eval-audit-a-final/observed-audit.json` に検証値を保存した。
別の読み取り専用照合では壁43.702秒、プロセス最大 RSS
180,188 KiB。元の実行設定と GPU 終了記録も照合した。
`a-final-independent-audit.json` に保存した。

最初の D の再開は更新と保存を完了したが、末尾の native
recording 解放に失敗した。52,711,738 B はその実行の
PlayerPpoBatch 1個の予約式と一致する。GPU と Graph は終了済み。
計画の再帰クロージャが同じ所有者を保持することを GC 無効下で
再現し、左右の容量チェックと順序を保つ反復処理に変更した。
失敗した試行は成功した再開として集計しない。

修正後の `live-d-graph-04` は fresh と resume を各256試合
実行して G2 を公開し、両世代の標準 Source 監査に通った。
各回5,088/5,010行動、累積332 Adam step。再開した G2 を
ロードし、同一2,621判断の Graph／Eager で確率・価値・抽選
と RNG state が全行ビット一致した。
`live-d-graph-04/verify-resume.json` と
`graph/D-resumed-g2.json` に保存した。
同じ通常実行の保存済み rollout を、各更新前の重みで全件
再計算した。初回2,625判断で最大 `|ratio−1|=4.77e-7`、
再開後2,601判断で `9.54e-7`。value 差最大は
それぞれ `4.29e-6` と `2.86e-6`。
`live-d-graph-04/frozen-parity-g{0,1}.json` に保存した。

### W の固定入力比較

| D・Eager | warm 中央値 秒 | decisions/s 中央値 | 最大 allocated / reserved MiB |
| --- | ---: | ---: | ---: |
| W4 | 1.183 | 2,215.00 | 206.76 / 272 |
| W8 | 1.196 | 2,191.48 | 206.85 / 272 |
| W16 | 1.218 | 2,151.66 | 207.04 / 274 |

seed17、各3回。同一 Numeric8、C/E/B を固定し、互換性のない
窓の重みを流用しなかった。W4/16 はこの profile の収集 Graph
の対象外。ここでは窓の内容と候補の順序の再生を照合する。
`window-{4,8,16}/inference.json` に shape、padding、区間時間と
CUDA events の別計測を保存した。W 別の学習と対戦品質は
W8 の品質比較と区別する。

| W | 固定 Source PPO 秒（3回中央値） | 符号化フレーム | 物理グループ / 転送 | Eager 実収集 PPO 秒（1回） | Eager 収集〜公開秒（1回） |
| --- | ---: | ---: | --- | ---: | ---: |
| 4 | 18.116 | 35,523 | 947 / 6,657 | 17.199 | 33.928 |
| 8 | 15.422 | 55,837 | 927 / 5,562 | 15.502 | 30.948 |
| 16 | 16.351 | 70,190 | 927 / 5,562 | 15.192 | 30.668 |

すべて固定 Source 2,621判断、4 epoch、同じ順序。W4/16 は
seed17で別々に初期化し、A Source に対し専用の旧確率・旧価値を
凍結した。W4 は約1.182 GBの論理上限、W8 は1.449 GB。
短い W4 でも物理分割と転送が増え、固有の演算量だけで差を
説明できない。Eager 実収集は各256試合、全原本を標準監査し、
W4/8/16 で5,081/5,088/5,078行動。W8 の Eager は Graph
追加前の固定ソースで今回再走した。Graph 付き W8 の3回中央値
30.313秒は別の比較。実収集の W4/16 は
`live-d-w{04,16}-01/verify.json`、W8 Eager は
`live-d-eager-check-01/verify.json`。
W4/16 の対戦品質は NOT_RUN。各幅を同じ初期評価・10,000判断
・評価パネルで比較すると2本、合計20,000判断が追加で必要。

### 同時稼働とカーネルトレース

`live-d-graph-05` の全 HTTP＋短区間 CUDA profile は通常計時と
別の診断実行。128個のペアログ、256試合の時刻区間から実稼働
下限255を確認した。2人目の成功 Join の応答時刻上限から最後の
成功 Act の要求時刻下限までを重ねた。256同時の厳密な確認は
未達。この診断の全デバイス使用量は250 ms間隔224点の標本で
最大4,133 MiB。表示系も含み、過渡ピークとプロセスの Torch
allocated/reserved とは別。

同じ2つの C64/E16/B32 グループを指定した追加 D プロファイルは
Eager の kernel launch API 1,000回に対し、Graph は通常 launch
24回と graph launch 2回。実行 kernel イベントは1,074→1,108、
memcpy event は52→16、stream synchronize は10→10。ここでは
GPU の仕事量の削減より CPU launch の集約を確認した。
計時の中央値には含めない。raw は `graph/D-matched-*.trace.json`
と `graph/D-matched-profiles.json`。

境界試験は E=1 の Graph、E=0 の fallback、全2,827候補を持つ
fallback でビット一致した。値・抽選・RNG を照合した合成形状と
元 Source の範囲は `graph/D-boundary-cases.json`。

### 10,000判断と65秒の品質比較

学習 seed 17、学習256同時と評価8同時。50個の共通評価 seed
を両席で使う。比較に使う累計時間は収集から公開までの区間を
学習回ごとに足し、評価実行時間を除く。A の宣言外 control は
除外し、幅192の宣言内試行を採る。

```console
python tools/model5_comparison_config.py D /mnt/gf_data/model5-followup/quality-example \
  --updates 6 --evaluation-concurrency 8 --evaluation-pairs 50 \
  --decision-budget 10000 --checkpoint-updates 0 1 2 3
python -m gf_cli hpo run --config /mnt/gf_data/model5-followup/quality-example/config.toml \
  --mode fresh --progress off
```

実測では `GF_BOTS_PERFORMANCE_DIAGNOSTICS_DIR` を各構成の既存
ディレクトリ、`GF_BOTS_PERFORMANCE_OBSERVATION_ID` を構成名に
設定し、学習 CPU thread 数は1。A は Graph 拡張前の固定済み
ソースを使った。Model4 の最適化条件に差はない。raw は
`quality-{A,B,C,D}/`、集計コマンドは `quality-summary.py`。
欠けた学習時間の prefix を補間せず、再標本化は seed ごとの
両席を一組とする。異なる学習 seed への一般化は対象外。

A の10,000判断は G4、112.146秒。最新の65秒以内は G2、
5,253判断、53.838秒。G4 は独立再監査で5勝・2分・93敗、
G2 は既存 receipt で4勝・2分・94敗。G4 の証拠は正式 final
receipt が欠けた元の実行と、保存済み原本の読み取り監査を紐付けた。

D の G4 は10,000判断、137.731秒。100試合をすべて完了し、
正式 seed receipt は7勝・2分・91敗。A との差は +2ポイント、
共通 seed ペアの95%区間は −2〜+6ポイント。
65秒以内の D は G1、2,625判断、37.701秒、1勝・2分・97敗。
次の G2 は5,226判断、70.556秒、5勝・2分・93敗。
65秒以内の A との差は −3ポイント、同じ区間は −7〜0。
D の固定 checkpoint、正式 seed receipt と終了証明は保存済み。
後段の study 履歴監査中に host が終了し、proposal-level
objective は未発行。履歴再開時の共有 pool 監査は復号を一括保持
する。元の D 原本から計算した復号・検証の保持下限は
11,995,534,234 B、後続の metadata copy は少なくとも
1,011,827,200 Bで、重なりだけで12 GiB枠を122,459,546 B
超える。実行時例外の個別行は記録されていない。共有 pool の
履歴再監査は別の所有境界として保留する。
`quality-D/parents/campaign/proposals/000000/seeds/17/evaluation.json`
と `quality-partial-AD.json` が比較に使った証拠。

B の G4 は10,000判断、110.320秒、6勝・2分・92敗。
A との差は +1ポイント、ペア95%区間は −2〜+5ポイント。
65秒以内の B は G2、5,252判断、52.613秒、4勝・2分・94敗。
次の G3 は7,830判断、82.309秒、4勝・2分・94敗。A との差は
0ポイント、ペア95%区間は −3〜+3。B のキャンペーンは
`exploratory-only` で完了した。

D の第4更新中には、別実行の保存配列を使う低優先度の CPU
比率照合が約11秒重なった。D の65秒比較に用いる世代は
この重なりより前に公開済み。正確10,000判断の D の累計
wall time から、並行 CPU 作業の影響は差し引いていない。

C の G4 は10,000判断、134.577秒、6勝・3分・91敗。
65秒以内は G2、5,147判断、64.078秒、4勝・2分・94敗。
次の G3 は7,791判断、100.517秒で5勝。A との10,000判断の差は
+1ポイント、ペア95%区間は −2〜+5ポイント。65秒に採った
C/A の勝利結果はこの seed パネルのペア単位で一致した。
C のキャンペーンは `exploratory-only` で完了した。

| 構成 | 10,000判断 秒 | 勝/分/敗 | 勝率（ペア95%） | 65秒以内 G / 判断 / 秒 | 勝/分/敗 | 勝率（ペア95%） |
| --- | ---: | --- | --- | --- | --- | --- |
| A | 112.146 | 5/2/93 | 5%（1–9%） | G2 / 5,253 / 53.838 | 4/2/94 | 4%（1–8%） |
| B | 110.320 | 6/2/92 | 6%（2–11%） | G2 / 5,252 / 52.613 | 4/2/94 | 4%（1–8%） |
| C | 134.577 | 6/3/91 | 6%（2–11%） | G2 / 5,147 / 64.078 | 4/2/94 | 4%（1–8%） |
| D | 137.731 | 7/2/91 | 7%（3–12%） | G1 / 2,625 / 37.701 | 1/2/97 | 1%（0–3%） |

各行 seed 17、各点で対 Heuristic、50 seed・両席の100自然試合。
初期は各1勝・2分・97敗。失敗件数はこの各パネルで0。
ペア単位の bootstrap 10,000反復で、学習 seed の分散は含まない。
10,000判断の A は上述の読み取り再監査で、他の表の値は
実行時の正式評価 receipt を使用した。座席と seed 別の結果、
checkpoint hash、判定時間とペア差を `quality-results.json` に保存。

次段階の数量目安は、同じ10,000判断と5パネル設計を A/B の
追加2学習 seed で反復する場合に40,000判断・2,000評価試合。
より長い25,000判断を A/B と3学習 seed で測る場合は150,000
判断と、5パネルなら3,000評価試合。今回の短期比較から
通常採用・長期の勝率・初期化をまたぐ優位は判断しない。

今回の対象 CPU 回帰は308件通過。幅変更、Graph、Source と
保存を含む。別の範囲では既存の
`test_cold_source_requires_receipt_contract_matching_collection` が
HEAD に定義のない `strength_powder_runtime_receipt` を import して
停止した。

### 継続検証の採否

A を既定として維持する。B は今回の通常収集で A より
公開までの中央値が5.6%短く、65秒時点では同じ4勝。
追加 seed を優先して確認する実験候補。C はイベントと
有限窓の要因切り分けに使う。D は固定形状の推論 Graph に
効果があったが、公開時間は A より約11.6%長い。10,000判断の
対戦差の区間は0を含み、65秒時点での優位は確認できなかった。

今回実測した範囲に限定して B/C/D の推論 Graph と B の学習
prefix を使う。C/D の学習は Eager。D の履歴再計算をさらに
減らす設計や W の変更は未採用。W4/16 の品質、複数学習
seed の長期比較、全実行区間の CPU/GPU プロファイル、共有 pool
での D study 履歴再集約、256同時の厳密な確認は残る。
モデルの通常採用と HPO 資格化は保留する。

独立レビューと修正後の再レビューは READY。修正後 D の
再開・Source 監査、更新前 ratio と更新後 Graph 照合を実施。
旧 D Eval6 の2つの8試合パネルも再監査し、保存済み manifest
と Source digest が一致した。実行・データ指標の集計は
`/mnt/gf_data/model5-followup/live-comparison.json` と
`quality-results.json`。グラフ図はネットワーク構造の変更がなく、
既存 diagram fingerprint の検査を通過した。
