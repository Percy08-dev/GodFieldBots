# PPO HPOの設定と実行

MLP・GRU・Transformerそれぞれのモデル構造とPPO設定を、同じ学習決定数で
比較する経路です。受入状況と実行した検査は
[検証記録](verification/ppo-hpo.md)、契約は
[ADR0037](adr/0037-ppo-hpo-foundation.md)にあります。
機能確認の結果から方策の強さや探索に十分な試行数を判断しません。

## 実行環境

Python3.14のGIL有効版を使います。学習とニューラル推論はCUDAが必須です。
Optunaは`hpo` extraの5.0.0だけを使用し、通常のCLIやbaselineでは読み込みません。
GPU Torchは`torch-cuda` extraです。CPU用`torch`と同時指定しません。
Rust前処理を指定する場合は、現行ソースに一致するnative版と追加HPO capabilityが
必要です。対応しないnative版からPythonへ自動で切り替わりません。
nativeの構築・reader・allocatorの条件は[README](../README.md)も参照してください。

Simulatorは設定に記録した修正版を事前に用意します。HPOはSimulatorを変更・
再ビルドしません。本人に見えるObservation・Events・許可されたActionOptionsの
入力境界、候補生成、自然終局報酬とγ=1は固定です。

## Campaign TOML

モデル種別・探索段階ごとに別campaignを作ります。TOMLの最上位に次を指定します。
実験用の探索範囲・試行数・seed群・学習量には既定値がありません。

| 項目 | 値と意味 |
| --- | --- |
| `schema_version` / `kind` | `1` / `"ppo-hpo"` |
| `base_experiment` | 同じモデル種別の修正済みmodel3・train実験TOMLへのパス |
| `model_id` | `"mlp"`、`"gru"`、`"transformer"`のいずれか |
| `stage` | 探索段階を示す名前 |
| `trial_count` | 探索空間内で提案する件数。重複・失敗も数える |
| `decision_budget` | 各学習seedの損失に使う一意な意思決定数D |
| `learning_seeds` | 重複のない学習seed配列 |
| `evaluation_game_seeds` | 共通評価GameSeedのcanonical UUID文字列配列 |
| `sampler_seed` / `startup_trials` | 提案seedと初期ランダム探索の件数 |
| `session_seconds` | 正常な学習run・評価の完了境界で停止するセッション予算 |
| `run_wall_seconds` | 各runの元の実時間予算。再開時も延長しない |
| `space.parameters` / `space.coupled` | 下記の探索項目・条件付き組合せの配列 |

相対パスはそのcampaign TOMLのディレクトリを基準に解決します。
`[model]`、`[training]`、`[inference]`で探索前の設定を上書きできます。
探索に使わない項目はこの設定で固定されます。MLPのTBPTT長など、動作に影響しない
項目は実効設定の識別前に正規化します。

`[[space.parameters]]`には`path`と`kind`、分布に対応する項目を指定します。
`path`は`model.hand.kind`、`training.adam_learning_rate`などのモデル・学習項目です。
運用上限やEventの最大記録数は探索項目にできません。

| `kind` | 必要な項目 |
| --- | --- |
| `categorical` | `choices`。層幅の配列なども一つの選択肢にできる |
| `int` | `low`、`high`、必要なら`step` |
| `float` | `low`、`high`、必要なら`step` |
| `log` | 正の`low`、`high` |
| `fixed` | `value` |

条件付き項目は`when`に「先に確定する設定パス → 有効にする値の配列」を指定します。
Attention幅とheadsなどは`[[space.coupled]]`の`name`、`paths`、`choices`で成立する
組合せを一緒に提案します。`when`も指定できます。未使用の条件付き項目を
別の実効設定として重複学習しません。収集試合数は8の倍数で指定します。
設定・分布の具体的な閉じた形式は
[config実装](../src/gf_cli/hpo_config.py)と
[探索設定](../src/gf_training/hpo_config.py)に定義されています。

既定モデルと既定PPO recipeの対照を必ず実行します。呼び出し側が指定した固定値で
対照を置き換えません。対照が探索範囲内なら1提案として数え、範囲外なら追加対照として
保存し、samplerの学習履歴には混ぜません。どちらも同じDと学習seed群を使います。

### 次回のPPO設定探索で固定するモデル

2026-11-15の合意では、MLP・GRU・Transformerとも主要部の幅192、主幹2層を
採用します。モデル構造自体のHPOは後段に回し、この段階ではPPOの学習設定を
探索します。既存の動作確認用campaignやモデルの既定値は変更しません。

新しい各モデルのcampaignには、次の固定overrideを設定します。
`model_id`と`base_experiment`はモデル種別ごとに指定します。

```toml
[model.state]
hidden_sizes = [192]

[model.hand]
hidden_sizes = [192]
latent_size = 192

[model.temporal]
hidden_size = 192
num_layers = 2
feedforward_size = 384

[model.heads]
actor_hidden_sizes = [192]
critic_hidden_sizes = [192]
```

MLPの主幹2層はframe projectionと追加の全結合層を数えます。GRUは2層、
Transformerは2ブロック・4heads・FFN幅384です。`feedforward_size`は
Transformerでのみ有効で、他のモデルでは既定値に正規化されます。
状態・手札encoderとActor/Criticの隠れ層数は各1段を維持し、カード埋め込み、
状態encoder出力幅、Event encoderなどは既定値を使います。
総パラメータ数はMLP約174万、GRU約215万、Transformer約230万です。

必須の対照は従来どおり既定モデルと既定PPO recipeを使います。上記の固定値で
対照を置き換えません。探索範囲・D・試行数・seed群・運用予算は別途設定し、
新しいcampaign・study・保存先を使います。ここでは学習や探索の実行を開始しません。

## 手動で行う学習量の予備検証

既定PPO設定で短い学習を実行し、実際の試合数・学習診断・最終方策の評価を
見て次の学習量を決めます。初回用は
`configs/hpo/budget-probe-{mlp,gru,transformer}-d10000.toml`です。
これは探索範囲や収束予算を確定する設定ではありません。

既知の実行失敗: 初回MLP実行では、既定対照と幅192設定の両方が13更新後、
「土石流」への「エンゼルアーマー＋虹のカーテン」という防御で拒否されました。
[調査記録](issues/0010-hpo-stopping-armor-response-contract.md)に公開入力・候補判定・
エラー伝達の問題を記録しています。所有者確認に従うrules-v2で候補判定と虹の先頭制約を
修正し、対応nativeもこの環境へ反映済みです。[検証記録](verification/defense-priority-owner-adoption.md)
は単体・native・全体検査とテスト側修正の結果を示し、実際のD10,000完了は未検証です。
旧署名のデータは互換対象にせず、元の失敗campaignは保持します。新しい保存先
`runs/ppo-budget-probe-v2`でfresh実行し、旧campaignをresumeしません。
公開入力で攻撃元を確定できない場合、条件付き特殊効果を持つ防具の併用は完成候補に
含めません。単独のatomic候補は残します。元エラーが管理エラーに覆われる問題は別件です。

この予備検証では更新途中の定期評価を無効にしています。Model4の停止条件には
Dと更新・時間・保存の上限を使います。ここで実行するのは
**Dの異なる独立学習による学習量の比較**です。同じ親を1,000試合で評価し、
その重みから10,000試合へ継続する方式には追加実装が必要です。
通常の`train --pause-after-update`はModel3用で、このModel4設定には使えません。

| 設定 | 初回用の値と意味 |
| --- | --- |
| モデル | 幅192・主幹2層を固定 |
| `decision_budget` | 10,000。損失に使う一意なlearner意思決定数で、試合数ではない |
| `learning_seeds` | `[17]`。最初の学習挙動を観察する1seedで、seed間の安定性は未評価 |
| PPO | 既定recipe。epochs4、学習率0.0003、minibatch128など |
| `space.parameters` | `training.epochs=4`の固定提案。ランダムな設定探索はしない |
| `trial_count` | 1。ただし探索空間外の既定対照を追加するため、合計2設定を学習 |
| 評価 | 共通32GameSeed×席交換で、各設定64試合。既存heuristicに対する最終D方策の評価 |
| 収集 | mixed16、1更新16試合、同時2試合・参加者worker4個 |
| `run_wall_seconds` | 7,200秒。各run・評価の運用上限で、収束に十分な時間という意味ではない |
| `session_seconds` | 14,400秒。正常なrun・評価の完了境界で休止 |
| `operating.max_updates` | 1,000。D到達前に上限・期限へ達した親は未完了で、目的値を持たない |
| 対戦履歴の原本DB | `D:\godfield\ppo-budget-probe-v2\<model>\d10000\originals`（WSLでは`/mnt/d/godfield/...`） |
| その他の保存 | 数値配列・チェックポイント・管理情報は現状WSLのext4側。容量上限100GiBは容量の事前確保ではない |

必須の既定対照が`proposals/000000`、幅192の固定設定が`proposals/000001`です。
既定対照はモデル構造も既定値を使います。PPO設定だけの効果を判断するときは、
幅192の設定同士を比較します。D10,000が1,000試合程度になるとは保証しません。
実際の累計試合数を測り、その結果から次のDを調整してください。

### 初回の実行

リポジトリのルートで、GPUを利用できる既存の`.venv`を使います。
以下はBashまたはZsh用です。`pilot_model`を`gru`または`transformer`に
変えると対応する設定を使えます。各モデルは順番に手動実行します。

```sh
cd /home/percy/develop/GodFieldBots
pilot_model=mlp
pilot_config="configs/hpo/budget-probe-${pilot_model}-d10000.toml"
pilot_root="$PWD/runs/ppo-budget-probe-v2/$pilot_model/d10000"
pilot_campaign="$pilot_root/parents/campaign-01"

.venv/bin/gf-bots hpo validate --config "$pilot_config"
mkdir -p "$pilot_root/logs"
set -o pipefail
.venv/bin/gf-bots hpo run \
  --config "$pilot_config" --mode fresh \
  --campaign-dir "$pilot_campaign" --progress plain \
  > "$pilot_root/logs/campaign-01-result.json" \
  2> >(tee "$pilot_root/logs/campaign-01-progress.log" >&2)
```

`fresh`のcampaignディレクトリは存在していない必要があります。
設定を変えずに別の新規実行を行う場合も、`campaign-02`など新しい名前と
ログ名を使います。GPUを利用できない環境ではvalidateとwatchだけが可能です。
validateは設定・資源見積り・保存先を検査し、GPU起動や実学習は検査しません。

別ターミナルでは、変数を引き継がず絶対パスで監視できます。

```sh
cd /home/percy/develop/GodFieldBots
.venv/bin/gf-bots hpo watch \
  --path "$PWD/runs/ppo-budget-probe-v2/mlp/d10000/parents/campaign-01"
```

`--progress plain`は進捗をstderrへ行形式で出し、上のコマンドは画面表示と
ログ保存を両立します。`auto`はstderrがTTYの場合だけ表示するため、
ログへリダイレクトするときは`plain`を明示します。watchはstdoutへ出力し、
既定1秒間隔で読み取ります。watchのCtrl-Cは監視だけを終了します。

表示項目はモデル、対照/提案、seed、処理フェーズ、commit済みD、更新数、
現在の収集/評価単位の暫定試合数、利用可能なら処理速度・ETA・total loss・
entropy・KLです。`collected-games`は累計学習試合数ではなく、収集batchや
評価が切り替わるとリセットされます。ETAは現runだけの予測です。
詳細なvalue MSEなどは更新記録、診断の追加項目は`watch --once --json`で確認します。
更新から5秒超のsnapshotはstaleと表示され、過去のcomplete表示を現在の稼働や
成功判定に使いません。`telemetry/progress.json`は最新値で、履歴全体ではありません。

### 結果と学習診断の確認

run終了後に結果JSONの`failed_in_session`が0であることを確認し、
inspectで両提案の`recorded_state`が`COMPLETE`になっていることを確認します。
campaignの`status=complete`だけでは、内部の提案失敗がないとは判断できません。
inspectは記録済み状態の構造表示で、独立した成績の再認定ではありません。

```sh
cat "$pilot_root/logs/campaign-01-result.json"
.venv/bin/gf-bots hpo inspect --campaign-dir "$pilot_campaign"
```

各提案の`evaluation.json`には最終評価の`value`、
`seeds/17/training.json`には親ディレクトリの`run_path`があります。
親の`updates/000001.json.zst`以降に各更新の`actual_games`、`accepted_decisions`、
`metrics.total_loss`、`metrics.policy_loss`、`metrics.value_mse`、
`metrics.entropy`、`metrics.approx_kl`が残ります。新しい更新では
`metrics.diagnostics`に次の項目も保存します。

| 項目 | 集計方法 |
| --- | --- |
| `clip_fraction` | PPOが使用した学習対象を全epochで数え、ratioがクリップ範囲外だった割合 |
| `explained_variance` | 一意な学習対象のGAE Returnと更新前の収集時Critic予測で計算。Returnの分散が `1e-12` 以下の場合はJSONの `null` |
| `pre_clip_grad_norm_mean`、`pre_clip_grad_norm_max` | 勾配を蓄積した後、クリッピング前の全勾配ノルムをOptimizer Stepごとに集計 |
| `learning_rate` | 最後のOptimizer Step直前にAdamのパラメータグループから取得した実効学習率 |

自然終局した収集試合数は
`actual_games`を累積して数えます。評価試合数はこの累計には含めません。
最終batchは全試合を自然終了させるため、収集decision数がDを超える場合があります。

次の読み取り専用の例は、終了済みcampaignの更新記録をTSVへ出します。
これはグラフ化・観察用で、Sourceや評価成績を認定する処理ではありません。

```sh
.venv/bin/python - "$pilot_campaign" > "$pilot_root/logs/learning.tsv" <<'PY'
import json
import sys
from pathlib import Path

from gf_training.hpo_update_storage import read_hpo_update

campaign = Path(sys.argv[1])
print("proposal\tseed\tupdate\tgames\tused_D\tloss\tpolicy_loss\tvalue_mse\tentropy\tKL")
for receipt_path in sorted(campaign.glob("proposals/*/seeds/*/training.json")):
    receipt = json.loads(receipt_path.read_text())
    parent = Path(receipt["run_path"])
    state = json.loads((parent / "run.json").read_text())
    games = used = 0
    for number in range(1, state["updates"] + 1):
        generation = json.loads((parent / "generations" / f"{number:06}.json").read_text())
        update = read_hpo_update(parent, number, state, generation["update_sha256"])
        games += update["actual_games"]
        used += update["accepted_decisions"]
        metrics = update["metrics"]
        row = [receipt_path.parents[2].name, receipt["training_seed"], number, games, used]
        row += [metrics.get(key) for key in
                ("total_loss", "policy_loss", "value_mse", "entropy", "approx_kl")]
        print(*row, sep="\t")
PY
```

lossの停滞だけで収束とは判断しません。次のDでの最終評価、entropy・KL・
value MSEの推移、実時間と保存量を併せて見ます。初回の1seed・64評価試合だけで
最適設定やseed間の安定性を判断せず、上位設定の確認ではseed群・評価量も見直します。

### Native HPO6 の学習相手指定

`[training_opponents]` の `version = "2"` で、外側のPPO更新ごとの試合割合を指定する。
対応コード・wheelと受け入れ状況は[検証記録](verification/hpo-selfplay-generations.md)を参照。

```toml
[training_opponents]
version = "2"
generation_interval_updates = 100
weights = { self = 0.5, "gen-1" = 0.5 }
```

標準、Refresh、self、3世代前を使う場合は、別の設定例として次を指定する。

```toml
[training_opponents]
version = "2"
generation_interval_updates = 100
weights = { heuristic = 0.2, heuristic_refresh = 0.2, self = 0.3, "gen-3" = 0.3 }
```

各割合は0以上1以下の有限な値とし、設定全体の十進数の和が厳密に1であることを検証する。
`0.2` と `2e-1` は同じ値になる。0の相手も名前を検査する。G更新ごとに固定版を保存し、
`gen-1` は直近の完了世代、`gen-3` はそこから二つ前を指す。たとえばG=100で550更新後の
収集では、現在はθ550、gen-1はθ500、gen-3はθ300。まだ生成されていない相手を除外し、
残る割合で再正規化する。各試合数を切り捨て、余った試合は最大割合の相手に全て配る。
同率は標準Heuristic、Refresh、self、gen-1以降の距離順で決める。gen-1だけを
指定した設定では、未生成の期間に収集を開始すると実行エラーになる。退避した生成済み
世代も対戦配分に含める。生成済み重みの読み込みに失敗した場合は実行エラーになる。

selfは両席、それ以外は現在側だけを学習する。一つの試合から得られる採用判断数は
対戦ごとに変わる。decision_budgetは実際に損失へ採用する一意な判断数を数える。
学習相手に割り当てた試合数と、評価用のseat-swapパネルは別々に記録する。
既存のv1 mixed-refresh-16-v1と設定を省略した場合は各runの元の規則を使う。

公開W8のNative HPO6 v2学習をCUDAで実行し、学習側のバッチ幅が32のときは、
縮小Eagerが自動で有効になる。現在版・過去版とも、先行転送していないEagerグループの
入力バンクだけを有効行数に合わせて縮める。v2を指定した設定では、縮小Eager専用の環境変数は不要。
公開プリセット `configs/hpo/model5-w8-grouped-v7.toml` には `[training_opponents]` がないため、
そのまま起動すると縮小Eagerは無効。縮小Eagerを使う新規試行には[版7の派生プリセット](#縮小eagerを使うmodel5-v7の新規hpo)を使う。
[縮小Eagerの検証](verification/hpo-w8-optimization-adoption-followup.md#eagerの正式採用と本体での再検証) ·
[CUDA Graphとの正式比較](verification/hpo-w8-current-only-graph.md)

過去版がGPUに収まりきらない更新では、確定した対戦を必要な版ごとに段階実行する。
過去版の不変重みはRAMに保持し、段階の切替時に、必要なら保存PTをRAMへ読んでから
PyTorchで準備済みGPU枠へコピーする。元の試合順・配分で一つの正式Sourceを確定する。
判断予算Dに達した版の評価は、学習親の終了・GPU回収・Source監査の後に行う。

小規模試験は `python -m tools.hpo_selfplay_smoke w8 mixed 新規ディレクトリ` で
公開W8から4相手・8試合×4更新の設定を作成できる。ほかの対応profile、caseは同ツールの
`--help` を参照する。正式な原本にはデータ用マウントを使う。公開W8のA/C/D/E/F
性能試験は `python -m tools.hpo_selfplay_benchmark E 新規ディレクトリ` の形式で
別に作成し、出力されたTOMLをその試験ビルドの `gf-bots hpo run --config` に渡す。
両ツールの生成だけでは試合・更新・評価は実行されない。

### チェックポイントの定期評価

公開CLIの `hpo run` で、campaign schema 4のMLP・GRU・Transformerとschema 5・6の
MLPに設定できます。テーブルの省略または `enabled = false` で定期評価を無効に
できます。定期評価の対象はPPOのコミット済み更新数です。更新0は初期重みです。
次の明示的な一覧は `operating.max_updates = 10000` の場合です。

```toml
[operating.checkpoint_evaluation]
enabled = true
wall_seconds = 1200
updates = [0, 100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000]
retain_updates = []
final_test_game_seeds = ["794a3351-e6a2-4ddb-b1c8-d5049d7675ca"]
```

`updates`を省略すると、上の一覧から `operating.max_updates` 以下の更新を使います。
`wall_seconds`は途中の1評価パネルの予算です。基底設定の終了処理の予約時間より長く、
`run_wall_seconds` 以下にします。途中評価は最初に確定した学習runの期限内に行います。
schema 6では1学習seedの途中停止と再開を同じ監督セッション内で完了させるため、
`session_seconds` を `run_wall_seconds` より長くします。
キャンペーンを別プロセスで再開する場合は、完了済みの学習seedが単位です。
実行が外部から中断されたseedの途中評価は、その実行の診断記録として参照できます。

各パネルで同じ `evaluation_game_seeds` を使い、各seedで同じ対戦相手と席を交換して2試合を行います。
100シードなら1パネル200試合です。Native HPO6 では、`[operating.checkpoint_evaluation]` に次のように指定できます。

```toml
opponent = { heuristic = 0.75, heuristic_refresh = 0.25 }
```

各割合は0から1で、合計は1です。この例では100シードを75組と25組に配分し、150試合と50試合を行います。
整数の組数に割り切れない場合は、端数の大きい相手から残りの組を配分します。端数が同じ場合は識別子の順です。
省略時は全組で `heuristic` を使います。`heuristic_refresh` は version 1、攻撃閾値12です。
評価シードごとの相手は途中評価と最終D評価で共通とし、割合と割り当てを評価記録に残します。
[設計](adr/0107-hpo-weighted-evaluation-opponents.md)

`final_test_game_seeds` は最終比較用の予約で、定期評価・最良Checkpointの選択・
Optunaの目的値には使いません。

候補と学習seedごとに、`proposals/<候補>/seeds/<seed>/checkpoint-evaluations/<更新>/evaluation.json`
へ評価結果を保存します。試合ごとの勝敗・席とGameSeedを残すため、同じGameSeedの
2試合を一組にして評価点の変化や区間推定を計算できます。パネルを開始できなかった
場合や、失敗後の終了を確認できた場合は、その更新の `status.json` に記録します。
最終Dと予定更新が一致する場合は、通常の最終 `evaluation.json` を1回だけ生成します。

同じseedディレクトリの `best-checkpoint.json` には、完了したパネルの中で
`(勝数 + 0.5 × 引き分け数) / 試合数` が最大の更新と推論重みの識別情報が残ります。
同点は早い更新を選びます。予定更新と `retain_updates` の推論重みを保持します。
再開可能な最新CheckpointのOptimizerと乱数状態は既存契約で保存されます。
最終Dの通常評価はOptunaの目的値に使います。更新上限で終わった学習の途中評価は
診断として取得できます。

Trial番号と候補の設定は `proposals/<候補>/proposal.json` にあります。
学習runの `run.json` に、継承と上書きを反映した `effective_config`、各設定入力の
パスとハッシュ、学習seed、使用したコード・Simulatorの識別情報、累計の更新数と
学習対象意思決定数、停止理由を保存します。収集対戦の編成は更新記録から各収集
manifestの `schedule` を辿れます。

### 次の学習量とセッション再開

初回の結果を見て、例えばD30,000やD100,000を次の観測点にできます。
値を採用するかは実測後に決めます。元のTOMLを同じ`configs/hpo`内へコピーし、
次の項目を新しい段階用に変更してからvalidateします。

- `stage`と`decision_budget`。
- `[storage]`の`parent_root`、`numeric_root`、`optuna_path`、`originals_root`。
  `numeric_root`と`parent_root`は同じ値にします。
- 初回実測に応じたrunの時間上限・更新上限・保存容量と、新しいcampaign/log名。

モデル・PPO recipe・学習seed・共通評価GameSeedは、学習量だけを比較するときは
揃えます。新しいDは`--mode fresh`で最初から学習し、重みやoptimizer状態は
引き継ぎません。既存studyのTOMLやDを書き換えてresumeしてはいけません。

`session_seconds`で正常に休止し、結果が`status=paused`となったcampaignだけは、
同じTOML・同じcampaignディレクトリに`--mode resume`を指定して残りの処理を
継続できます。元のrun期限は延長されません。実行中の学習へCtrl-Cを送ることは
正常なセッション休止の代用ではなく、未完了操作は失敗として残ります。

```sh
.venv/bin/gf-bots hpo run \
  --config "$pilot_config" --mode resume \
  --campaign-dir "$pilot_campaign" --progress plain
```

## 常駐workerと進捗監視

schema3の機能確認用設定は`configs/hpo/resident-{mlp,gru,transformer}-smoke.toml`
です。幅192・主幹2層、mixed16、D64、学習seed17、固定提案1件と既定対照を
使います。探索量の推奨値・強さの評価ではありません。新規実験では保存先とDBを
新しくしてください。通常PPOと旧schema1/2はfresh方式を維持します。
保存用と親データ検査用の予算は各1GiBです。親データ検査では保存済みoptimizerの
archive検査にも一時メモリを予約するため、旧256MiB設定はこのモデルで不足します。
192/主幹2層の実機検証と測定範囲は[検証記録](verification/hpo-resident-workers.md)を
参照してください。短い機能確認の結果から、正式な探索量やモデルの強さは判断しません。

常駐方式は最大4物理workerをviewerごとに分離し、試合終了時に履歴・乱数・
GRU/KVなどをリセットします。更新中も実プロセスとVRAM予約を保持し、commit済み
checkpointを保護してから新しい重みを同期します。pauseでは実際に回収し、resume
で再構築します。対応するsource-matched native capabilityが必要です。

```console
gf-bots hpo validate --config configs/hpo/resident-mlp-smoke.toml
gf-bots hpo run --config configs/hpo/resident-mlp-smoke.toml --mode fresh --campaign-dir runs/hpo-resident-workers/functional/parents/campaign-mlp-01 --progress plain
gf-bots hpo watch --path runs/hpo-resident-workers/functional/parents/campaign-mlp-01
gf-bots hpo watch --path runs/hpo-resident-workers/functional/parents/campaign-mlp-01 --once --json
```

`--progress auto`が既定で、TTYのstderrに表示します。リダイレクト時のautoは
表示しません。`plain`は行形式、`off`は表示を止めますが、進捗ファイルの保存は
続きます。最終結果のstdout JSONは従来どおりです。compareも同じ表示設定を使えます。

watchは実行lockを取らず、Torch/Optuna/GPUを読み込まない読み取り専用の監視です。
campaignまたはcomparisonディレクトリを指定し、Ctrl-Cで監視だけを終了できます。
対応する対話端末では同じ画面に最新の観測を表示し、終了時に元の画面に戻ります。
`--once`、`--json`、リダイレクト時は行形式で出力します。
`telemetry/progress.json`は最大64KiBの最新観測であり、再開・Source資格・目的値・
終了確認の権威には使いません。欠落・不正・5秒超の更新遅延はそのまま表示します。

commit済み使用件数/D・更新数・loss/entropy/KLと、暫定試合数・両者の操作数は
区別します。ETAは現runの完了した2更新以降、直近最大3区間から計算し、pauseを
含めません。全campaignの残り時間は推測しません。D到達後も評価・回収を確認する
まで完了表示にしません。管理上の予約量、各プロセスの実測allocator値、未計測の
device全体ピークは別に扱います。進捗保存・表示の失敗は学習条件を変えません。

現在の実装受入範囲と実機検証の状態は
[常駐worker検証記録](verification/hpo-resident-workers.md)を参照してください。

### 定期評価付き Native HPO6 キャンペーンの進捗

`hpo watch` の `--path` にはプリセットの `storage.campaign_dir` を指定します。Model5 W8・グループ探索 v7 の版6の例です。

```sh
configs/uv/model5-v7/.venv/bin/gf-bots hpo watch \
  --path /mnt/gf_data/ppo-hpo/model5-w8-grouped-v7/parents/campaign
```

学習中は更新数と対象バッチの終了試合数、評価中は対象の更新番号と保存済み試合数を確認できます。
端末には直近の確定更新の収集時間、試合/s、行動/s、推論判断/s、更新・保存時間も表示します。
速度は、その更新で完了した試合数、両席の受理済み行動数、受理済みのニューラル推論判断数を
それぞれ収集時間で割った値です。`hpo run --progress plain` でも同じ値を表示します。
評価中も学習の確定更新数が表示されます。キャンペーンの終了と、更新上限などによる個別runの打ち切りは
別々に表示します。同期PPO更新のような処理中は、最後の観測からの経過時間と処理フェーズが表示の手がかりになります。
`hpo run --progress off` でも、この監視用スナップショットは保存されます。
[設計と検証](adr/0109-native-hpo-campaign-progress.md)

監視側に TensorBoard があると、対話端末の同じコマンドでブラウザ用 URL が表示されます。

**Overview** で現在の学習・評価フェーズ、評価点、保存済み試合数と観測時刻を確認できます。
**Time Series** は親 run ごとに確定済み PPO 更新と、確定したチェックポイント・最終評価の
勝率とペアスコアを表示します。停止したキャンペーンでも保存済みの履歴を読めます。
進捗が古い場合は、最後の観測時刻を表示します。

### PPO の学習診断

Model5 v7 compact Eager の `storage.campaign_dir` を開く例です。

```sh
configs/uv/model5-v7-opponents-v2/.venv/bin/gf-bots hpo watch \
  --path /mnt/gf_data/ppo-hpo/model5-w8-grouped-v7-compact-eager/parents/campaign
```

確定した PPO 更新ごとに次の系列を表示します。`epoch/02/approx_kl` と
`opponent/gen-5/used_decision_ratio` のように、Epoch 番号と相手の役割がタグに入ります。
横軸は更新番号です。

| タグ | 観測範囲 |
| --- | --- |
| `diagnostics/pre_clip_grad_norm_*`, `gradient/*` | Adam step 前の勾配ノルム、クリップ閾値、適用割合・回数・平均縮小係数 |
| `ppo/approx_kl`, `diagnostics/clip_fraction`, `policy/*` | 旧方策に対する学習中の KL と PPO Clip Fraction、論理 Mini-Batch 間のばらつき、更新完了時の方策差 |
| `epoch/NN/*` | Epoch 内の損失、Entropy、方策変化、勾配、Optimizer Step、処理サンプル数、時間 |
| `ppo/entropy`, `entropy/*` | 学習 Forward の Entropy、候補数で正規化した分布、選択済み意思決定の有効候補数 |
| `ppo/value_mse`, `diagnostics/explained_variance`, `critic/*`, `advantage/*`, `reward/*` | 学習時の MSE、収集時の価値推定と GAE ターゲット、Advantage、学習対象ステップの報酬 |
| `opponent/<role>/*` | 設定・解決・実収集の割合、各学習席の勝敗、選択済み判断の割合、相手別の学習診断 |
| `progress/*`, `timing/*`, `resources/*`, `evaluation/<kind>/evaluation_seconds` | 試合・行動・ニューラル推論・学習サンプルの各カウンタ、時間、PyTorch の CUDA allocator ピーク |

`policy/final_approx_kl` と `policy/final_clip_fraction` は最終 Adam step 後に当該ロールアウトを
評価した値です。更新 1 と 10 の倍数に点が付きます。候補が一つの判断では正規化 Entropy を
省きます。欠測や定義不能の統計は表示されません。分位点を間引いた大きな更新には対応する
`*_stride` が付きます。CUDA ピークはその学習プロセスの allocator による観測値です。
`timing/cumulative_active_seconds` は収集と PPO 更新・保存の時間の合計です。
[診断の算出方法](design/hpo-learning-diagnostics-expanded.md)

Rust Player のホストが例外を捕捉したときは、起動端末の標準エラーに一次例外の診断を出します。
例外の型、発生箇所、関連する実行・バッチの番号を照合できます。ホストの後処理に失敗した場合は別行に出ます。
HPO の一次例外の診断は、`hpo watch --once --json` が読む `telemetry/progress.json` の
`failure_detail` でも確認できます。ホストがシグナルで終了した場合などは、監督側の `exit-*.json` を確認します。
[失敗時の診断項目](adr/0114-rust-player-failure-diagnostics.md)

対戦収集で失敗した場合は、収集側のキャンセルを始める前に一次診断が更新されます。診断には、取得できた保存段階と
ワーカー内の一次例外、試合の終局内訳、TestServer の終了状態や HTTP 保管の状態が含まれます。
Simulator の規定形式の拒否応答が Actor の結果にあれば、試合識別子と拒否コードも確認できます。
収集のキャンセル処理で失敗した場合は、後続の診断に二次例外が記録されます。
[収集失敗の検証](adr/0115-rust-player-collection-failure-evidence.md)

### 単独 HPO6 ランの進捗

`tools/rust_player_operation.py` は起動時に、そのランの保存先を指定した
`hpo watch` コマンドを stderr に表示します。別端末に貼り付けて監視できます。
最終結果の JSON は stdout に出力します。

進捗表示には、現在の処理フェーズ、バッチ内で終了を受領した試合数、
確定済みの更新数・学習判断数、直近の loss・entropy・近似 KL が含まれます。
直近の確定バッチについて、試合数と両プレイヤーの受理済み手数をそれぞれ収集時間で割り、
`games/s` と `actions/s` を表示します。
経過時間と、進行中は直近の確定間隔から推定した残り時間も表示します。
残り時間の推定には、現在の起動で2つ以上の確定間隔が必要です。
最新の観測は操作記録側の `telemetry/progress.json` に保存します。
以前の単独ランでは、watch が記録済みの世代と更新を照合し、確定済みの値を表示します。
進捗の取得や表示は読み取り専用で、`Ctrl+C` は監視だけを終了します。

#### TensorBoard で学習曲線を表示する

単独 HPO6 ランを対話端末から監視すると、TensorBoard が利用できる環境では
進捗の下に `TensorBoard: http://127.0.0.1:<port>/` が表示されます。
監視用の環境で可視化の依存を入れ、従来どおり親ディレクトリを指定します。

```sh
uv sync --locked --inexact --extra tensorboard
uv run --no-sync gf-bots hpo watch --path /path/to/hpo/parents/RUN_ID
```

URL を開くと、**Overview** と **Time Series** を使えます。

- **Overview** では、ランの状態、現在のバッチ、確定済みの進捗、直近の更新を確認できます。
  現在のバッチにはフェーズ、終了試合数、暫定判断数が出ます。観測できる場合は現在の実行区間の ETA も表示します。
  確定済みの進捗には更新数と判断数の目標が、直近の更新には loss・entropy・近似 KL、
  所要時間、収集速度が出ます。観測の遅れや欠落も同じ場所に表示します。
- **Time Series** では、確定した更新ごとの loss、entropy、近似 KL、その他の学習診断を
  確認できます。横軸には `Step`（PPO 更新番号）を選びます。イベントの時刻には監視側が
  記録を読んだ時刻を使います。

ブラウザの自動更新には、TensorBoard の **Settings → Reload data** を使います。
watch は `--interval`（既定1秒）で観測し、Overview は表示内容が変わったときに、
学習曲線は新しい更新が確定したときに更新されます。

学習ランは読み取り専用で開き、描画用のイベントは監視終了時に片付ける一時領域に
出力します。TensorBoard が使えない場合も通常の監視は続きます。
`--no-tensorboard` で表示を省けます。`--once`、`--json`、リダイレクト時は従来の出力です。
長いランは TensorBoard の標準サンプリングで表示点が間引かれる場合があります。

## 資源と保存先

`[operating]`でRAM・CUDA・Source・数値配列・保存・収集の各予算、対戦並列数、
更新回数上限、保持数、Opponent Poolへの追加間隔を指定します。
初期の管理上限はRAM24GiB、CUDA12GiBで、同時trial数は1です。
共有encoder、実際のworker数、保持中のSource、更新・保存時の共存を共同で検査します。
管理上限はOSによるhard quotaではなく、使用量の観測とは区別します。

### 試合の並列数

HPOでは`[operating]`の`game_concurrency`で試合の同時実行数を指定します。
正の整数を指定でき、従来の固定2試合・4worker上限はありません。
`max_participant_workers`には、両参加者を確保するため並列数の2倍以上が必要です。
既定値は2試合・4workerのままで、3モデルの予備検証設定には明示しています。
4並列にする場合は、既存の`[operating]`内の並列数とworker枠を変更します。
現在の予備検証設定では4並列のCUDA見積りが約15GiBとなるため、既定12GiBの
管理予算も変更が必要です。次は管理予算を16GiBにした例です。

```toml
[operating]
game_concurrency = 4
max_participant_workers = 8
managed_cuda_bytes = 17179869184 # 16GiB; a managed estimate, not a physical fit guarantee.
```

`training.collection_games = 16`は1回の収集で回す総試合数であり、
同時実行数とは別です。実際の同時数はスケジュール内で同時に実行できる
試合数までです。Optunaの提案は引き続き1件ずつ実行します。

並列数を増やすと、参加者プロセス・モデル・CUDA context・キャッシュ等の
使用量が増えます。`managed_ram_bytes`・`managed_cuda_bytes`に対する
既存の見積り検査は継続し、設定予算を超える場合は実行前に拒否します。
この検査は実機での容量保証ではありません。並列数とメモリ予算は利用者が
環境に合わせて設定し、実際にOOMが起きた場合も利用者側で調整します。
OOM後に自動で並列数を下げたり、学習を成功扱いで継続したりはしません。

設定変更は新規実行に適用します。実行中・休止中のcampaignの設定を変更して
resumeせず、新しいcampaign名で`fresh`を使用してください。過去の固定実験条件と
通常実行の2試合・4worker上限は、このHPO拡張では変更しません。

### 保存先の設定

新規の[1,000更新の収束診断](../configs/hpo/mlp-256-convergence-1000-v3-startup-v2.toml)は、
Simulator `2205363` の対戦API V3と、起動スキーマv2のHTTPログ `errors` を使います。
Bot候補生成はこのリビジョンの `defense:direct` を参照します。
収束診断のTOML先頭に新しいIDの生成と `tools/rust_player_operation.py` の起動例を
記載しています。確定済み成果物は `ppo-hpo/mlp-256-convergence-1000-defense-v3-startup-v2`
配下に保存します。
`uv sync --locked --inexact --extra torch-cuda --extra hpo --extra shared-inference`
で依存関係を揃え、統合版に対応したNativeホイールを組み合わせます。この環境の新規ラン用
Pythonは `/mnt/gf_data/simulator-releases/2205363/runtime/bin/python` です。
[旧V3プリセット](../configs/hpo/mlp-256-convergence-1000.toml)で作成した実行を再開するときは、
元のプリセットと記録されたNative環境を使います。旧V3のwheelは
`runs/defense-v3-compat/wheels` にあります。[固定版の採用記録](adr/0088-simulator-v3-startup-v2-adoption.md)

[版固定の256試合プローブ](../configs/hpo/mlp-256-update-budget-probe-dream.toml)と
[プローブのテンプレート](../configs/hpo/mlp-256-update-budget-probe-dream-template.toml)は
Simulator `9e47d4c` を指定します。別の実験ではテンプレート
を `configs/hpo/` 内にコピーし、`stage` と保存先を揃えて変えます。
相対パスの基準はHPO TOMLのあるディレクトリです。過去の収集を再現する場合は
runに記録されたTOML、Simulator、Nativeビルドを使います。

| `[storage]`の項目 | 指定と用途 |
| --- | --- |
| `parent_root`、`numeric_root` | 同じext4パスを指定。モデル・再開状態・更新記録・学習用数値データを保存します。省略時は両方とも`runs/hpo`です。 |
| `campaign_dir` | 任意。`parent_root`配下にキャンペーン管理情報・評価結果・最良チェックポイントの索引を保存します。省略時は`--campaign-dir`が必須です。両方を指定した場合は同じパスが必要です。 |
| `optuna_path` | ext4のSQLiteファイル。試行履歴を保存します。省略時は`runs/hpo/optuna.sqlite3`です。 |
| `originals_root` | 任意。Journal・Replay・候補列・試合結果などの圧縮対戦原本DBを保存します。省略時は基礎実験の保存先を使います。 |
| `destination_capacity_bytes`、`admission_reservation_bytes` | 管理対象の容量上限と開始時の予約。単位はバイトです。既定は10 GiBと1 GiB、テンプレートは100 GiBと1 GiBです。 |
| `windows_c_root`、`windows_c_min_free_bytes` | Windows Cの場所と空き容量下限。既定は`/mnt/c`と1 GiBです。 |
| `ext4_control_required` | 省略時は`true`。親・キャンペーン・Optunaのext4要件を適用します。 |

256試合プローブの実行用TOMLとテンプレートは、HDD上の専用ext4 VHDXを
`/mnt/gf_data` にマウントする構成です。確定済み原本DB、親・数値データ、
Optuna、保持するHTTPログを、このマウントの `ppo-hpo/mlp-256-update-budget-probe-dream`
配下に保存します。
別のマウント先を使う環境では、コピーしたHPO TOMLの保存先を実際の専用ext4に揃えます。
開始時に書き込み可能な専用ext4とtmpfsを確認します。現在の空き容量で
1万更新を完走できるかは別に測定します。

#### 学習の収集作業領域をtmpfsに置く

256試合プローブの基礎実験TOMLには
`collection_work_root = "/dev/shm/godfieldbots/collections"` が設定済みです。
他の通常PPOやHPO6で使う場合は、実験側の `[storage]` に同じ項目を追加します。
通常PPOは実験側の `db_root`、HPO6はHPO側の `originals_root` に
HDD上の専用ext4を指定します。親・数値データも専用ext4に置きます。

収集が完了すると、閉じたSQLite原本を専用ext4へ転送し、実ファイルの
SHA-256、SQLiteと全Packの整合性を確認します。ファイルとディレクトリの
同期後にHDD上のSourceを発行します。次の更新はそのSourceを使います。
収集中にWSLが停止した場合、tmpfsに残った収集データは失われます。
再開の単位は、同じbootで正常に一時停止したコミット済み更新です。
[ADR0065](adr/0065-staged-native-collection-storage.md)

| `[storage.hpo_diagnostics]`の項目 | 任意指定、既定値と用途 |
| --- | --- |
| `http_log_ram_root` | `/dev/shm/godfieldbots/http-logs`。席交換ペアの試合中の生ログをtmpfsに置きます。 |
| `http_log_archive_root` | `<parent_root>/http-logs`。保持するHTTPログをext4に保存します。テンプレートは親の外側で同じ専用ext4上に置きます。 |
| `http_log_retention` | `errors`で異常ペアを保持し、`all`で正常ペアも保持します。 |
| `http_log_compression` | `zstd`でレベル3の`.jsonl.zst`、`none`で生の`.jsonl`を保存します。 |
| `update_compression` | `zstd`で`updates/<更新番号>.json.zst`、`none`で`updates/<更新番号>.json`を保存します。 |

`errors`と`zstd`が通常設定です。`all`と`zstd`は正常時も調査する設定、
`all`と`none`は全件を生JSONLで確認する設定です。`errors`と`none`を組み合わせると
異常分だけを生JSONLで保存します。対象は学習・途中評価・最終評価・候補比較です。
ペア終了後にサーバーの停止を確認し、4xx・5xx、復旧した通信エラー、通信タイムアウト、
試合中断やサーバー異常があれば、前後の通信を含むペア全体を保持します。
保存に失敗したときは診断状態と残存先を記録します。保存先の空き容量は実行前に確認し、
HTTPアーカイブは管理対象の再帰的な容量集計から外します。
HTTPログのペイロードは別アーカイブに置くため、新規実行の原本DBには重複格納しません。

世代記録は保存した更新ファイルのSHA-256を持ち、読み取り時に照合します。
過去のキャンペーンと親は記録済みの保存先とJSON形式を使います。新しい圧縮設定は
新規実行から適用します。

各更新で推論・再開状態を完全に保存し検証してから保持処理を行います。
G0と最新2個以上の再開状態、Pool・評価が参照中の推論重みを保護します。
推論重みの最新保持数・使用決定数による周期保持は別の運用設定です。

## コマンド

HPO のニューラルチェックポイントは `weights.pt` と `resume.pt` です。Native PPO の入力は
書き込み前に zstd で圧縮し、`rollout.pt.zst` と `rollout.json.zst` に保存します。
保存済みの `rollout.pt` と `rollout.json` もファイル名に応じて読み込みます。
`hpo run` の新規・再開、`hpo compare`、監査で PT の内容まで
照合する場合は `--verify-hashes` を指定します。運用中の推論には、現在の世代に
対応する更新時の RAM スナップショットを使います。旧 NPZ run は保存時の Git
リビジョンと実行環境で開いてください。 [PT 保存契約](adr/0094-neural-pt-persistence.md) ·
[Native PPO テンソルの圧縮](adr/0119-zstd-native-ppo-rollouts.md) ·
[ロールアウト JSON の圧縮](adr/0120-zstd-native-rollout-manifests.md)

圧縮済みの JSON は `zstd -dc rollout.json.zst | python3 -m json.tool | less` で閲覧できます。

Model5 は `version = "5"` と `temporal.kind = "parallel-window-mlp"` を
明示する Native HPO6 の構成です。実行レシピは `batched-torch-parallel-window-v1`。
窓幅は1/4/8/16/32から選び、構成ごとに独立した study を作ります。モデルの
記述子と窓幅は study 内で固定し、`training.*` を探索できます。
旧 Model5 の部分設定、記述子、重み・Adam は読み込み時に拒否されます。
`tools/model5_comparison_config.py` で出力した既定の固定試行に学習率軸を
追加する場合、`[space]` の `parameters = []` を外し、次を追加します。

```toml
[[space.parameters]]
path = "training.adam_learning_rate"
kind = "categorical"
choices = [0.0003, 0.00035]
```

外部 `--seed-settings` による Model5 の取り込みは未対応です。
実機スモークと速度計測の範囲は [Model5 検証記録](verification/model5-parallel-base.md) を参照してください。

### 単一共有TestServerでの学習収集

Native HPO6の新規runでは、同じGameplay V3契約の
[共有収集ベース](../configs/experiments/hpo-rust-mlp-shared-testserver-base.toml)を
`base_experiment` に指定できます。Simulatorの固定版は `2e8435e` で、対応するNative wheelを使います。
`training.collection_games` は収集総数、`operating.game_concurrency` はBotsの同時実行上限です。
ベースの `server.shared_max_active_games` がサーバー側の上限となり、
`server.shared_tokio_workers` はSimulator子プロセスだけに適用されます。
共有収集はseedペアごとの論理scheduleとSourceを維持し、学習とは別の評価は既存のペア管理を使います。
再開時は親runが記録した元のプリセットと実行版を使用してください。
[設計と互換性](design/single-shared-testserver.md)

### Model5 v7 の新規 HPO

Model5 W8・グループ探索 v7 の新規キャンペーンには、攻撃候補の順序を修正した収束診断の版6を使います。
版6は `operating.checkpoint_evaluation.runtime = "rust-player-batched-v1"` を指定し、チェックポイントと最終 D に
Rust の対戦ランタイムと共有 CUDA バッチ推論を使います。同じ100シードで席を交換し、各評価点で200試合を
最大16組ずつ実行します。定期評価は更新0・1・10・50・100・200・350・500・750・1,000で行います。
`operating.checkpoint_evaluation.audit_workers = 8` は保存後監査の並列数を指定します。
[版6プリセット](../configs/hpo/model5-w8-grouped-v7.toml) · [入口の統一](adr/0117-model5-v7-canonical-fixed-preset.md)

保存先 `/mnt/gf_data/ppo-hpo/model5-w8-grouped-v7` は版5と共通です。既存の run がある場合は、
稼働していないことを確認して出力ディレクトリを別名に退避してから `--mode fresh` で起動します。

TensorBoard 付きの環境を同期し、リポジトリ直下で起動します。

```sh
uv sync --locked --project configs/uv/model5-v7 --extra tensorboard
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  configs/uv/model5-v7/.venv/bin/gf-bots hpo run \
  --config configs/hpo/model5-w8-grouped-v7.toml \
  --mode fresh --progress plain
```

別の対話端末で、以下の監視コマンドを起動します。

```sh
configs/uv/model5-v7/.venv/bin/gf-bots hpo watch \
  --path /mnt/gf_data/ppo-hpo/model5-w8-grouped-v7/parents/campaign
```

今回の入口統一より前の実行を再現・再開する場合は、記録された設定パス、Git リビジョンと実行環境を使います。
[過去の起動設定の参照先](adr/0117-model5-v7-canonical-fixed-preset.md)

### 縮小Eagerを使うModel5 v7の新規HPO

[版7プリセット](../configs/hpo/model5-w8-grouped-v7-compact-eager.toml) は版6のモデル・PPO設定に加え、
1更新256試合、バッチ幅32、100評価seed、各指定評価点で200試合を最大16組ずつ実行する設定を引き継ぎます。
学習相手v2では、版6のランダム対戦枠を手札更新型へ振り替え、固定世代が揃った後は
標準64試合、手札更新型64試合、直近5世代と128試合を行います。10更新ごとの世代境界も評価します。
保存先とNative wheel付きのuv環境は版7専用です。

```sh
uv sync --locked --project configs/uv/model5-v7-opponents-v2
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  configs/uv/model5-v7-opponents-v2/.venv/bin/gf-bots hpo run \
  --config configs/hpo/model5-w8-grouped-v7-compact-eager.toml \
  --mode fresh --progress plain
```

### キャンペーンの基本コマンド

環境の追加依存を整えた後、同じ環境の`gf-bots`を使います。
`python -m gf_cli hpo`も同じ入口です。

```console
gf-bots hpo validate --config campaign.toml
gf-bots hpo run --config campaign.toml --mode fresh
gf-bots hpo inspect --campaign-dir /absolute/parent-root/campaigns/stage-name
gf-bots hpo run --config campaign.toml --mode resume
```

`validate`は型・次元・探索条件・共同資源とTOMLから解決した保存先を確認します。
実マウント、書き込み可能性と空き容量は開始時に確認します。
OptunaやTorchを読み込まず、学習・Simulator起動・Source資格検査は行いません。
`inspect`も保存記録の構造と記録済み状態を表示する機能で、成績を再認定しません。
`fresh`には新しいディレクトリ、`resume`には同じ設定と保存先を渡します。
`campaign_dir`を設定していないTOMLでは`run`に
`--campaign-dir /absolute/parent-root/campaigns/stage-name`を追加します。

1trialは全学習seedの新規初期化runと、その最終Dチェックポイントの評価です。
最後の収集batchも自然終了まで保存し、残り件数だけを独立した乱数で選びます。
GAEは完全episodeから計算します。評価はGameSeedごとの席交換平均を取り、
さらに学習seedを等重みで平均します。途中の最高成績モデルを自動採用しません。
不足seed・欠落評価・OOM・輸送・保存・cleanup失敗は目的値を持ちません。
途中の成績は、完了した各学習seedの評価receiptに席交換した全自然終局結果と
検証済みprojectionを保存します。全seedが完了するまでtrial目的値にはしません。
世代ごとのlossなどの学習診断は別に記録します。定期評価を有効にすると、
設定された更新数に対応する評価結果を追加で保存します。

新しい探索段階へは、過去提案の`settings-seed.json`を設定だけ引き継げます。
新しいcampaign・studyと現在の設定を用意し、`fresh`へ
`--seed-settings /old/proposals/000000/settings-seed.json`を追加します。
Adam/PPOの設定はrecipeとして引き継ぎますが、重み・optimizerのstate/moments・
試行成績・旧sampler履歴は引き継ぎません。
探索空間・D・評価条件を変えた実験を既存studyへ混在させません。

完了した提案同士の直接対戦は次で保存します。

```console
gf-bots hpo compare --config left-campaign.toml --left /left/proposals/000000 --right /right/proposals/000000 --output /absolute/parent-root/new-comparison
```

両側の全学習seed組合せについて、共通GameSeedで席を交換した表を保存します。
初期実装ではLEFT側の運用・公開入力・推論条件に合うconfigが必要です。
公開`compare`は既存の比較経路を持つHPO構成で利用できます。schema 6のRustキャンペーンを
候補比較として開くには、既存の認証済みキャンペーン制御が必要です。
結果は探索用であり、確認用・最終test・formal/final64/Datasetの資格を与えません。

## メモリ保持の生成元経路（schema4）

新しいresident HPOは、生成したbatchをRAM上で保持し、そのまま学習へ渡す
`schema_version = 4`の明示的な経路です。設定は次を含みます。

```toml
schema_version = 4
origin = "producer-owned-v1"
encoder = "canonical-python"
```

`runtime`のresident設定も必要です。MLP・GRU・Transformerの設定例は
`configs/hpo/owned-mlp-smoke.toml`、`owned-gru-smoke.toml`、
`owned-transformer-smoke.toml`です。元のbaseがRust前処理でも、実行設定は
Python正規encoderを明示して記録します。

ジャーナル・アーカイブ・numeric・チェックポイントの保存を完了させ、
実際に受理されたcommandと両参加者の終端観測から学習batchを構成します。
通常更新では過去sampleの再生や生成物の意味的な再読込照合を行いません。
実行していないparityは`not_run`、Replay照合は`false`と記録します。
Replayの取得・保存は診断用に継続します。

Source2GiB・numeric512MiB・collector2GiBなど既存上限を維持します。
RAM不足時のディスクspoolや暗黙のreader切替はありません。
Model4・Journal6・inference5・resume5と配列layoutは維持し、旧schema3の
strict経路・データ・監査の意味も変更しません。

実装・受入状況と再開・campaign対応範囲は
[ADR0043](adr/0043-hpo-producer-owned-data.md)と
[検証記録](verification/hpo-producer-owned-data.md)を参照してください。
fresh統合・同一コードでのcold再開・campaign/evaluation連携は独立レビュー済みです。
再開時は必要なcontrol・checkpoint・RNG・opponent poolだけを一度読み込み、
次の更新で使わない過去sampleは再生しません。全プロジェクト検証・実GPUでの
新規/再開・campaign/evaluation・18試行の比較と全保存物のstrict監査を実施済みです。
両独立レビューを経て受入済みです。条件・測定範囲は検証記録に従います。短い比較から学習品質や最終testの
成績は判断しません。

## 停止と障害からの回復

セッション予算は実行中の試合やrunを中断しません。閉じた正常終了receiptがある
学習run・評価の境界で休止し、次のセッションで再検証して続けます。
元のrun期限や更新上限でD未達のrunは未完了です。
実行intentだけが残り完了receiptがない操作は、成功らしい親ファイルから復元せず
trial全体を失敗として残します。inner runtimeの正常な更新境界再開とは区別します。

全campaignで一つのGPU admissionを共有します。異常終了後、実際の回収を確認できない
jobが残ると`RECOVERY_REQUIRED`となり、次のGPU処理を拒否します。
flock解放・保存PID・経過時間だけでは回収済みと判断しません。
回復操作には次の二つがあります。

```console
gf-bots hpo recover --ticket TICKET --operator OPERATOR --confirm-environment-restarted
gf-bots hpo recover --ticket TICKET --operator OPERATOR --release-unconfirmed --reason "受付を再開する判断の理由"
```

前者は、実際に環境を再起動して全jobが終了したことを確認した場合に使います。
後者は、終了未確認の事実を残し、残存処理による資源競合の可能性を受け入れて
GPU受付を再開する操作です。再起動を必須にせず、対象ticket・操作者・理由を
別の記録に保存します。実行中の管理処理がlockを保持している間は使えません。
自動解除は行わず、失敗データの資格・評価結果・元の期限も変更しません。
どちらのコマンドも、プロセスの停止や再起動自体は行いません。
