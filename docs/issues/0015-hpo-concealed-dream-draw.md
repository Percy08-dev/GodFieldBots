# HPO6が〈夢〉の非公開ドロー通知を拒否する

修正先はGodFieldBots。修正版Simulator `9e47d4c`、Action profile
`card-instance-simulator-v2-shared-20261124` のrun
`ab9b6c5c-0753-43fe-bc2f-01edb232f390` で、第7更新からの再開が
第8回の収集 `batch-000007` のペア `p65` で停止した。

Player 1がrevision 6で夢見る帽子を2枚使った。GameSeedは
`2c3b618c-9551-5e99-8166-373b6a15caf5`、Game IDは
`01M85M5F0FXP2A3G5PNJ4S93NT`。応答はHTTP 200でrevision 7への
更新を返した。1回目の引き直しで取得した手札は2回目に捨てられ、
公開投影は当該8件の `artifact_drawn` を `definition_id: "concealed"`
として返した。Simulatorはこの表示で当時の手札の実体を伏せる。
[Simulatorの公開投影](../../../GodFieldSimurator/src/engine/observation/mod.rs)

NativeのAct確認はすべての応答イベントをカードIDの名前空間で検査し、
この通知を `event identifier namespace mismatch` で拒否する。実行と
同じSHA-256の拡張で、記録から取り出したイベントの拒否を再現した。
Pythonの構造化イベント検証も `unknown public event-time definition namespace`
を返した。対象試合のReplayには7手の受理があり、終局レコードはない。
進捗の256件は収集処理が終端を報告した件数で、自然終局数とは異なる。
[NativeのAct確認](../../native/src/player_runtime/http.rs)・
[Nativeのイベント検査](../../native/src/card_instance_dto.rs)・
[Pythonの構造化イベント検査](../../src/gf_common/structured.py)

HTTPログの保存先とSHA-256。

```text
/mnt/gf_data/ppo-hpo/mlp-256-convergence-1000-dream/http-logs/9b5e1b7a16a14655a1fbb6116009865a/batch-000007/b000007-p65-umliz6oq/http.jsonl.zst
4add80850394c81b6c1c7e43360e37be28b0d44e2c5943d9fb39c83b4436634c
```

第7更新の重み・再開用状態のハッシュは照合済み。runは
`failed` / `quarantine=true`、第8更新の確定記録は存在しない。
再開経路では元の `paused` 状態を要求する。
[再開条件](../../src/gf_cli/rust_player_entry.py)

## 固定版Simulatorで確認した再現

保存HTTPログから受理済み7手を取り出し、元のGameSeedと同じ
TestServerで再生した。TestServerのSHA-256は
`f95fadbc8eaad23fbe63e17ac9bdb0ebeca4b237956dedeab09d86f30cfd94bc`。
最後の応答とrevision 7のPlayer 1 Observationは保存ログと一致し、
同じrevisionのActionOptionsも取得できた。
[7手と期待結果](cases/0015-concealed-dream-draw.json)

| 確認した公開応答 | Player 1の引き直しによるドロー |
| --- | --- |
| Actionの受理応答 | 18件中8件が `concealed` |
| Player 1の `/events` と `/replay` | 受理応答と同じイベント列 |
| Player 2の `/events` と `/replay` | Player 1のドロー通知は0件 |

このSimulatorの公開投影は、〈夢〉中に引いて同じ処理内に手札から消えた
カードの表示を確定できないとき、`artifact_drawn` の定義ID欄に
`concealed` を置く。固定カタログのカードIDとは別の値で、この投影の
回帰テストが既にある。学習にはSimulator仕様 §21.1で許可された、同じ
行動者の公開イベントだけを使う。再生用GameSeedと両席のActionは診断資料。
[投影テスト](../../../GodFieldSimurator/src/engine/observation/mod.rs)・
[学習入力契約](../../../GodFieldSimurator/docs/spec/07-external-interfaces-adapters.md#211-standard-learning-input-contract)

## 修正範囲と検証に必要な情報

| 処理 | 現行の確認箇所 |
| --- | --- |
| 公開イベントを受理する | Rustの `card_instance_dto::event` はAct応答、プレイヤー履歴、Native Journal読戻しで共有される。PythonのCardInstance HTTP検証は保存応答を受理する。構造化履歴の `_validate_events` は同じマーカーを拒否する。 |
| 区間トークンを作る | PythonとRustの `structured_tokens` がイベントの定義IDを既存語彙へ照合する。両者の既存欠損値は `MISSING = 1`。 |
| 履歴を集計する | Pythonの `exact_history_tail` とRustの `frame_tokens_context` は区間トークンとは別にカード定義別カウントを求める。 |
| 原本を再検証する | EventBankとJournalは公開イベントの生値と順序でプレフィックスをハッシュ化し、保存後の監査はその列から特徴を再構築する。 |

修正候補は `artifact_drawn` の厳密なフィールド値 `concealed` を受理し、
特徴上だけカードIDを既存の欠損値にする方式。ドロー件数、行動者、イベント順序と
生値を保持し、カード定義別カウントへの加算を省く。コード実装前のレビューでは
この扱いを適用する既存レイアウトの範囲と、Native配布物の対応確認方法を決める。
[Python区間トークン](../../src/gf_common/structured_tokens.py)・
[Python履歴集計](../../src/gf_common/structured_history.py)・
[Rust区間トークンと履歴集計](../../native/src/structured_tokens.rs)・
[公開ID受理の先例](../adr/0040-guardian-acted-public-id-union.md)

回帰確認では、上記7手のAct確認からrevision 7の次の候補生成まで進むこと、
8件の生イベントがJournalとReplayの照合を通ること、Python・Rustで欠損値と
件数が一致することを確認する。任意の未知IDや `artifact_used` などへの
`concealed` は拒否するケースに含め、既存の保存fixtureで互換性を確認する。
