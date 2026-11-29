# TestServer 起動スキーマv2の検証

[ADR0087](../adr/0087-testserver-startup-v2.md) · [v2管理用TOML](../../configs/test-server-startup-v2.toml)

## 結果

- 管理用TOMLを `gf_cli validate` で検証した。旧版とv2対応版の実サーバーで起動・停止が
  成功し、両方のHTTP情報がv1であることを照合した。
- v1の200応答を全応答ログで確認した。v2では200・201・201・503のうち503の要求・応答だけを
  診断アーカイブで確認した。正常な `errors` の空ログを正常に破棄できた。
- RTX 5070 TiのModel5 W8、seed 17で、8試合と256試合がそれぞれ全件自然終了し、
  正式Source監査と1回のPPO更新・公開を確認した。256試合では受理行動5,088件、GPU推論3,938件、
  収集8.89秒、公開まで21.86秒だった。各条件1試行の動作確認である。
- 起動形式、設定の不一致、外部URL、ログ診断、Rustの収集と停止の対象回帰は108件成功、
  既存の実サーバー試験4件は実行条件に応じてスキップされた。独立アーキテクチャ・正当性レビューに
  ブロッカーはなかった。

## 証跡と実行範囲

- [実サーバーの診断テスト](/mnt/gf_data/testserver-startup-v2-20261129/live-capture.json)
- [8試合の監査](/mnt/gf_data/testserver-startup-v2-20261129/games-8/trial-01/verify.json) ·
  [256試合の監査](/mnt/gf_data/testserver-startup-v2-20261129/games-256/trial-01/verify.json)
- [Simulatorの識別](/mnt/gf_data/testserver-startup-v2-20261129/overlay-provenance.json)

実サーバー試験は、固定済みv1バイナリと計測専用V3スナップショット
`ca20539425d9304b2c69269a3a66c59a3f514fe6` に対して実施した。学習実行では計測用の
Python・Native双方のピンを照合し、管理用v2設定と通常の診断保持・Source監査を使用した。
通常プリセットでの切替には、起動スキーマv2に対応したV3の固定版の採用が必要である。

## Simulator正式採用後の照合

Simulatorの `main` で保存設定を正式採用したコミット
`f22580c160ba257d663c3ea32bd255c6720288c0` を、隔離したソースからビルドして起動した。
Model5が使う現行固定版 `997a0de59a456dd84699605c178f12ec74addf84` と照合した結果は以下のとおり。

| Simulator | 起動通知 | `/v3/info` | カタログ |
| --- | --- | --- | --- |
| 正式保存設定版 `f22580c` | v2、`errors` | HTTP 404。`/v2/info` は200 | `public-ja-v3` |
| Model5固定版 `997a0de` | v1 | HTTP 200 | `public-ja-v4` |

この照合時点では両コミットを含むブランチが存在しなかった。`2205363` で正式統合した後の
新規HPOへの採用は [ADR0088](../adr/0088-simulator-v3-startup-v2-adoption.md) に記録した。
[両サーバーの起動・HTTP照合結果](/mnt/gf_data/simulator-official-startup-v2-20261129/compatibility.json)

対象回帰コマンド

```sh
python -m pytest -q tests/test_runtime.py tests/test_hpo_http_diagnostics.py \
  tests/test_rust_player_matches.py tests/test_http.py tests/test_rust_player_process_cleanup.py
```
