# Native PPO ロールアウトの zstd 保存計測

2026-12-04 に [ADR0119](../adr/0119-zstd-native-ppo-rollouts.md) の保存・読み込みを
`/mnt/gf_data`（`/dev/sde`、ext4）で比較した。Model5 W8 の親
`04193f29-f40e-4402-a906-d7ff9277bb6e` から、序盤・中盤・終盤の数値バッチを使った。
計測コードは Bots の `b76146d13138eb27b7c12ad5e656218fa3f6ee9d` を基点とする ADR0119 の実装。
当該 run の Simulator は `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、ロールアウトは
schema 10。計測は Model5 プリセットの Python 3.14.10、Torch `2.14.1+cu132`、
標準ライブラリの zstd 1.5.7 で実行した。zstd はレベル3で、ウィンドウは 2 MiB。

各バッチの同じテンソルを、圧縮あり・なしで各2回新規保存した。
バッチ5・749は無圧縮→zstd→zstd→無圧縮、バッチ299は逆順にした。保存時間には
`torch.save`、ハッシュ計算、ファイルとディレクトリの `fsync`、公開を含む。
保存後に `POSIX_FADV_DONTNEED` を指定し、`read_pt` で開き直した。
この指定は OS へのヒントで、ホストやデバイスのキャッシュ残存は制御していない。
読み込み時の任意 SHA-256 照合は既定どおり省略した。各回の読み込み後に全テンソルストレージが
元のバイト列と一致することを確認した。元バッチの取得と一致比較は計測区間の外。

## 結果

時間は各2回の中央値。矢印は無圧縮から zstd への変化を示す。

| バッチ | ファイル容量 | 保存の実時間 | 読み込みの実時間 | 読み込みの CPU 時間 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 79.67 → 3.22 MiB | 0.684 → 0.323 秒 | 0.569 → 0.331 秒 | 0.279 → 0.342 秒 |
| 299 | 144.48 → 6.17 MiB | 1.159 → 0.446 秒 | 0.989 → 0.525 秒 | 0.423 → 0.544 秒 |
| 749 | 149.83 → 6.50 MiB | 1.154 → 0.362 秒 | 0.993 → 0.467 秒 | 0.423 → 0.483 秒 |

容量は約 96% 減り、同期を含む保存の実時間は 53～69% 短くなった。
読み込みの実時間はこの条件で 42～53% 短くなり、読み込みの CPU 時間は各バッチで増えた。
計測範囲は数値ファイルの保存・取得。ゲーム収集、GPU 更新、全体の HPO スループットは計測していない。

## 互換性の確認

- Model5 プリセットの環境で `gf-bots hpo validate --config configs/hpo/model5-w8-grouped-v7.toml` が通過。
  Native wheel のソース識別子は `40e3a332e4213139c3d2c3393edfa09943b9b5b5a9a76de191f857440295cd73`。
- 同じ環境で `pytest -q -o addopts= tests/test_native_rollout_metadata.py tests/test_rust_ppo_pack.py tests/test_rust_player_campaign_factory.py`
  の53件が通過。旧形式と圧縮形式の数値読み込み、保存物の照合、起動設定を対象とした。
- テスト用の CPython 共有ライブラリーをリンクした
  `cargo test --offline --locked --manifest-path native/Cargo.toml --lib structured` は103件通過、11件は opt-in。
- `python tools/check_config_presets.py --base-ref HEAD` は HPO 22版、通常訓練19版、固定ファイル86件を確認。
- 下記の関連 Python テストは292件通過、3件スキップ。変更した Python ファイルの Ruff と、
  変更した `src/` の4モジュールの mypy も通過。
- 拡張テストで `tests/test_sequence_benchmark.py` の2件が失敗した。旧 NPZ の
  `bank-000000.npz` と `manifest['banks']` を参照するテストで、変更前の `HEAD` の作業コピーでも同じ失敗を再現した。
  `tools/benchmark_workload.py` を mypy に含めると、変更前から残る `encode_decision` の import で型検査が失敗する。
- 実ゲームを伴う HPO の新規実行・再開は未実施。

```sh
.venv/bin/pytest -q tests/test_neural_pt.py tests/test_native_rollout_metadata.py \
  tests/test_rust_ppo_pack.py tests/test_rust_ppo_live_source.py tests/test_native_benchmark.py \
  tests/test_structured_lineage.py tests/test_hpo_owned_snapshot.py tests/test_hpo_owned_persist_quota.py \
  tests/test_rust_player_owned_packing.py tests/test_structured_learning.py tests/test_performance_measurement.py
```
