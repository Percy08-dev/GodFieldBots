# Native PPO ロールアウト JSON の zstd 保存計測

2026-12-04 に [ADR0120](../adr/0120-zstd-native-rollout-manifests.md) の実装を
`/mnt/gf_data`（`/dev/sde`、ext4）で計測した。基点は Bots の `9ccdddf`。
Model5 W8 の親 `04193f29-f40e-4402-a906-d7ff9277bb6e` のバッチ5、299、749
（Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、ロールアウト schema 10）を
固定プリセットの Python 3.14.10 と標準ライブラリの zstd 1.5.7 で測った。

各バッチの同じ JSON オブジェクトを無圧縮とレベル3の zstd でそれぞれ3回保存した。
試行順を交互にし、バッチ299は先に zstd を測った。通常の保存は JSON の直列化から一時ファイルの
公開までを計測した。HDD への書き出しを含めた比較では、公開後に計測用のファイルと
ディレクトリの `fsync` を加えた。読み込み前には `POSIX_FADV_DONTNEED` を指定した。
これは OS へのヒントで、ホストやデバイスのキャッシュは制御していない。
全18試行で、保存時の SHA-256 を検証して読み、元の JSON オブジェクトと一致することを確認した。

## 結果

時間は各3回の実時間の中央値。矢印は無圧縮から zstd への変化を示す。

| バッチ | ファイル容量 | 公開まで | 公開＋計測用の同期 | SHA-256 照合付きの読み込み |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4.08 → 0.42 MiB | 15.4 → 17.0 ms | 114.9 → 75.8 ms | 32.5 → 17.8 ms |
| 299 | 5.97 → 0.63 MiB | 23.0 → 25.5 ms | 114.8 → 90.5 ms | 51.4 → 25.0 ms |
| 749 | 5.80 → 0.61 MiB | 19.9 → 20.3 ms | 115.5 → 91.0 ms | 56.1 → 20.4 ms |

容量は約90%減った。公開までの中央値は0.4～2.5 ms増え、同期込みでは21～34%短くなった。
バッチ749の zstd 試行の1回は同期込みで267 msかかった。
読み込みは45～64%短くなった。計測範囲は JSON の保存と読み込み。
ゲーム収集、GPU 更新、全体の HPO スループットは計測対象外。

### CPU 時間と SHA-256

| バッチ | 公開までの CPU 時間 | 読み込みの CPU 時間 |
| ---: | ---: | ---: |
| 5 | 16.0 → 17.7 ms | 16.3 → 17.1 ms |
| 299 | 23.9 → 26.5 ms | 26.9 → 23.9 ms |
| 749 | 20.6 → 21.0 ms | 22.5 → 19.2 ms |

| バッチ | 無圧縮の SHA-256 | zstd の SHA-256 |
| ---: | --- | --- |
| 5 | `6913a1d37af85c5569bd798c6bf98936eada1725ccdafceffa3b4a5efbd1999c` | `ab8f8c81c83e9a33491227fb415f521eaf650ecea3b6f26986e6e22a9594d217` |
| 299 | `99c6a84e7c0a7b19a4c4736df140aa1c82e2e0e688e0c102d4e981a61f8ec7a5` | `3e2cebdd6e0d646f08ee2b441f3cc3ce983999bad3947590938bb8980164831a` |
| 749 | `6dffc516fd637bb97bf98be16f0709e5fa2c77ac5a66323d48785d424c83ad6e` | `a5842d8a15bec82bb136ab0f329daf6df44716d9b04fb38bfd5013338848bf9f` |

## 互換性の確認

- 固定 Model5 wheel `40e3a332e4213139c3d2c3393edfa09943b9b5b5a9a76de191f857440295cd73` の環境で
  `gf-bots hpo validate --config configs/hpo/model5-w8-grouped-v7.toml` が通過。
- 同じ Python 環境で下記5ファイルのテストは89件通過、1件スキップ。
- `python tools/check_config_presets.py --base-ref 9ccdddf` は HPO 22版、通常訓練19版、固定ファイル86件を照合。
- 広範囲のテストはサンドボックス内で完走しなかった。最初の旧 HPO 再開テストの失敗は
  変更前にも再現し、学習用 subprocess の Unix ソケット作成時の権限エラーだった。同等の制限を外し、
  その再開テストと旧 HPO 書き込み・構造監査のテストを個別に実行したところ2件とも通過。
- 実ゲームを伴う HPO の新規実行・再開は未実施。

```sh
pytest -q -o addopts= tests/test_native_rollout_metadata.py tests/test_rust_ppo_live_source.py \
  tests/test_rust_ppo_pack.py tests/test_rust_player_campaign_factory.py tests/test_rust_player_cold_decode_cap.py

pytest -q -n0 'tests/test_hpo_owned_restore.py::test_pause_resume_original_generation_no_history_replay[mlp]' \
  tests/test_hpo_update_storage.py::test_actual_common_hpo_writer_and_full_structural_chain --tb=short
```
