# HPO6 W8 の固定要求によるチェックポイントキューと CUDA ストリームの比較

[自己対戦・固定世代の試験計画](../superpowers/plans/2026-12-05-hpo-selfplay-generations.md) · [先行配置の既存検証](model5-cuda-input-lookahead.md)

版別キューの追加負荷、正式収集のGPU待機、端数グループの改善余地は、追加の診断で照合した。
[複数モデル推論の原因調査](hpo-w8-multimodel-throughput.md)

2026-12-05 JST に RTX 5070 Ti、PyTorch 2.14.1+cu132、Python 3.14.10、Torch CPU 1 スレッドで測定した。公開 W8 の FP32 IEEE Eager 経路、Native 幅32、形成待ち1 msを用いた。入力は公開 HPO6 の旧版で確定した256自然終了試合の2,681判断。学習予算で選んだ1024判断だけでなく、各学習席の完全な系列を再生した。元の候補順、本人の可視数値入力、ゲーム内の順序、チェックポイント、抽選シードを使用した。試合と抽選シードは元の Originals マニフェストと結合した。画面操作、Actor の検索と数値化、HTTP と試合進行、PPO、保存公開は計時区間の外にある。

| 入力・実行物 | 識別 |
| --- | --- |
| 元の Bots リビジョン | `e39daee7ced7ba184756aa16cba296e6189f86d0` |
| Simulator リビジョンと形式 | `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、Journal 6、`candidate-columns-v2`、Numeric 10 |
| Numeric マニフェスト SHA-256 | `2e511b124ead18b77f8b573a9d255e06f4950df668402f68e71da119e87c0db5` |
| Originals マニフェスト SHA-256 | `9063ef3e38e0c77fdc97994ad48bc293ba9570909d3865c530087b1c18e15f80` |
| チェックポイントマニフェスト SHA-256 | `b2bcb28545b611c0c08e19763928b5f6bf61bae2402bab6681caa46727b96429` |
| 重み SHA-256 | `7697d432957efe889bde27730e218aec13b67cac91c19a4b19deb54f4ebc7107` |
| 計測用 Native 拡張 SHA-256 | `78996f822a3d9ce9c9f23928fd141349460a7d5573d79adbafa10d426259beeb` |

## B の固定再生

各席の第 n 判断を同じ順で受け付ける41波を両条件で再生した。第1波は256行。次の波は前の波の Native 応答と履歴更新後に受付を開始した。各行を実際の Native Dispatcher に渡し、同じ PyO3 export、W8 の形状分割・採点、Native 受理と CPU 抽選を通過させた。2版条件は試合単位で同じ重みの2実体に固定し、別のキー、別のパラメータ領域、別の論理キューを確認した。通常の公開サービスの Actor 受付や、H2D 先行転送スレッドを含むオンライン計時は別に必要になる。

通常計時は1→2、2→1、1→2の順。各新規プロセスで初回の後に同じ入力を1周計測した。全件で抽選と次の RNG が完全一致した。1版と2版の間の最大差は log-probability が `4.77e-7`、value が `5.96e-7`。

| 指標 | 1版 | 独立した2版 |
| --- | ---: | ---: |
| 定常判断/秒、中央値［範囲］ | 3,088［3,042–3,102］ | 2,980［2,920–3,013］ |
| 定常処理秒、中央値 | 0.868 | 0.900 |
| 初回処理秒、中央値 | 1.253 | 1.272 |
| サービス初期化と公開秒、中央値 | 0.750 | 0.814 |
| Native バッチ / Eager グループ | 109 / 280 | 126 / 299 |
| 幅32の Native バッチ | 70 | 59 |
| 幅32・候補64・イベント16の実行グループ / 有効行 | 109 / 2,309 | 126 / 2,309 |
| PyTorch allocated / reserved peak、MiB | 71.05 / 98 | 80.90 / 108 |

代表2組目の Native 受付から取り出しまでの待ち。分位値は固定ヒストグラムの下限と上限を ms で示す。有効な行が全て揃うまで波の先頭が待つ計測条件を含む。

| キュー | 行 | 最大深さ | 平均 | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 単一共有 | 2681 | 256 | 26.64 | 14.68–14.94 | 94.37–96.47 | 159.38–163.58 |
| 2版、元のキー | 1395 | 128 | 22.48 | 8.00–8.13 | 92.27–94.37 | 146.80–150.99 |
| 2版、複製キー | 1286 | 128 | 32.66 | 18.87–19.40 | 100.66–102.76 | 176.16–180.36 |

採点担当は1本で、同時進行する採点グループの上限は1。診断のみの先頭24 Native バッチの CUPTI 採取では、CUDA 活動の和集合は1版68.76 ms、2版66.38 ms。ATen のホスト呼び出し区間との交差は60.34 ms、58.54 ms。CUDA launch 呼び出しとの交差は11.78 ms、12.23 msだった。いずれのトレースでも、この再生の受付、Native 取り出し、Native 返却区間で CUDA 活動との交差は観測されなかった。ATen 呼び出し区間には同期待ちも含まれる。プロファイル時間は通常速度の比較に使っていない。全形状、処理時間、バッチ幅分布と3反復分の待ち分布は保存した。 [生データと原本ハッシュ一覧](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/SHA256SUMS) · [CUPTI 集計](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/trace-summary.json)

同じ採取区間のデバイスコピーイベントの所要時間合計は、1版のH2Dが414件・34.104 ms、
D2Hが138件・0.105 ms。2版のH2Dは423件・31.179 ms、D2Hは141件・0.109 ms。
この集計は観測した個々の転送時間の合計であり、カーネルと重なる時間を全体壁時計に加算しない。
[1版のCUDA時系列](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/1-profile.json.gz) ·
[2版のCUDA時系列](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/2-profile.json.gz)

## 同じ Eager グループの1ストリームと2ストリーム

2版条件で実際に取り出された Native バッチを使い、公開経路で同じ形状に分割した299グループを順に再生した。異なるチェックポイントで別試合だけから成る隣接79組は両方を発行してから元の順に結果を取得した。両条件で独立した pinned 入力、CUDA 入力と出力、保留履歴をグループごとに持つ。演算とパディングは共通の公開 W8 Eager 実装を使用した。各グループを1回だけ採点し、CPU 抽選と履歴更新を元の順で行う。

1本または2本の同じストリームを反復間で再利用した。交互3組の定常判断/秒は1本3,503・3,539・3,463、2本3,568・3,618・3,356。両条件の実測最大 allocated は127 MiB、2本を確保した共通のウォーム状態での reserved は196 MiB。いずれも元の2版 Eager 経路との log-probability、value、抽選、次 RNG が2,681件でビット一致した。

別の先頭24組・単一グループの混在区間の CUPTI 採取では、2本の CUDA ストリームでそれぞれ3,713件と326件のカーネルを計測した。実カーネル区間のストリーム間の交差は0。定常速度の範囲は重なり、安定した改善は確認できなかった。この実験の1本・2本は共に同じ先行発行方法を使う。公開の通常時のストリーム数は従来通り。 [同一グループ、速度と数値の照合](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/streams/report.json) · [CUDA の実活動](/mnt/gf_data/hpo-selfplay-w8-checkpoint-replay-20261205/streams/2-chrome.json.gz)

## 再現

使用した Torch CUDA 環境が有効なリポジトリルートから Bash で実行する。Native バイナリの Python ABI はプロジェクトの3.14に合わせる。保存済み GPU アーティファクトは参照のみ。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYO3_PYTHON="$PWD/.venv/bin/python"
cargo build --locked --release --lib --manifest-path native/Cargo.toml
scratch=$(mktemp -d)
cp native/target/release/libgf_native.so "$scratch/gf_native.so"
export PYTHONPATH="$scratch"
base=/mnt/gf_data/gfb-selfplay-A-before-isw78bxe
run=7e2ca178-8cdb-4ebe-a1d1-679f349322c3
common=(--config "$base/config.toml"
  --numeric "$base/parents/$run/numeric/batch-000000"
  --originals "$base/originals/$run/collections/batch-000000/collection.sqlite3"
  --checkpoint "$base/parents/$run/artifacts/000000")
for arm in {1,2}-r1 {2,1}-r2 {1,2}-r3; do
  reference=()
  if [[ "$arm" != 1-r1 ]]; then reference=(--reference "$scratch/1-r1/answers.npz"); fi
  .venv/bin/python -m tools.model5_checkpoint_replay "${common[@]}" \
    --versions "${arm%%-*}" --output "$scratch/$arm" "${reference[@]}"
done
.venv/bin/python -m tools.model5_checkpoint_streams "${common[@]}" \
  --observed "$scratch/2-r1" --output "$scratch/streams" --profile
for mode in 1 2; do
  .venv/bin/python -m tools.model5_checkpoint_replay "${common[@]}" \
    --versions "$mode" --output "$scratch/$mode-profile" --reference "$scratch/1-r1/answers.npz" \
    --profile "$scratch/$mode-profile.json"
done
.venv/bin/python -m tools.model5_checkpoint_trace \
  --cuda "$scratch/"{1,2}-profile.json "$scratch/streams/streams-2-chrome.json"
```

公開 `gf-bots hpo run` の既存 opt-in 診断は、版ごとのバッチ幅、受付から取り出しまでの待ち、キュー深さ、採点形状・ホスト処理時間を記録する。試合の受付、作成、Join、自然終局の初回観測、進行終了、端末レコードの受理、収集 seal を同じ単調時計で記録する。別試合の次回 Join と次回受付は時系列上の次の観測を使う。評価の正の退役証拠と再開証拠は同じ実行・呼び出しの次回の試合受付に結合できる。

```bash
.venv/bin/python -m tools.model5_checkpoint_trace --diagnostics "$diagnostics" \
  --live-supervision-dir "$campaign_directory/supervision/$supervision_id"
```

公開キャンペーンC/D/E/Fと、評価退役から次の収集、試合受付とsealの計時は、別に実行した
正式経路を参照。 [HPO6の正式計測](hpo-selfplay-generations.md)

変更範囲の Python テストは92件合格、27件スキップ。新規4件は実 Native の所有バッファと応答順序、CUPTI イベントの区間集計、試合時系列、評価の実行識別と次回受付の結合を確認した。Native の計測テスト5件と Dispatcher テスト20件は合格。対象の Ruff、6モジュールの scoped mypy、`git diff --check` は合格した。

保存物チェックサム一覧の SHA-256 は `ff3aeb2df3439b66f7bb1fb163d6e9254cdc11ac0d0d3c53639af8569fd898cd`。
