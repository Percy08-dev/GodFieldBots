# Model5 CUDA の満バッチ先行引き渡しの検証

[設計と決定](../adr/0091-full-batch-inference-prefetch.md) · [単一共有 TestServer の基準](single-shared-testserver.md)

## 検証範囲

Model5 W8、通常の共有 TestServer 1ワーカー、同時256試合、seed 17、Native 幅32・形成待ち1 ms、Bot Tokio 16。Simulator `2e8435ee912bd0bf0587c33e16fb1172ce4737a7`、RTX 5070 Ti、Python 3.14、PyTorch `2.14.1+cu132`。Native wheel はソースに対応する CPython 3.14 の release build を隔離 venv に入れる。

Rust の焦点試験は、前の結果が未受理でも満バッチを取り出せること、両バッチが元の pending 上限を使うこと、忙しい間の部分バッチ待ち、期限切れ後の再評価、退役の優先を照合する。Python の焦点試験は、前バッチの採点中に別試合の次バッチが実際に公開済みであること、1枠を超えて取り出さないこと、結果受理・履歴・退役 ACK が実行スレッドで順に進むこと、失敗時の取消と取得スレッドの join を検証する。

実機の機構試験は PyO3 から取得した時点と前バッチの採点・返却を同じプロセスの単調時計で記録する。通常の速度試験では行別の記録を切り、同じ提供版の2条件で現行順序と先行順序を比較する。`native_wait` は実行スレッドが次の仕事を待つ壁時計。先行取得と同時進行する区間を重複して足さない。`next_batch` 呼び出し回数は実際の取得側で数える。

## 満バッチが先に届いた実機証跡

256試合の実機トレースは3,938判断を431バッチで処理した。Python 側が前の結果返却より早く PyO3 から受け取ったバッチが35件あり、すべて32行で、前のバッチの `evaluate_sequence` の開始と終了の間に届いた。先行分の受け渡しから前バッチの返却までは中央値18.95 ms。部分バッチの先行は0件。全256試合が自然終了し、受理行動5,088件、PPO 1更新、公開、Native Source 標準監査まで通過した。これはホストの採点区間との重なりを測った結果である。[集計](/mnt/gf_data/gfb-full-batch-256-otJJSb/mechanism-256.json) · [元の時刻記録](/mnt/gf_data/gfb-full-batch-256-otJJSb/trace/runs/live-1-baseline-256-1/prefetch-trace.json) · [監査](/mnt/gf_data/gfb-full-batch-256-otJJSb/trace/runs/live-1-baseline-256-1/verify.json)

## 通常の256試合の速度比較

同じソース一致 wheel と同じ監督下の入口で、A のみ先行選択を隔離フックで止めた。A→B、B→A、A→B の順で各3回を計測。全6試行で同じ G0 重み、試合・席・抽選シード、3,938判断、5,088受理行動、256自然終了、Adam 168ステップ、PPO 1更新・公開・標準 Source 監査を照合した。

| 指標 | A 従来順 | B 満バッチ先行 |
| --- | ---: | ---: |
| 判断/秒、中央値［範囲］ | 496.6［460.0–498.5］ | 472.1［452.5–483.8］ |
| 収集秒、中央値 | 7.929 | 8.342 |
| 収集開始〜公開秒、中央値 | 20.646 | 20.970 |
| プロセスツリー peak PSS、中央値 | 3.18 GiB | 3.21 GiB |
| 推論中の PyTorch alloc／reserved peak、中央値 | 84.1／124 MiB | 85.0／124 MiB |

B は三組中二組で遅く、中央値の判断/秒は約4.9%低かった。試行範囲は重なった。この条件で高速化は確認できなかった。採点グループ数は A 702–727、B 652–711。実行スレッドの `native_wait` は中央値2.821／3.036秒、forward＋D2H は2.687／2.603秒。動的なゲーム進行と採点グループ数が変わるため、速度差を個別の処理へ帰属する試験ではない。[全6試行と監査集計](/mnt/gf_data/gfb-full-batch-256-otJJSb/matched-256.json)

## 回帰確認と使用版

- Rust の `player_runtime::batch` は18件合格。CPython 3.14 の `libpython` を明示してテストをリンクした。
- ソースと一致する wheel で Python の関連6モジュールを実行し、117件合格、75件スキップ。変更箇所の Ruff と、現行の Native 型定義を使った `gf_simulator_client.rust_player` の mypy が合格。全体の mypy に出る既存4エラーは変更前のソースでも再現した。
- 版固定の Native ソース SHA-256 は `08726d3c70d71a0141a57cd3c6361163602a270897d6ef6243c109f384917920`。独立の設計・実装適合性レビューと正当性レビューを行った。[使用した wheel](/mnt/gf_data/gfb-full-batch-256-otJJSb/wheels/godfieldbots_native-0.1.0-cp314-cp314-manylinux_2_34_x86_64.whl) · [ビルド記録](/mnt/gf_data/gfb-full-batch-256-otJJSb/build-wheel.log)

## 再現手順

リポジトリルートから Bash で実行する。設定、モデルおよび Simulator は同じ単一共有 TestServer のドライバーから作る。新規 venv は元のパッケージを読み取り、指定先だけに Native wheel をインストールする。実機トレースでは取得、採点、結果返却のホスト時刻を記録する。通常計時では A の選択だけを隔離起動フックで従来順に戻し、B は通常の先行経路を選ぶ。通常計時の両条件で実行 host と選択結果の小さい記録を残す。

```bash
set -e
base=/mnt/gf_data/model5-single-testserver-20261129
evidence=/mnt/gf_data/gfb-full-batch-256-otJJSb
scratch=$(mktemp -d /tmp/gfb-full-batch-XXXXXX)
live=$(mktemp -d /mnt/gf_data/gfb-full-batch-256-XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$base/runtime/bin/python" -E -B -m venv --without-pip "$scratch/runtime"
py="$scratch/runtime/bin/python"
cp "$evidence/sitecustomize.py" "$scratch/"
cp "$evidence/check_prefetch.py" "$evidence/summarize_live.py" "$live/"
printf '%s\n' "$scratch" "$PWD/src" "$PWD" "$base/runtime/lib/python3.14/site-packages" \
    > "$scratch/runtime/lib/python3.14/site-packages/gfb-full-batch.pth"
UV_CACHE_DIR="$scratch/uv-cache" uv pip install --no-deps --offline --python "$py" "$evidence"/wheels/*.whl
for mode in control enabled trace; do
    mkdir -p "$live/$mode/runs"
    cp "$base/run_live.py" "$live/$mode/"
done

GFB_FULL_BATCH_MODE=trace timeout -k 30s 300s "$py" -E -B "$live/trace/run_live.py" baseline 256 1 --workers 1
python3 -B "$live/check_prefetch.py" "$live/trace/runs/live-1-baseline-256-1" --trace

for trial in control:1 enabled:1 enabled:2 control:2 control:3 enabled:3; do
    IFS=: read -r mode rep <<< "$trial"
    GFB_FULL_BATCH_MODE="$mode" timeout -k 30s 300s \
        "$py" -E -B "$live/$mode/run_live.py" baseline 256 "$rep" --workers 1
    python3 -B "$live/check_prefetch.py" "$live" --mode "$mode" --repetition "$rep"
done
python3 -B "$live/check_prefetch.py" "$live" > "$live/matched-256.json"
```
