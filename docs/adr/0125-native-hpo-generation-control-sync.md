# 0125 Native HPO の世代確定ファイルをまとめて同期する

状態は Superseded。[ADR0126](0126-native-hpo-generation-sync-rollback.md) で
全体時間を基準に再評価し、世代確定の個別同期に戻した。

## 背景

版9の256試合を7更新実行し、G3〜G6の Native HPO 世代確定を計測した。
中央値は586ミリ秒で、同スレッドが発行した `fsync` 呼び出し内の
時間は中央値533ミリ秒。学習用 ext4 上で実際の3ファイルを複製して
比較すると、同じ内容を個別に確定する場合と比べ、一括化の差の中央値は
G7で112ミリ秒、G750で135ミリ秒だった。
[実行時刻](/mnt/gf_data/gfb-hpo-transition-v9-io-profile-qjb11zsc/) ·
[保存ファイルの対照](/mnt/gf_data/gfb-commit-group-spike-k5s9hgwf/measurements.json)

## 決定

canonical-rust Source を使う Native HPO6 の世代確定で、immutable な更新記録と世代記録を
永続化した後、`artifact-registry.json`、`latest.json`、`run.json`
を順に置換し、共通の祖先ディレクトリをまとめて同期する。
既存の親のスレッドと writer を使い、元のディレクトリ記述子を終了し、
保存結果を照合した後に生きた親の世代ポインタを進める。通常 PPO の
書き出しと、モデル公開・推論キャッシュの参照境界は従来の経路を使う。
一度に一つの JSON の符号化枠を親・Source 予算から使う。

途中停止では各ファイルの置換が異なる段階まで見える場合がある。
監視の読み取りは進捗の観測であり、再開には元から必要な監督済みの
休止記録とコールド監査を使う。同期や終了に失敗した群からは
新しい完了証跡を発行せず、元の失敗と実際の所有者を保持する。

## 代替案

更新・世代の immutable 記録も同じグループに含める案は、次の
記録に使うハッシュと確定の順序も調整する必要がある。
同じ Native HPO 親の可変3ファイルだけで同期回数の減少を測定できたため、
最初の変更はこの3ファイルに絞る。

## 検証

設計・正しさ・実装適合の独立レビューを通過した。中間置換、同期、
記述子終了の異常、保存済みハッシュの照合、版9の CUDA 対照を確認した。
実行時の世代確定は586ミリ秒から515ミリ秒。全試合の終局までの短縮は
この各1 run の比較からは確認していない。
[検証記録](../verification/native-hpo-update-transition.md)
[設計](../superpowers/specs/2026-12-06-native-hpo-generation-control-sync-design.md)
