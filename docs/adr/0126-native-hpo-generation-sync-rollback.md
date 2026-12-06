# 0126 Native HPO の世代確定を個別同期に戻す

状態は Accepted。[ADR0125](0125-native-hpo-generation-control-sync.md) を置き換える。

## 背景

[ADR0125](0125-native-hpo-generation-control-sync.md) では3ファイルの
世代確定をまとめ、実機で `fsync` の回数と世代確定時間を減らした。
採否を前の PPO 数値更新完了から次の全256試合の終局、次の PPO
数値更新完了までで見直した。実行順を逆にした対照でも、一括同期版は
最後の終局まで中央値62 ms、更新周期で171 ms長かった。初回比較は
それぞれ19 ms、355 ms長かった。両方式で採用判断数が異なるため、
この比較だけで一括同期が遅延の原因だとは断定しない。
[対照の記録](../verification/native-hpo-update-transition.md)

## 決定

世代確定の `artifact-registry.json`、`latest.json`、`run.json`
を、`55b907b` で採用済みの個別同期と公開順に戻す。今回の変更は
スループットを目的としており、全体時間の改善が確認できない状態で
実行経路を増やさない。復元する2つのランタイムファイルが基準版と
バイト単位で一致することを確認する。

[ADR0123](0123-native-hpo-update-transition-durability.md) の旧ファイル整理・
容量走査と、[ADR0124](0124-native-hpo-prejoin-retirement.md) の試合作成の
先行を使う。既存 run は元の producer を使う。たとえば `9ecf279` で
作った休止済み run の再開には、その producer の別チェックアウトが
必要になる。比較の生記録と ADR0125 の判断経緯は残す。

## 検証

実行順を反転した比較を含む各256試合×7更新の4 run を確認した。
Python と Native ソース全体および登録済みプリセットは `55b907b` と
一致した。関連テスト233件と別スコープ338件、版9の CLI 検証、版台帳の
HPO25件・通常訓練19件・固定ファイル94件の照合は合格。
個別同期の再比較 run は `hpo inspect --verify-hashes` が exit 0。
