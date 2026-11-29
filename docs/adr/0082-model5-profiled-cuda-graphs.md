# 0082 Model5 の実測形状に CUDA Graph を適用する

状態 Superseded。[ADR0086](0086-model5-parallel-base.md) は旧Model5 固有のGraphプロファイルを退役させる。
モデルの通常採否は
[継続検証](../verification/position-aware-temporal-mlp.md#継続検証の開始点) に記録する。

## 背景

同一の2,621判断では、B/C/D の固定形状 Graph で Eager と
候補ごとの出力・抽選・乱数状態が一致した。C64/E16/B32 は
162バッチのうち98を占めた。幅16学習 prefix は B の全固定
Source 更新の433/927物理グループで再生し、D は9/927だった。

## 決定

推論は RTX 5070 Ti、固定 C64/E16/B32、実測済みの幅192構成に
限定する。有限窓は W8。B は従来の明示 Graph selector、
C/D は既存の Model5 有限窓 selector のもとで共通の収集単位
Graph オーナーを使う。通常の候補・イベント上限を変えず、
枠外・未計測形状・予算不足を Eager で処理する。

有限窓の prior と有効マスクは固定入力枠に毎回コピーする。
静的な出力射影から、その seat に渡す provisional projection
を複製し、通常の受理でだけ履歴を進める。履歴予約と候補の
fallback 下限は共に確保する。失敗時は実行者の停止、参照の
終端と fence を待ってから、Graph と履歴予約を返す。

学習 Graph には既存幅16の固定フレーム prefix を使用する。
B の計測済み構成のみを既存の pool、形状、admission、
backward/Adam、更新単位の退役検査に通す。C/D は Eager。
新しいチェックポイントまたは正式 Source のスキーマを持たない。

## 採用しない代替案

未計測の別 E/C/W や追加 Graph pool を無条件に有効化すると
同居する fallback の容量を圧迫する。学習の C/D では history
chunk ごとに静的出力を保持すると backward の前に alias が
上書きされる。B の既存実行形状を使い、低利用率の D 実験は
数値資格と採用判断を分けて記録する。

## 検証

Eager との出力、抽選と乱数の全行比較、複数 Adam step、
固定 Source 全体、通常の収集、保存と再開、容量・退役時の
回帰を確認する。定量結果は推論と更新を分離する。
