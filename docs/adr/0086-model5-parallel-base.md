# 0086 Model5 を共通の並列入力ベースに統合する

状態 Accepted。事前アーキテクチャレビュー READY。[設計・依存グラフ・検証計画](../design/model5-parallel-base.md)

Model5 の選択構成は MLP に限られる。Model4 A を既定に保ち、Model3/4 の MLP・GRU・Transformer の意味と識別を維持する。Model5 の現在位置と有限窓を同じネットワークの W で表す。`parallel-window-mlp` を閉じた新識別とし、旧 v5 の各実験記述子は設定・読み込み時に拒否する。

Joint Window の実測を起点に、短い区間の固定係数を再利用し、学習窓をゼロ行付きの因果インデックスで直接形成する。初期の W1/W8 では単一の密な位置別射影に集約する。位置別カード射影と候補の長さに対する bounded staging を引き継ぐ。独立した入力群ごとの GEMM と FP64 集約は GPU の予備計測を踏まえ、正規経路の初期方式には含めない。

本決定は ADR0080、0082–0085 の Model5 実験経路を置き換える。旧データの再現資料と測定結果は歴史資料として扱う。現行ネットワークの構造は [モデルページと実演算 SVG](../models/mlp-v5-position-temporal.md)、運用と数値の証拠は [検証記録](../verification/model5-parallel-base.md) に保存する。
