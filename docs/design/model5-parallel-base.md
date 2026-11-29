# Model5 共通並列ベースの置き換え

状態 Accepted。事前アーキテクチャレビュー READY。

## 対象と互換性

Model5 は `mlp` のみ。現在フレーム B/P と有限窓 C/D/E/F/T を新ベースに統合する。C の GRU は区間イベント用であり、GRU 方策ではない。意思決定に GRU/Transformer を使う既存方策は Model3/4 のレジストリに登録される。これらと既定の Model4 A は既存のネットワーク、保存形式、実行レシピを用いる。

新しい Model5 は `temporal.kind = "parallel-window-mlp"` を明示する。入力と候補の意味は `participant-structured-v2` のまま。閉じた記述子は `event.kind = "position-feature-pooling"`、W=1/4/8/16/32、既定 W8 を持つ。W1 も同じ入力・Actor・Critic を通る。旧 v5 の明示済み selector と、selector を省略した旧部分 TOML を新設定に補完せず拒否する。実行は `batched-torch-parallel-window-v1`、Native ABI 能力は `card_instance_hpo_model5_parallel_base = "model5;parallel-base1;history-frames1"`。旧重み・Adam の変換は提供しない。設定、保存、公表、再開、Rust の容量と形状検査で同じ境界を適用する。旧7構成の結果は ADR・検証記録と外部の凍結アーカイブから参照する。

## 現行 DAG と測定根拠

| 実演算 SVG | 真の依存・学習可能演算 | 配置・固定変換・反復 |
| --- | --- | --- |
| Model4 A | 区間 GRU、手札 Attention、フレーム MLP、候補結合 | フレーム内の状態・手札・イベントは入力上独立。現在のみ |
| Position Temporal D | 手札 Attention と位置 Event MLP の後、フレーム射影から二層の時間/特徴 Mixer | U 軸は既に一括。形状参照、transpose view、PAD、GELU と残差の連鎖 |
| Flatten E / Linear Compressed F | 同じフレーム前段。E は窓全体の Linear、F は先に時間 BMM | U 軸は既に一括。窓 gather と mask は物理化。flatten は contiguous な場合 view |
| Packed Feature P | 浅いカードと固定区間集約から現在 MLP | 時間窓なし。区間係数を毎回生成 |
| Joint Window T | カード Linear と区間 BMM の結果が窓の最初の Linear に届く。候補側は状態投影と独立 | 係数生成、各 U の cat、index clamp、gather、mask。過去の手札・イベントは既に U 軸で一括 |

同じ代表形状の保存済み GPU トレースで F は 468、T8 は120の CUDA kernel activity。T8 の単一 stream の区間は2.63–3.83 ms、GPU busy union は約0.29 ms。静的 SVG の深さや Python の発行順から実時間の並列実行を推定しない。旧 T8 固定 PPO は57,080参照を物理グループ内で55,837行に集約し、895.6 MiB を転送した。固定イベント BMM の padding 幅と U で FP32 の丸めに差が出た。固定特徴バンク試験は重み・勾配・Adam の既存許容誤差を超えた。根拠は [Joint Window の計測](../verification/joint-window-mlp.md) と `/mnt/gf_data/joint-window-mlp/input-rounding.json`。

## 目標 DAG

```mermaid
flowchart LR
    N[Native の可視 Source または推論バッチ] --> S[状態・既存履歴 U × 701]
    N --> C[手札入力 U × 18 × 151]
    N --> E[区間イベント U × E × 130]
    N --> I[因果窓 B × W の参照]
    N --> A[現在の全合法候補と順序付き参照]
    E --> P[固定係数の一括選択と区間集約 U × 261]
    C --> K[共有カード射影 U × 18 × 32]
    S --> J[U の入力と zero sentinel から窓を選択]
    K --> J
    P --> J
    I --> J
    J --> T[位置別の統合 Linear と浅い MLP B × 192]
    T --> V[Critic B]
    T --> O[候補ごとの状態項と合成]
    K --> R[現在カードの使用位置別投影]
    A --> R
    A --> Q[候補特徴の投影]
    R --> O
    Q --> O
    O --> L[全合法候補の LogSoftmax B × C]
```

所有単位は学習で物理グループ内の固有フレーム U、推論で今回の B 判断と ACK 済みの同一試合・参加者・世代の履歴。過去の候補を作り直さない。状態・手札・イベント・履歴のすべてに W の位置別重みを持ち、途中で時点ごとの完成状態や逐次 hidden を作らない。短い窓の先頭はゼロ。実フレームの存在は専用列に残す。既存 Source の同じ席・同じ世代の因果インデックスと、受理済みだけを進める推論キャッシュを利用する。

### 演算配置と選択

- 代表 H192、カード32、Actor/Critic64。フレーム F=1539。W1/4/8/16/32 の最初の Linear は `[192,W×1539]`。全時間位置が同じ GEMM に並び、学習可能な深さは W に比例しない。
- 単一の密な射影を使う。学習時は構築したフレーム表にゼロ行を一行供給し、既存 CPU 履歴計画の padding を index 0 に直接対応させる。`index_select` 一回で窓を形成し、GPU の `clamp` と窓全体の `masked_fill` を除く。W1 は現在行を選択して組み立てる。推論では ACK 履歴の左 PAD が既にゼロなので、実 B の eager 窓全体のマスクを省く。静的 Graph のダミー行は Graph 入力境界で明示し、資格検証まで通常経路は eager。
- 長さ0–64の区間について、平均・一次位置モーメントの係数 `[65,2,64]` をデバイスバッファに置き、長さと可変 E で一括選択する。固定係数の arange/比較/除算/積/stack を全フレームで再計算しない。選択は BMM に渡す短い連続テンソルを作る。入力の PAD は集約前にゼロ化する。E0 の高速経路と、全件を処理する長区間 fallback を持つ。係数メモリ33,280 B、選択後の一時係数、sentinel つきの新旧バンクが同時に生存する分は、対応する Python/Rust の容量に反映する。
- カードは ID から9ビット特徴を直接得る現行表と数値変換を再利用し、同じ浅いカード射影を全時間位置で行う。手札の格納順は slot 軸に、候補の使用順は Actor の別軸に残す。現在手札の学習可能な射影を Actor と共有する。有効カードの値と padding の境界を保つ。
- Actor の候補特徴と位置別カード項は状態に依存せず、候補 chunk と上限を維持する。Critic は候補得点に依存しない。別 GEMM、grouped/batched GEMM、結合投影、候補 gather/reduce 融合は、固定形状で値・勾配と合計時間を満たすものだけ採る。複数 stream への分割は、前回の発行順比較と小行列の費用を考慮する。

RTX 5070 Ti の準備済みテンソル比較では B32/W8 で現行 dense 116.8 µs、sentinel 105.9 µs、事前連続化済み split 135.5 µs。B64/W8 でも同傾向。W32 では split が395.4 µs、sentinel が457.2 µs だったが、split には学習中の重み再配置と分割加算の誤差があり別検証を要する。全幅で dense を共通の初期選択とする。E16/17 の短区間は係数表で約49–52 µs、動的係数は約148–149 µs。固定ベンチは CPU 発行待ちを含む CUDA-event span であり、全系の改善は統合計測で判定する。FP64 集約はこの形状試験で padding/U を変えて同一値だったが通常形状でも遅く、常駐方式を採らない。生値 `/mnt/gf_data/model5-parallel-base/layout-spike.json`。

## 入力、寿命、責務

| 所有者 | 入力と実行場所 | 再利用・失効 |
| --- | --- | --- |
| Native Source / scheduler | CPU のコンパクトな可視原本、候補、イベント長。既存物理グループと bounded staging | 更新の原本を保持。同一 optimizer step 内で固有フレームを再利用。PPO のシャッフルを維持 |
| Model5 固定入力処理 | GPU、数値・ID、区間長。短区間係数の選択を一括 | 係数表は重み非依存。固定バンクは GPU の padding/U にまたがる同値と総時間の根拠が揃った場合だけ再検討 |
| Model5 射影 | GPU、固有フレームと現在候補。学習時は active weight | 学習射影は optimizer step をまたがない。推論のみ同一凍結世代の ACK 後に W−1 行まで保持。参加者終了、モデル切替、世代退役で失効 |
| PPO / 公開 | 既存 Backward、optimizer、保存、Source 証明 | GAE、old log-prob、clip、RNG、停止・再開と監査の意味を維持 |

## 実装と検証の順序

1. Python/Rust の閉じた selector、設定と能力を同期して変更する。旧プロファイルと旧 v5 固有演算を退役させ、Model3/4 の正規レシピおよび Model4 の Graph を回帰する。
2. 係数表と zero sentinel 経路を実装する。全幅、全イベント境界、ダミー値、長区間、候補順序、被覆と同一構造の重み・勾配を独立参照と照合する。
3. 二つの現行代表 W1/W8 の実演算 SVG と現行ページを生成する。`mlp-v5-position-temporal` を W8 の現行資料に置き換え、旧名の実行資料をカタログから除く。
4. frozen 対照との固定推論・同じ2,621判断/164 stepの PPO・256試合の正規収集〜公開を測定する。総時間、VRAM、CUDA kernel/CPU span、転送と固有フレームを記録する。W1/4/8/16/32 の資源・実演算深さも記録する。
5. 世代 ACK と正規 Source、再開、精度、HPO6 小規模 smoke を確認し、独立正当性・設計適合のレビューを行う。Graph と入力常駐は実際の総時間と安全性を別途評価する。

## 等価な実装最適化

ADR0086 の記述子、パラメータ、PPO と履歴窓の意味を維持する。

- 学習。Model5 の有効候補と価値の有限値検査を、固定形状の判定にまとめる。Actor は厳密な `−∞ < score < +∞` を使い、NaN と両符号の無限大を検出する。無効候補は検査から除外し、異常時は Actor 優先で報告する。可変長の `scores[mask]` と正常時の別々の CUDA→host 判定を除く。score マスクと全候補の log-softmax を維持する。Model3/4 は従来の判定。
- 推論の実行行パックは固定テープで同値と転送削減を確認した。W8の正規運用での比較が済むまで採用を保留し、候補差分と計測を別途保存する。通常 Eager は予約幅でパックし、GPU側で実行行へ切り出す。

各窓幅での固定入力・Sourceの同値、正規運用、保存・再開とHPO6の最小資格試験は [検証記録](../verification/model5-equivalent-implementation.md) に掲載する。
