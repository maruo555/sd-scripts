# SDXL LoRAのU-Net高速化

[使い分け](#choose) ／ [必要条件](#requirements) ／ [解像度とVRAM](#buckets) ／ [適用ログ](#log) ／ [DataLoader](#workers) ／ [実測](#results) ／ [再検証](#verify)

<a id="choose"></a>
## まずどちらを使うか

対象は `sdxl_train_network.py --network_module networks.lora` です。**初期状態は両方OFF** です。従来の学習コマンドに、必要な指定だけを足します。

| 追加する指定 | 何が速くなるか | 効果が出やすい場面 | 主なコスト |
| --- | --- | --- | --- |
| `--unet_cuda_graph` | U-Netの順伝播と逆伝播。GPUに送る一連の命令を解像度ごとに記録し、次から再生する | 同じ縦横サイズを何度も使い、CPUが小さなGPU処理を大量に呼ぶ学習 | 初回の記録時間、Graphと作業領域のVRAM |
| `--adam_unet_pack` | AdamW8bitFastがU-NetのLoRA重みを更新する部分。小さな行列をまとめて同じ更新カーネルに渡す | U-Netの更新対象が多い学習。解像度やDQの自動倍率に依存しない | 重み・勾配・履歴の一時コピー |
| 両方 | 上の2か所 | 対応する固定DQで長く学習し、VRAMにも余裕がある場合 | それぞれの準備処理とメモリ |

**固定倍率のTriton DQとAdamW8bitFast** を使い、下記の条件を満たすなら両方を試せます。

```text
--unet_cuda_graph --adam_unet_pack
```

**DQの自動倍率**（`clip_rate_low` や `clip_rate_high` など）を続けたい場合や、VRAMの空きが少ない場合はAdamの一括更新から試せます。

```text
--adam_unet_pack
```

**AdamWBnbなど他のoptimizer** でU-Netを学習する場合は、条件を満たせばGraphだけを選べます。`--adam_te_preset balanced_te2` はAdamW8bitFast用です。どちらの高速化もTEの補正、学習率、Guardian、平均化、モデルの保存方法を自動で変更しません。

TOMLでは `unet_cuda_graph = true`、`adam_unet_pack = true` です。TOMLの指定をCLIで解除するときは `--no-unet_cuda_graph`、`--no-adam_unet_pack` を使います。Graphを外すときは専用の上限指定も外してください。

<a id="requirements"></a>
## 必要条件と組み合わせ

| 確認する項目 | CUDA Graph | Adam一括更新 |
| --- | --- | --- |
| GPU、PyTorch | NVIDIA SM 12.0、PyTorch `2.9.1+cu130`、標準のCUDAアロケータ（`native`）、FP16累積の高速化はOFF | NVIDIA SM 12.0、PyTorch `2.9.1+cu130` |
| 並列度・LoRA | 単一プロセス・単一GPU、`--network_dim 4`、バッチ1、勾配累積1、U-Netを学習 | 同左 |
| 重みと演算 | 学習するLoRAはFP32、`--mixed_precision fp16 --sdpa`、標準の77トークン | 学習するLoRAはFP32。SDPAやFP16 autocastは必須でない |
| optimizer | Adam一括更新の指定がなければAdamW8bitFastは不要 | `--optimizer_type AdamW8bitFast` と bitsandbytes `0.50.2` が必須 |
| DQ無効 | 使用可 | 使用可 |
| DQ有効 | `--dq_delta_bits 8 --dq_delta_use_triton`、Triton `3.5.1`。固定の倍率指定・対象別倍率・開始時期・統計取得に対応 | 既存の有効なDQ設定を使える。Tritonは任意 |
| `--dq_delta_auto_range_mul`、`--dq_delta_bits_sched` | 使用不可。再生する命令に倍率とbit数が固定される | 使用可 |
| `--gradient_checkpointing` | 使用不可 | 使用可。FP16・8bitのTriton DQでも使う場合は `--no-dq_delta_triton_rank4` が必要 |
| TEの補正・`--adam_unet_state_fp32 kv_up` | 各設定の既存条件に従う | TEグループは従来どおり。FP32履歴のK/Vは8bit履歴と分けて処理 |
| `--avg_cp_mode promote`、`--report_after_training` | 使用可。採点は通常処理 | 使用可 |

### 開始時にエラーになる指定

- 共通で `--network_train_text_encoder_only`、`--network_weights`、`--dim_from_weights`、`--dataset_class`、`--full_fp16`、`--full_bf16`、`--torch_compile`、`--fused_backward_pass` は使えません。U-Netの学習率は0以外にします。`--network_args` は省略または `rank_dropout=0.2` などの `rank_dropout` だけです。通常の `--network_dropout` も使えます。
- [独自学習の共通条件](maruo_training_features_ja.md#scope)も適用します。DeepSpeed、途中の学習状態からの再開、TE出力キャッシュ、inpaintingには対応しません。datasetの実効値でも `batch_size=1`、`network_multiplier=1.0` が必要で、`diff_output_preservation` は使えません。
- Graphでは `--cpu_offload_checkpointing`、`--blocks_to_swap`、`--fp8_base`、`--fp8_base_unet`、`--mem_eff_attn`、`--xformers`、標準を超える `--max_token_length`、学習中の画像生成（`--sample_at_first`、`--sample_every_n_steps`、`--sample_every_n_epochs`）も使えません。
- 一括更新で指定できる `--optimizer_args` は `betas`（2値）、`eps`、`weight_decay`、`min_8bit_size` です。行列ごとの別グループ、paged更新、特殊なoptimizer上書きには対応しません。
- 勾配チェックポイントと従来のrank 4 Triton融合を併用すると、逆伝播の再計算を止めるPyTorch内部の例外を、融合側がカーネルエラーと解釈して停止する場合があります。変更前のコードでも確認しました。一括更新を使い、FP16のTriton DQで8bitを使う可能性がある場合（スケジュールを含む）は、勾配チェックポイントを外すか、`--no-dq_delta_triton_rank4` で融合だけを外します。後者でも従来のTriton DQは使えます。両方OFFの既存処理は変更していません。
- CLIと学習TOMLを統合して分かる不一致はモデル読み込み前に報告します。実際のdataset、LoRA行列やoptimizerの構成を必要とする検査は、各構成が確定した時点で最初の更新より前に行います。別バージョンへ移行中は両方を外して通常学習できます。

<a id="buckets"></a>
## bucketごとの動作とVRAM

**720×720への固定は不要です。** 実際に画像が割り当てられた幅×高さを使います。Graphの対象は縦横がともに32の倍数で、latentが1枚・4チャンネルの入力です。元のSDXL学習が受け付けない解像度を使えるようにする機能はありません。縦長と横長は別です。複数のdatasetが同じ解像度を使う場合は合算し、リピートを含む提示回数の多い順に候補を選びます。入力のサイズ・順番・リピート数は変えません。

- `--unet_cuda_graph_max_buckets N` で候補数を1〜16に制限できます。既定は16です。上限を超えた解像度は通常処理で学習します。メモリの余裕が少ないときは候補のうち提示枚数の多いサイズから登録枠を確保します。候補をすべて事前確保することはありません。
- 実際の解像度ごとに最初の対象回を通常処理で通し、次の対象回で初めて記録・再生します。記録には追加時間がかかります。数回しか登場しないサイズや、短い動作確認では利益が小さくなります。
- DQ開始待ち、DQ統計の取得回、promote採点などは通常処理です。頻繁に統計を取る設定では再生回数が少なくなります。従来の[rank 4 Triton融合](maruo_training_features_ja.md#triton-rank4)はTEと通常処理側で引き続き利用できます。Graph内のU-Netは融合前のTriton DQを記録します。
- 記録前に空きVRAMと、後で登場する大きな解像度に必要な余裕を確認します。余裕がないサイズは登録を見送り、学習を続けます。見積もりには限界があります。通常処理の大きなバッチ自体が収まらない場合や、ほかのアプリが後からVRAMを使う場合のOOMは防げません。
- 記録中・再生中のCUDA障害、重みの参照先の変化、作業領域の安全性を確認できない場合は停止します。同じ試行をやり直すと、乱数や更新が二度進む危険があります。Adamの一括処理でも、最初の書き込みを始めた後に通常更新をやり直しません。

<a id="log"></a>
## 実際に効いたか確認する

高速化のどちらかを指定すると、学習ごとのrun直下に **`unet_fast_paths.json`** を作り、epoch末と終了時に更新します。`run.json` の `artifacts.unet_fast_paths` からも確認できます。両方OFFではこのファイルは作りません。

学習結果のフォルダでPowerShellを開くと、次の手順で有効にした機能の集計だけを取り出せます。`status` が `completed` で、Graphの `replays` や一括更新の `packed` が増えていれば、実際に使われています。回数の差を調べるときは、理由の内訳と `no_update` を確認してください。

```powershell
$log = Get-Content -LiteralPath .\unet_fast_paths.json -Raw -Encoding UTF8 | ConvertFrom-Json
$log | Format-List status, completed_attempts, guardian_skips
if ($log.unet_cuda_graph) {
    $log.unet_cuda_graph | Format-List replays, eager_training, evaluations, eager_by_reason, excluded, failure
    $log.unet_cuda_graph.replays_by_resolution | Format-List
}
if ($log.adam_unet_pack) {
    $log.adam_unet_pack | Format-List packed, individual, individual_by_reason, no_update, tensors_per_update
}
```

| ログの項目 | 読み方 |
| --- | --- |
| `status`、`build`、`completed_attempts`、`guardian_skips` | 実行の状態、ライブラリとGPU、完了した学習試行数、Guardianによる見送り数。強制終了時は最後に保存できた時点まで |
| `unet_cuda_graph.registered` | 登録した解像度ごとの作成秒数・記録前後の空きMiB |
| `memory_checks`、`excluded` | 登録前に確認した空きと必要量の見積もり（MiB）、登録を見送った解像度と理由 |
| `replays`、`replays_by_resolution` | 実際に再生した学習回数と解像度別の内訳。記録直後の本番再生を含む |
| `eager_training`、`evaluations` | 通常処理の学習回数と、promoteなどの採点回数。完走時は `replays + eager_training = completed_attempts` |
| `eager_by_reason`、`eager_by_resolution` | 通常処理の理由別・解像度別の回数。`evaluation` を含む |
| `adam_unet_pack.packed`、`individual`、`no_update` | 一括更新、従来更新、更新なし。完走時に3つの合計が試行数。GuardianとAMPの見送りは更新なし |
| `individual_by_reason`、`tensors_per_update`、`packed_kernel_calls` | 従来更新の理由別回数、U-Netの対象テンソル数、一括更新したカーネルの呼び出し総数 |

Graphの `first_use` は初回、`before_dq` はDQ開始待ち、`dq_statistics` は統計取得、`evaluation` は採点です。`bucket_limit` は候補数の上限、`memory_budget` は最初の空き容量から見積もった登録枠の不足、`free_memory` は個別の記録直前のメモリ不足、`prepare_oom` は記録に入る前の入力準備やウォームアップ中のメモリ不足、`unsupported_shape` と `input_layout` は入力条件の不一致を示します。

記録段階の例外で停止した場合、保存できたログの `unet_cuda_graph.failure` に `stage`（`prepare` または `capture`）と解像度が入ります。原因の詳細は例外メッセージを参照してください。

Adamの `initial` は履歴の初期化です。通常は最初の更新だけに出ます。勾配の欠落（`gradient`）、履歴の更新回数のずれ（`step_mismatch`）、状態の交換（`state_replaced`）などを検出した場合は、そのグループを更新前に従来処理へ戻します。再生や一括更新が0回なら、設定と理由別回数を確認してください。

<a id="workers"></a>
## DataLoaderのepoch間の待ち時間

Windowsで `--max_data_loader_n_workers=1` だけを指定すると、epochの切り替え時に読み込み用プロセスを作り直します。1個のワーカーを使い回すには次の2つを組み合わせます。この調整はGraphとAdam一括更新のどちらからも独立しています。

```text
--max_data_loader_n_workers=1 --persistent_data_loader_workers
```

メモリにlatentをキャッシュして前処理が軽い場合は、`--max_data_loader_n_workers=0` も比較できます。0のときに `--persistent_data_loader_workers` は使えません。ワーカーを維持するとRAMを継続使用します。前処理が重い場合に0が速いとは限りません。

両方の高速化を有効にして10 epochを3条件で測りました。初回を除く9回について、epoch開始処理の終了から最初の順伝播までの待ち時間を比べました。

| ワーカー | 待ち時間の中央値 | 9回の合計 |
| --- | ---: | ---: |
| 1、毎回起動 | 5.925秒 | 55.46秒 |
| 1、常駐 | 0.009秒 | 0.085秒 |
| 0 | 0.007秒 | 0.064秒 |

中央値の差で計算すると40 epoch、39回分で約3分51秒の短縮に相当します。先行試験での換算は約3分39秒でした。環境や前処理によって変わります。ワーカー設定は比較のために手動で変更しました。

**同じ学習を比較するときはワーカー設定も固定** してください。画像順専用seedあり、latentキャッシュ、ランダムな反転やcaption操作なしの短期試験では、逆伝播を固定した170試行で3設定が一致しました。専用seedなしではワーカー常駐により2 epoch目から画像順やtimestepが変わった例があります。`--image_shuffle_seed` の新規追加も以前の並びを変えます。[画像順と乱数の範囲](maruo_training_features_ja.md#image-shuffle)も確認してください。

<a id="results"></a>
## 実測と一致の範囲

### 40 epochの実時間

RTX 5080（16 GB）、Windows、rank 4、バッチ1、FP16 autocast、SDPA、`AdamW8bitFast` と `balanced_te2`、固定8bitのTriton DQ、`promote`、ワーカー1（常駐なし）で各1回測定しました。学習入力は同じ5解像度、340試行 × 40 epochです。所要時間はモデル読み込みから最終保存・学習の後処理までで、起動時のimportと診断作成を除きます。

| 設定 | 所要時間 | Graph再生 | U-Net一括更新 | GPU全体の使用量の最大観測値 |
| --- | ---: | ---: | ---: | ---: |
| 両方OFF | 2時間05分35秒 | — | — | 12,626 MiB |
| Graphのみ | 1時間14分36秒 | 12,785 | — | 13,940 MiB |
| Adamのみ | 1時間50分42秒 | — | 13,268 | 12,745 MiB |
| 両方ON | 1時間12分44秒 | 12,785 | 13,286 | 14,007 MiB |

- 両方ONではGraphの通常学習815回の内訳がDQ開始待ち680回、各サイズの初回5回、統計取得130回でした。平均化の採点336回は別枠です。Adamの従来更新は初回1回、GuardianとAMPの見送りが合計313回でした。1,444テンソルの更新を11回のカーネル呼び出しにまとめました。
- 両方OFFと両方ONの実測差は52分51秒です。OFFでは約40分にわたり、学習処理の前後ともCPUのEコアを観測した回が集中しました。同じ解像度のPコア観測時と比べると、この区間だけで約9分余計にかかった計算です。GPUの温度制限は観測されず、GPUクロックの中央値もほぼ同じでした。実測差にはこうした環境変動も含まれます。
- 診断作成は別に約71〜77秒でした。VRAMは3秒間隔のデバイス全体の使用量で、画面表示や他のアプリの影響も含みます。より大きな画像や別のbucket構成では変わります。

### 同じ試行での処理時間

CPUコアを固定せず、4条件で同じ試行番号・同じ入力・処理前後ともPコアを観測し、実際に更新した通常DQの2,182組を比較しました。Graphの記録回と統計取得回は除いています。GPUの完了待ちが後続処理に移るため、順逆伝播と勾配検査を合わせて計測しました。

| 設定 | 順逆伝播と勾配検査 | optimizer更新 | 通常DQの1試行 | 対応する2,182組の合計時間の短縮率 |
| --- | ---: | ---: | ---: | ---: |
| 両方OFF | 398.3 ms | 72.8 ms | 472.2 ms | 基準 |
| Graphのみ | 216.7 ms | 71.0 ms | 288.3 ms | 40.0% |
| Adamのみ | 394.1 ms | 51.9 ms | 447.0 ms | 5.5% |
| 両方ON | 221.4 ms | 53.2 ms | 275.7 ms | 42.5% |

各時間は中央値です。短縮率は同じ試行集合の合計時間から求めた値で、40 epoch全体の短縮率とは異なります。CPUコアは処理の開始と終了の2点で観測しています。測定は各1回なので、別の環境や短い学習では実時間や効果が変わります。

### 計算の一致

通常の逆伝播は、従来版でも実行ごとに丸めの差が生じます。そこで、**逆伝播の計算順を検証時だけ固定した比較**と、**通常の逆伝播での実測**を分けました。いずれの高速化も本番では逆伝播の設定を自動で変えません。

- 5サイズ・68試行の照合ツールをCLIとTOMLの両方で検証しました。変更前、両方OFF、Graphのみ、Adamのみ、両方ONの全5本でCSVが一致しました。
- 5サイズ・40 epoch（13,600試行）では、変更前 → 両方OFF → 両方ONの順に照合しました。全試行の勾配・重み・乱数、52時点のAdam履歴、8種の学習CSV、診断結果やグラフ等14項目が一致しました。途中の保存分・平均化後・最終rawを含む各41ファイルの99,630テンソルも、名前・型・形状・全バイトが一致しました。保存時刻と設定などファイルのメタデータは比較から除いています。GraphのみとAdamのみの長期試験は上記の通常逆伝播で行い、計算順を固定した4通りの検査は下記の短期比較で行いました。
- 720×720基準、384〜1024、64刻みの13サイズ（縦横を区別）を1本に混ぜた130試行でも、上の4設定すべてが変更前と一致しました。全試行の勾配・重み・乱数、14時点のoptimizer、8種の学習CSV、各11ファイルの26,730テンソル、診断結果やグラフ等14項目を確認しました。Graphは各110回再生。通常処理はDQ開始待ち6回、各サイズの初回13回、統計取得1回でした。採点48回は別枠です。一括更新は履歴作成後の129回で動作しました。
- 別の試験で512×1024、576×1024、704×1024も記録・再生できました。9サイズの混合試験ではメモリの余裕から3サイズのみ記録し、169回を再生、119回を通常処理で学習しました。全288回で変更前と一致しました。登録上限を2に制限した別の比較も一致しました。いずれも検証時のVRAM状況での結果です。
- 画像順専用seedを省略した `standard`、U-Netだけの学習、AdamWBnb＋DQなしのGraph、DQ自動倍率＋`kv_up` の一括更新、BF16での一括更新、融合を外した勾配チェックポイント＋一括更新も、各条件の変更前と短期比較で一致しました。
- 通常逆伝播では同じ重み・画像・乱数に戻した25組で、U-Netの出力は従来版とGraphですべて一致しました。全勾配がビット一致したのは従来版どうしで5組、従来版とGraphで4組です。勾配差のノルムを基準勾配のノルムで割った値の中央値は順に0.287%、0.272%でした。同じ試験で逆伝播を固定すると、25組の全勾配が一致しました。

通常学習で最終LoRAや生成画像が毎回同じになる保証はありません。これは計算と処理時間の検証で、画質の優劣は評価していません。

<a id="verify"></a>
## メンテナンスとライブラリ更新時の再検証

### 修正する場所

- [設定と有効化](../library/unet_fast_paths.py)で対応ビルドを機能別に確認します。既存の[rank 4融合](../library/dq_rank4.py)とは検証範囲が異なり、片方の対応版を変えても他方は自動で広がりません。ライブラリ更新時は実験ブランチに限って対象のバージョン定数を候補値にし、下記に合格してから対応版を更新します。
- [Graph](../library/unet_cuda_graph.py)では学習中の入力値を毎回コピーします。同一解像度でも画像、timestep、ノイズ、TEの出力は異なります。記録用の一時的な重みは本物と同じアドレスを指します。記録前後の乱数復元、autocastキャッシュ破棄、同時に1組だけの順伝播・逆伝播、通常処理後のメモリ確認、Graphから先に解放する順序を維持してください。学習途中で重みを移動したり層の設定を変えたりする機能の追加時は、対象外にするか、再生前に再検証します。
- [一括更新](../library/adam_unet_pack.py)ではbitsandbytesの `Optimizer2State.init_state` と `update_step`、2つの更新カーネルの引数、減衰の順序、8bitのブロック長と量子化テーブルを確認します。256要素の境界をまたいで異なる行列の履歴を混ぜないこと、毎回のLR、勾配の有無、元のoptimizerの状態・保存形式を維持することが必要です。TEの補正と最終同期は[既存のoptimizer](../library/adamw8bit_fast.py)が引き続き担当します。

### 1. 合成入力と既存テスト

リポジトリのルートで実行します。検証するGPU、ドライバ、PyTorchのCUDAビルド、Triton、bitsandbytesの版と、両方のソースのコミットを記録します。

```powershell
.\venv\Scripts\python.exe -m pytest -q -rs tests/migration/test_unet_fast_paths.py tests/migration/test_unet_fast_paths_cuda.py
.\venv\Scripts\python.exe -m pytest -q -rs tests/migration
```

GPU試験が `skipped` なら一致を確認できていません。Triton更新時は[融合カーネルの手順](../tests/migration/README.md#dq-rank4)も実行します。Tritonのキャッシュは書き込み可能な場所を使い、コンパイル失敗やPyTorchへの切り替えの警告がないか確認します。

### 2. 同一環境で変更前と4通りを照合

[実学習の照合ツール](../tests/migration/verify_unet_fast_paths.py)は検証用プロセスで逆伝播だけを固定します。通常の学習には接続されません。速度計測とは別に実施します。

1. 比較用の旧ソースを別フォルダに用意し、同じ仮想環境で比較します。未変更の旧版、現行の両方OFF、Graphのみ、Adamのみ、両方ONの5本を**別プロセスで順番に**走らせます。
2. 私有の学習TOMLを1つ用意します。前述の必要条件、`save_model_as = "safetensors"`、`save_precision = "fp16"`、同じ `seed` と `image_shuffle_seed`、同一のワーカー設定、複数のbucketを指定します。両方の高速化と登録上限の項目はTOMLから外し、下のCLIで切り替えます。データ、モデル、出力先には絶対パスを使い、検証専用の出力先を用意します。実際に学習が走り、通常のチェックポイントも保存されます。
3. まず短く、各解像度を何度も通し、DQ開始・統計取得・平均化とチェックポイント保存を含めます。次に通常の長さで途中と最後の一致を検査します。以下はPowerShellでの例です。記録CSVは上書きしないので、再試行時は新しい保存先を用意します。

```powershell
$python = ".\venv\Scripts\python.exe"
$verify = ".\tests\migration\verify_unet_fast_paths.py"
$train = @("--config_file", ".\private-training.toml")
$old = "..\sd-scripts-before"
$cases = @(
    @{ name = "before"; source = $old; flags = @() }
    @{ name = "off"; source = "."; flags = @() }
    @{ name = "graph"; source = "."; flags = @("--unet_cuda_graph") }
    @{ name = "adam"; source = "."; flags = @("--adam_unet_pack") }
    @{ name = "both"; source = "."; flags = @("--unet_cuda_graph", "--adam_unet_pack") }
)
$records = foreach ($case in $cases) {
    $file = ".\check-$($case.name).csv"
    $flags = $case.flags
    & $python $verify --checkout $case.source --trace $file -- @train @flags | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed $file" }
    Get-FileHash -LiteralPath $file -Algorithm SHA256
}
$records | Format-Table Hash, Path
if (($records.Hash | Sort-Object -Unique).Count -ne 1) { throw "Trace mismatch" }
```

4. 各CSVの最終行 `final` とハッシュを確認します。ツールは学習入力、ノイズ・加算後latent・timestep、loss、生勾配、更新後の重み、CPU/CUDAの乱数、Guardianの見送りとAMP倍率を毎回記録します。optimizerの状態は最初の3回・100回ごと・最後、保存ファイルは名前順に全テンソルのキー・形状・型・バイト列をハッシュ化します。保存日時などのメタデータは比較から除きます。指定した高速化が一度も動かなければ検証失敗です。
5. 不一致は最初の異なる行・列から調べます。ランダムな前処理、ワーカー設定、実効CLI、初期重み、切り替え理由、DQ開始と採点の境界を確認し、原因が残るうちは対応版を広げません。旧環境からライブラリそのものを更新する場合は、更新先で高速化を切った基準も測り、更新前後の差と同一環境での高速化の差を分けます。

### 3. 実運用の確認

通常の `sdxl_train_network.py` で、学習入力とワーカーをそろえ、4通りを測ります。起動と初回記録、DQ有効前、通常DQ、統計取得回、epoch境界、診断作成を分けます。使用VRAM、各解像度の再生回数、通常更新の理由、GuardianやAMPの見送り、最終保存と診断HTMLも確認します。複数の解像度、上限1の混在、固定倍率と自動倍率の対応範囲、`kv_up` も別に検証します。

比較用の入力、出力、trace、ログには個人データを含む可能性があります。公開リポジトリに追加しないでください。
