# maruo555/sd-scripts

<a id="windows-installation-maruo"></a>

## このforkのWindows導入手順

この節は **maruo555/sd-scriptsの新規Windows環境**向けの手順です。既存の学習環境を残す場合は、別フォルダへcloneして新しいvenvを作成してください。本家由来の旧導入手順はページ下部の参考資料として残しています。

### 確認済み環境と前提

| 項目 | 基準構成 |
|---|---|
| Python | 3.10（64bit）。動作確認は3.10.11 |
| GPU | NVIDIA GeForce RTX 5080 |
| PyTorch / torchvision | 2.9.1 / 0.24.1、CUDA 13.0版 |
| NumPy / OpenCV | 1.26.4 / 4.8.1.78 |
| bitsandbytes | 0.48.2 |
| Attention | PyTorch SDPA（学習時に`--sdpa`を指定） |

[Python 3.10](https://www.python.org/downloads/windows/)と[Git](https://git-scm.com/download/win)、使用するGPUとCUDA版に対応したNVIDIAドライバが必要です。以下は通常のPowerShellで実行します。venv内の実行ファイルを直接指定するため、activateやPowerShellの実行ポリシー変更は不要です。

PyTorchとtorchvisionは環境に応じて選ぶため、`requirements.txt`には直接含めていません。別のCUDA版を使う場合は、[PyTorchの導入案内](https://pytorch.org/get-started/locally/)で互換性のある組み合わせを選び、下のTorch導入コマンドを置き換えてください。`bitsandbytes==0.48.2`の依存条件は`2.3 <= torch < 3.0`ですが、この範囲全体で本forkの学習を確認したものではありません。

この手順はColab向けではありません。特にPython 3.13では、現行のNumPy 1系・Tokenizers 0.19系の配布wheelを利用できません。

### インストール

既存の`sd-scripts`フォルダがない作業場所で、順に実行します。途中でエラーが出た場合は、解消してから次のコマンドへ進んでください。

```powershell
git clone https://github.com/maruo555/sd-scripts.git
cd sd-scripts

py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
.\venv\Scripts\python.exe -m pip install --upgrade -r requirements.txt
```

`py`が見つからない場合は、Python 3.10の`python.exe`のパスを指定してvenvを作成してください。

- **pipはTorchより先に更新します。** 古いpip 23.0.1では、Torch配布元の`typing-extensions`のメタデータ名を不一致と判定する問題を再現しました。pip更新後はTorchの依存として導入されるため、`typing-extensions`の先入れは不要です。
- **NumPyはrequirementsから`numpy<2`を適用します。** 現行の`opencv-python==4.8.1.78`はNumPy 2との組み合わせでimport時に失敗します。NumPyを別途先入れしたり、最後に入れ直したりする必要はありません。
- **bitsandbytesはrequirementsに含まれます。** `bitsandbytes==0.48.2`、`prodigyopt==1.0`、`lion-pytorch==0.0.6`を後付けで入れる必要はありません。TorchAudioは通常の画像学習には不要です。

### 導入確認とAccelerate設定

```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -c "import numpy, cv2, torch, torchvision; print('NumPy:', numpy.__version__, 'OpenCV:', cv2.__version__); print('Torch:', torch.__version__, 'torchvision:', torchvision.__version__, 'CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
.\venv\Scripts\python.exe sdxl_train_network.py --help
.\venv\Scripts\accelerate.exe config
```

`pip check`が成功し、OpenCV等のimportでエラーが出ず、`GPU available: True`と学習CLIのhelpが表示されることを確認します。これは導入確認であり、実データでの学習品質の評価ではありません。

単一GPU・fp16で使う場合、`accelerate config`はローカル実行（This machine）、分散なし（No distributed training）、CPU実行なし、追加の分散・コンパイル機能なし、GPUは`0`、mixed precisionは`fp16`を選びます。質問の順序はAccelerateの版によって異なります。既存のAccelerate設定を残したい場合は、`config --config_file .\venv\accelerate-config.yaml`で保存先を分け、学習起動時も`accelerate launch --config_file .\venv\accelerate-config.yaml`を指定してください。

### 任意機能と既存環境の扱い

- **xformers**: 上記のSDPA構成には不要です。対応するGPUでxformersを選ぶ場合、上記のTorch構成向けの導入例は`.\venv\Scripts\python.exe -m pip install xformers==0.0.33.post2 --index-url https://download.pytorch.org/whl/cu130`です。学習時は`--sdpa`の代わりに`--xformers`を指定し、追加後にも`pip check`とTorchの版を確認してください。
- **Triton Windows**: 任意の高速化機能です。導入・対応範囲は[Triton Windowsの説明](docs/triton_windows_setup.md)を参照してください。
- **レポートGUI**: 現在のrequirementsにはPySide6も含まれます。使い方は[レポートの説明](docs/sdxl_lora_report_README-ja.md)を参照してください。

旧手順のTorch 2.1.2等で作ったvenvを、現行requirementsだけで更新しないでください。学習ライブラリを更新する際は、元の環境を残して別フォルダ・別venvで導入と動作を確認してください。

---

<!--- ここから自分の追記 -->

## 非公式拡張オプション — `sdxl_train_network.py` 専用

> **注意**  
> 本フォークで追加した機能は upstream（kohya-ss/sd-scripts）には存在しません。  
> 動作は *best-effort* で提供しており、今後の本家アップデートと衝突する可能性があります。  
> ご利用は自己責任でお願いいたします。

| オプション | 既定値 | 主な効果 | 実装箇所／備考 |
|------------|:------:|----------|----------------|
| `--optimizer_type AdamW8bitFast` | 無効 | **LoRA向けAdamW8bit同期集約版**。上限と専用ログを省略すると、bitsandbytesと同じ更新・stateを維持し、parameterごとのCUDA同期をstep末尾の1回へまとめる。 | 実験用。単GPU・non-paged CUDAで自動高速化し、非対応条件はstock AdamW8bitへfallback。fork不要。詳細: [docs/adamw8bit_fast-ja.md](docs/adamw8bit_fast-ja.md) |
| `--adam_update_bound {off,te}` | `off` | `te` で TE1・TE2 の8bit状態の LoRA に更新量の上限を適用。 | SDXL LoRA、AdamW8bitFast 専用。[TE に限定する理由と計算式](docs/sdxl_step_controls-ja.md#adam-update-bound) |
| `--adam_te_preset standard` | 無効 | 両TEの更新上限・継続補助・占有率制限、Adamログと画像別ログを一括設定。 | [設定](docs/sdxl_step_controls-ja.md#adam-te-preset)・[実測と設計の根拠](docs/reports/adamw8bit_sdxl_ja.md) |
| `--adam_variance_support {off,te1,te2,te}` | `off` | 二次履歴の消失による過大な移動を継続補助。 | `--adam_update_bound te` が必要。 |
| `--adam_te1_share_limit`、`--adam_te2_share_limit` | 無効 | 勾配の二乗が履歴に占める割合をTEごとに制限。 | `--adam_update_bound te` と0より大きく1未満の値を指定。 |
| `--adam_unet_state_fp32 kv_up` | 無効 | U-Netの交差注意K・VのLoRA出力側だけAdam履歴をFP32化。 | [AdamW8bitFastの実験用設定](docs/sdxl_step_controls-ja.md#adam-unet-kv) |
| `--report_after_training` | 無効 | 保存後に診断レポートを出力。 | [Adamの診断グラフを含む](docs/sdxl_step_controls-ja.md#adam-diagnostics) |
| `--adam_update_bound_log` | 無効 | TE の上限超過や連続回数を記録。補正を切ったまま観測可能。 | AdamW8bitFast 専用。[ログの読み方](docs/sdxl_step_controls-ja.md#adam-update-bound) |
| `--opportunity_log` | 無効 | 画像別の timestep、学習率、optimizer 呼出、Guardian・AMP の見送りを記録。 | SDXL LoRA、1画像・勾配蓄積1。[画像別ログ](docs/sdxl_step_controls-ja.md#opportunity) |
| `--optimizer_type AdamWBnb` | 無効 | **bitsandbytes AdamWの32-bit state版**。PyTorch AdamWとbitsandbytes AdamWには、演算順序や丸め位置の違いによる微小な数値差がある。本フォークでの学習実験ではAdamW8bitの方が好ましい結果を示し、さらに同じbitsandbytes更新を32-bit stateで使う条件では、より好ましい結果となる可能性が見られたため追加。 | `--optimizer_type AdamW8bitFast --optimizer_args "min_8bit_size=2147483647"`と同等で、AdamW8bitFastの同期集約ルートを使用する。知覚的な優劣は本フォークの特定データ・学習設定での実験結果であり、一般的な優位性を保証するものではない。 |
| `--downscale_freq_shift` | `0.0` | **時間埋め込みの周波数ダウンスケール**を 1.0 (従来値) に戻す。キャラクター LoRA で *identity* が定着しやすい傾向。 | `library/sdxl_original_unet.py`<br>本家 PR #1187 で 1.0→0.0 に変更された挙動を選択式に復活。|
| `--te_mlp_fc_only` | 全層 | Text Encoder の学習対象を **MLP (全結合) 層だけ**に限定。キーワードベースのキャラ LoRA で“語彙を固めつつ柔軟性を保つ”目的。 | 本家 PR #1964 以前の挙動を再現。|
| `--fp16_safe_norms`<br>`--fp16_safe_norms_mode {off,strict,native_accum}` | `False` / `off` | 縮約系（LayerNorm/GroupNorm/Softmax）を安全に計算。従来の `--fp16_safe_norms` は `--fp16_safe_norms_mode strict` と同じ動作。`native_accum` はCUDA LayerNormだけfp16入出力＋内部fp32統計にしてcastを削減し、GroupNorm/Softmaxは `strict` のまま。 | `native_accum` はRTX 5080の短時間実学習で `strict` 比2.7〜6.0%高速。従来フラグとの互換性あり。<br>Softmaxのstrict処理は通常Attention経路だけに適用され、`--sdpa` / `--xformers` の内部精度は各Attention実装に依存。詳細・測定条件: [docs/fp16_safe_norms-ja.md](docs/fp16_safe_norms-ja.md) |
| `--network_te_train_targets`,<br>`--text_encoder_lr1`,<br>`--text_encoder_lr2` | `None` | SDXLの2系統Text EncoderのLoRA学習対象と学習率を個別に制御。未指定時は従来通り両方を同じ学習率で更新。 | 詳細は [docs/sdxl_lora_te_options-ja.md](docs/sdxl_lora_te_options-ja.md) を参照。|
| `--te-lr-after <ratio> <mult> [target]` | `None` | 総ステップ数に対する割合 `ratio` を超えたタイミングで、指定Text Encoder（`target=both/te1/te2`）の学習率に倍率 `mult` を一度だけ恒久適用。段切り的に後半だけLRを落ち着かせたいケース向け。 | `train_network.py` ベースで処理。`target=te2` は SDXL など TE2 を持つモデルのみ有効。`ratio` は 0〜1、小数指定可。 |
| `--te1_lr_warmup_steps`,<br>`--te2_lr_warmup_steps` | `None` | SDXLのTE1/TE2それぞれに、独立したLR warmupステップ数を指定。`0.05` や `5%` は総学習ステップ数に対する割合、`100` 以上は絶対ステップ数として扱う。未指定のTEは通常の `--lr_warmup_steps` を継承。 | `--lr_scheduler constant_with_warmup` 使用時のみ有効。TE別warmupを指定して別schedulerを使うとエラー。 |
| `--te1_freeze_at`,<br>`--te2_freeze_at` | `None` | SDXLのTE1/TE2のLoRA学習を、指定した進行率またはステップ以降でフリーズ。`0.8` は80%時点、`100` 以上は絶対ステップ数。フリーズ後はoptimizer更新に加え、`--round_lora_step` と `--scale_weight_norms` の直接変更対象からも除外。 | LRを0にするのではなく対象パラメータを更新対象から外す。schedulerやTE別warmupとは独立に使用可能。 |
| `--grad_norm_mode {stable,stable_no_threshoff,gamble}` | `None` | `skip_grad_norm` 系の推奨プリセットを一括指定。`stable`=安定重視、`stable_no_threshoff`=`stable` から ThreshOff 区間を抑制、`gamble`=当たり狙い。全プリセットで勾配コサインログは無効。 | 指定時は個別オプションを無視し、`--no-skip_nan_immediate` / `--no-skip_inf_immediate` のみ上書き可。詳細: [docs/skip_grad_norm_refactor_plan-ja.md](docs/skip_grad_norm_refactor_plan-ja.md) |
| `--skip_grad_norm`, `--skip_grad_norm_max`, `--grad_norm_log`, `--grad_cosine_log`<br>`--nan_to_window`, `--inf_to_window`<br>`--skip_nan_immediate`, `--skip_inf_immediate`,<br>`--no-skip_nan_immediate`, `--no-skip_inf_immediate` | 混在 | 勾配ノルムのスキップ/ログ/NaN・Inf 挙動を詳細制御。<br>`--skip_grad_norm` は *N=200* の移動平均+2.5σで超過更新をスキップし、`--skip_grad_norm_max` で上限キャップ。<br>`--grad_norm_log` は 100 step ごとにログを追記し、`--grad_cosine_log` で類似度を追加。<br>NaN/Inf の窓混入や即時スキップの可否を切替可能。 | 主要既定値: `skip_grad_norm` 無効、`skip_grad_norm_max` 無制限、`grad_norm_log`/`grad_cosine_log` 無効、`nan_to_window`/`inf_to_window` False、`skip_nan_immediate`/`skip_inf_immediate` True。<br>foreach高速経路、従来経路との分岐、対応dtypeの解説: [docs/gradnorm_foreach_fastpath-ja.md](docs/gradnorm_foreach_fastpath-ja.md) |
| `--group_loss_log`, `--group_loss_ema_beta`,<br>`--group_loss_log_every_n_steps`, `--group_loss_epoch_summary` | 無効 (`beta=0.98`, `flush_every=100`) | subsetの `group` 単位で loss をオンラインEMA集計し、step/epoch CSVを出力。stepログは全step記録し、`every_n_steps` でまとめてflush。学習配分の偏り観測に使う。 | `batch_size=1` 専用。`skip_grad_norm` でskipされたstep・NaN/Inf stepは集計除外。詳細: [docs/group_loss_ema_logging-ja.md](docs/group_loss_ema_logging-ja.md) |
| `--avg_cp` | **False** | 有効化するとエポック間の LoRA 重みを平均して安定化（SWA/EMA 相当）。<br>  推奨プリセット：`--avg_cp --avg_window 4 --avg_begin 0.6 --avg_mode ema --avg_reset_stats`<br>  併用オプション:<br>  • `--avg_window <int>` 平均に使うチェックポイント数。<br>  • `--avg_begin <0-1>` 学習の進行率。ここを過ぎてから窓に溜め始め、<br>    窓が満杯になったエポック以降で平均が発動。<br>    流れ：継続補助エポック末に raw ckpt を保存 → ②窓が満杯なら平均 → 占有率制限平均後の<br>    重みで次エポックを開始。<br>  • `--avg_mode {uniform,ema,metric}` 平均方法。`uniform`=等重み, `ema`=指数移動平均,<br>    `metric`=指標重み付き（準備中）。<br>  • `--avg_reset_stats / --no_avg_reset_stats` 平均直後に Optimizer のモーメンタム統計を<br>    安全にリセットして発散を防ぐかどうか。<br>    注: `AdamW8bit` は optimizer state に `state1` / `state2` 等を使い、現行のリセット対象である `exp_avg` / `exp_avg_sq` / `exp_avg_max` を持たないため、実質何もリセットされません。 | LoRAを学習後に最後の数エポックを平均するといい結果になるという話があるので、学習後半から平均しながら学習を進められるるようにする検証用。<br>詳細: [docs/avg_cp_behavior-ja.md](docs/avg_cp_behavior-ja.md) |
| `--dq_delta_step` / `--dq_delta_bits` | `None` | 学習のforwardで、LoRAの“差分出力(Δ)”だけをフェイク量子化（STE）。重み自体は量子化しないため、勾配は恒等で流れる。<br>指定方法は2通り:<br>• `--dq_delta_step <float>` = 等間隔の刻み幅を直接指定。<br>• `--dq_delta_bits <int>` = Nビットの等間隔量子化を模擬（推奨: 8）。`stat`と`range_mul`からスケールを自動算出し、[-Qmax,Qmax]でクランプ（Qmax=2^(N-1)-1）。<br>併用オプション:<br>• `--dq_delta_mode {det,stoch}` `det`=最近傍、`stoch`=確率的丸め。<br>• `--dq_delta_begin <0-1>` 学習進行率。この割合以降のみ有効化。<br>• `--dq_delta_begin_after_lr_warmup` lr_warmup_steps 後に開始（`--dq_delta_begin` より優先）。<br>• `--dq_delta_scope {unet,te,both}` 従来の対象指定。現行の通常学習ではstep制御がUNet・TEを再び有効にするため、`unet`でもTEを量子化。ログ対象はこの値を継承し、自動調整対象は独立指定（詳細は量子化ガイド）。<br>• `--dq_delta_granularity {tensor,channel}` 粒度（テンソル全体/チャネル別）。<br>• `--dq_delta_stat {rms,absmax,none}` bits/stepのスケール基準（per-channel時はチャネルごとに計算）。<br>• `--dq_delta_range_mul <float>` bitsモード×`stat=rms`時の有効レンジ倍率（range=倍率×RMS、既定3.0）。<br>• `--dq_delta_bits_sched 'p1:bits1,p2:bits2,...'` 学習進行率pでビット数を段階的に切替（例: `0.0:6,0.5:8,0.8:10`）。<br>• `--dq_quantize_z` = Δ ではなく z=A(x) を量子化（B(Q(z))）。rank r の z を対象に統計を取るため軽量化。 | 実装は `networks/lora.py` の LoRA forward 内。SDXL でも有効。<br>仕組みの解説: [docs/dq_delta_mechanism-ja.md](docs/dq_delta_mechanism-ja.md)<br>※ LoRA-FA (`networks/lora_fa.py`) は現在メンテ対象外であり、サポートしていません。<br>※ `--dq_delta_bits` は上記解説の仕様準拠設定を推奨。 |
| `--dq_delta_use_triton`<br>`--dq_delta_triton_stats` | 無効 | **dq_deltaのoptional Triton高速化**。対応するchannel RMS scaleとstochastic fake quantを高速化する。`--dq_delta_triton_stats`を併用すると、対応するsummary/basicのlog/auto統計もfake quant Bへ融合する。未対応設定やkernel失敗時はPyTorchへfallback。 | Tritonはrequirementsに含めないため別途導入が必要。長時間検証済みの中心設定はSDXL LoRAの`8bit/channel/rms/stoch`、delta、UNet、fp16、summary/basic。対応条件・未検証設定・Windows導入・検証結果は [docs/triton_windows_setup.md](docs/triton_windows_setup.md) を参照。 |
| `--dq_delta_log`<br>`--dq_delta_auto_range_mul` | 無効 | **dq_delta のログ**と**range_mul の自動調整**。<br>• `--dq_delta_log` = dq_delta の統計ログを出力。<br>• `--dq_delta_auto_range_mul` = clip_rate を見て range_mul を自動調整。<br>• `--dq_delta_auto_scope {unet,te,both}` = 調整の判定に使う統計。通常はscope=bothでも判定はUNetの値が既定、TE専用時はTE。統合統計へ意図的に変更する場合のみauto_scope=bothを明示。ログ対象とは独立。<br>• `--dq_delta_auto_preset {default,clip_rate_high,clip_rate_high_narrow,clip_rate_mid,clip_rate_low,clip_rate_low_auto}` = auto 調整プリセット（clip_low/high のみ切替）。`clip_rate_low_auto` はlow帯から開始し、誤差負荷が高い場合はmid帯へ一方向に退避。既定では進捗0.55まで切替を許可。<br>• `--dq_delta_auto_use_raw` = auto 判定に clip_rate_raw も使う（既定 OFF）。mul の変化がなだらかになるため、`clip_rate_high_narrow` / `clip_rate_low` を追加。<br>• `--dq_delta_auto_init_range_mul_from_band` = clip帯中心から range_mul 初期値を自動算出（auto 有効時、`stat=rms` のみ）。<br>• `--dq_delta_auto_warmup` / `--no-dq_delta_auto_warmup` = 序盤は EMA/ログのみ更新し、range_mul を変更しない（既定 ON）。<br>• `--dq_delta_auto_warmup_updates <int>` = warmup 回数の上書き（0=内部デフォルト）。<br>プリセット例: `--dq_delta_auto_range_mul --dq_delta_auto_preset clip_rate_high`<br>発動条件:<br>• `--dq_delta_log` は dq_delta 有効時のみ。<br>• `--dq_delta_auto_range_mul` は **bits モード + `stat=rms`** の時のみ有効（`--dq_delta_bits` または `--dq_delta_bits_sched` が必要）。 | 詳細は [docs/dq_delta_autotune_spec-ja.md](docs/dq_delta_autotune_spec-ja.md) を参照。 |
| `--rank_log`<br>`--rank_log_every`<br>`--rank_log_mode`<br>`--rank_log_file` | 無効 (`every=100`, `mode=summary`) | LoRA重みから推定した rank 飽和指標（`RankSat*`, `RankTop1P95`, `RankEnergySum`）を独立ログとして出力。LRスナップショット（UNet / TE1 / TE2 の min/max）も併記。`--rank_log_mode per_module` の場合は診断レポート側で `down/mid/up` や `q/k/v/out` などの粗い group 集約グラフも生成可能。`--dq_delta_log` とは独立して動作し、dq_delta 無効時でも記録可能。 | 仕様は [docs/rank_log_spec-ja.md](docs/rank_log_spec-ja.md) を参照。 |
| `--noise_offset_random_min_ratio`<br>`--noise_offset_random_max_ratio`<br>`--noise_offset_random_min_ratio_sched`<br>`--noise_offset_random_max_ratio_sched` | `0.0 / 1.0 / None / None` | `--noise_offset_random_strength` 有効時の `noise_offset` ランダム振れ幅を制御。<br>• `min_ratio` / `max_ratio` = 下限/上限比率（0〜1）。<br>• `min_ratio_sched` / `max_ratio_sched` = 進行率で最小/最大比率を線形補間（例: `"0.0:0.8,0.5:0.6,1.0:0.75"` / `"0.0:0.8,0.5:1.0,1.0:0.8"`）。<br>• 序盤固定（min=max）→中盤拡大→終盤縮小のような制御が可能。<br>• 対応範囲は `train_network.py` 系（`sdxl_train_network.py` 含む）のみ。 | 仕様・計算式・既存オプションとの関係は [docs/noise_offset_extension-ja.md](docs/noise_offset_extension-ja.md) を参照。 |
| `--round_lora_step` | `None` | Optimizer更新の直後に、LoRAの学習対象パラメータを指定刻みで丸める実験機能。細部の記憶を抑え“特徴だけ”を残す方向に誘導。<br>併用オプション:<br>• `--round_lora_mode {det,stoch}` 丸め方式。`det`=最近傍丸め、`stoch`=確率的丸め。<br>• `--round_lora_every <int>` 同期更新のたびに N ステップごと適用。<br>• `--round_lora_begin <0-1>` 学習全体の進行率。この割合以降のみ丸めを開始。 | 実装は `train_network.py` の更新直後に `library/rounding_util.py` を呼び出し。SDXL でも有効（共通ループを利用）。 |


### 場所別の固定mul（SDXL LoRA）

通常学習の`--dq_delta_range_mul`に加え、次の4引数で一部のmulを上書きできます。
診断結果のJSONは不要です。対応する学習ネットワークは`networks.lora`です。

| 引数（いずれも既定`None`） | 適用先 |
|---|---|
| `--dq_delta_range_mul_attn2` | UNetのattn2 Q/K/V/Out |
| `--dq_delta_range_mul_te` | TE1・TE2共通 |
| `--dq_delta_range_mul_te1` | TE1個別。共通TE値より優先 |
| `--dq_delta_range_mul_te2` | TE2個別。共通TE値より優先 |

未指定の部位は基本mulを使います。研究で有望だった**attn2・TE高mul型**（旧候補A）の
固定参照は、その他UNet2.70・attn2と両TE3.75です。通常の学習コマンドに追加する引数例:

```text
--dq_delta_bits 8 --dq_delta_granularity channel --dq_delta_stat rms --dq_delta_mode stoch
--dq_delta_begin_after_lr_warmup --dq_delta_scope both
--dq_delta_range_mul 2.70 --dq_delta_range_mul_attn2 3.75 --dq_delta_range_mul_te 3.75
```

各行は追加引数のまとまりです。使用するシェルに合わせて連結してください。
固定bits・RMSのdelta量子化専用で、自動mul調整・bits schedule・z量子化・policy JSONとの併用はエラーです。
下の従来Preset Gはbits scheduleを含むため、そのまま場所別指定を足すことはできません。
場所別mulの新引数を省略した場合、固定mulの指定方法は従来どおりです。**`--dq_delta_scope unet`のままでもTE用mulは有効**です。
新しいコマンドはTE込みの意図を表す`both`を推奨し、TEの統計ログも必要なら`--dq_delta_log --dq_delta_log_scope both`を指定します。

**自動mul調整の最新仕様：通常のUNet＋TE学習では、`--dq_delta_scope both`でも自動判定に使うのはUNetの値です。**
`--dq_delta_auto_scope`未指定時もこの動作です。明示するなら`--dq_delta_scope both --dq_delta_log_scope both --dq_delta_auto_scope unet`で、TEも記録しつつUNet統計で判定します。調整されるのはTEにも使う共通mulです。統合統計での判定を選ぶ場合のみ`--dq_delta_auto_scope both`を指定します（TE専用時の既定はTE）。

2026-10-11の変更では、旧`both`実装との互換性より、今後`both`へ移行しても従来の`unet`運用の自動判定を保つことを優先しました。
場所別固定mulと自動調整は別の運用で、併用はエラーです。固定した配分をどう自動変更するかは未定義のため、片方を黙って無視しません。経緯と未採用の拡張案は[オートチューナ仕様](docs/dq_delta_autotune_spec-ja.md)を参照してください。

これは比較候補であり、全データ共通の最適設定ではありません。
[量子化ガイド](docs/dq_delta_mechanism-ja.md#場所別の固定mulをcliで指定する)、
[推奨設定一覧](docs/sdxl_lora_recommended_settings-ja.md#dq_delta-関連オプション)、
[CPU検証済み範囲とGPU受入手順](docs/dq_standard_validation-ja.md)を参照してください。

### 推奨プリセット

| 名称 | 目的 / 特徴 | 推奨コマンド例 |
|------|-------------|----------------|
| **Preset A — “当たり狙い”** | *NaN/Inf もスキップ*。スケールが際限なく上がるため破綻リスクはあるものの、少量高品質データで“化ける”ことがある。 | `--downscale_freq_shift  --te_mlp_fc_only --grad_norm_mode gamble` |
| **Preset B — “安定重視”** | *NaN/Inf をスキップしない*ことで GradScaler の自動調整を生かしつつ、動的しきい値で大スパイクのみ遮断。窓にNaN/Infを入れることで“ブレーキ解除”。最も汎用的。 | `--downscale_freq_shift --te_mlp_fc_only --grad_norm_mode stable` |
| **Preset E' — “実験”** | Preset B + エポック平均。途中から直近数個のエポックとの平均をとりながら学習を進める。(いいかも) | `Preset B` に `--avg_cp --avg_window 4 --avg_begin 0.6 --avg_mode ema --avg_reset_stats` を追加 |
| **Preset G — “量子化＋安全正規化”** | Preset B に fp16 安全正規化と LoRA Δ 量子化を組み合わせ、勾配スパイクを抑えつつ高周波を約束的に削るモード。キャラの保持と背景の滑らかさを両立しやすい反面、量子化と追加の正規化計算で処理時間はおおよそ 1.5 倍になる。 | `Preset B` に `--fp16_safe_norms --dq_delta_bits 8 --dq_delta_granularity channel --dq_delta_stat rms --dq_delta_range_mul 3.0 --dq_delta_mode stoch --dq_delta_begin 0 --dq_delta_scope unet --dq_delta_bits_sched "0.0:6,0.4:8,0.9:10"` を追加 |

**ターゲット想定**  
- `batch_size=1`、`fp16`、`rank≤6` など *メモリ制約の大きい環境*  
- *少量画像を 10k step 以上* 回すキャラクター LoRA の長時間学習

bf16 環境での挙動は未検証です。GradScaler が不要になるため `nan/inf` 系オプションは無効化して構いません。

---

### 使い方のヒント

1. **まずは Preset B** で学習曲線とログを観察し、`norm` が *skip* されずに推移していることを確認。  
2. キャラクターの再現度が足りなければ **Preset A** に切り替え、当たり／破綻のリスクをトレードオフ。  

**ツール一覧**

| ツール名 | 概要 | 説明 |
|---|---|---|
| `python -m dq_profile` | Experimental DQ Dataset Profilerを直接起動し、Local Body／Tailレポートを生成 | 既定はTE込み・最大52画像の`canonical-v2`。一律5点＋場所別mul候補、dropout OFF標準／ON任意。warmupを1回で共有する`standard`と独立snapshot検算の`strict`。出力は`lora_output/dq_dataset_profiler`。Safety/Fidelity診断であり最終画質推薦ではない。使い方: [docs/dq_dataset_profiler-ja.md](docs/dq_dataset_profiler-ja.md) |
| `sdxl_tokenize.py` | SDXLのTE1/TE2トークン分割の表示と候補探索 | [docs/sdxl_tokenize_tool-ja.md](docs/sdxl_tokenize_tool-ja.md) |
| `make_lora_diagnostic_report.py` | LoRA学習ログ（`grad_norm` / `dq_delta`）とLoRA重みを診断し、グラフ内蔵HTMLを生成 | 使い方とオプション詳細: [docs/make_lora_diagnostic_report-ja.md](docs/make_lora_diagnostic_report-ja.md) |
| `sdxl_lora_report_gui.py` | SDXL LoRAの一括生成・比較HTMLレポートをGUIで作成 | [docs/sdxl_lora_report_README-ja.md](docs/sdxl_lora_report_README-ja.md) |
| `sdxl_lora_report_cui.py` | JSON設定からSDXL LoRA比較レポートをCUI生成。GUIの下請けとしても使用 | [docs/sdxl_lora_report_README-ja.md](docs/sdxl_lora_report_README-ja.md) |
| `lora_ledger_gui.py` | LoRA学習結果と人間評価を管理するPySide6 GUIの軽量台帳 | 複数の保存先を再走査して追加登録し、学習設定・お気に入り・比較評価を記録。元ログ・重みは参照し、台帳はリポジトリ外へ保存。CSV・AI相談用データを書き出せます。起動は `lora_ledger_gui.bat`。使い方: [docs/lora-research-ledger-usage-ja.md](docs/lora-research-ledger-usage-ja.md) |
| `sdxl_gen_img.py` | SDXL画像生成スクリプト。本フォークでは `--network_lbw` でLoRA Block Weight指定に対応 | [docs/sdxl_gen_img_README-ja.md](docs/sdxl_gen_img_README-ja.md) |

### Experimental SDXL DQ Dataset Profiler

`python -m dq_profile`は、SDXL LoRAの通常学習とは独立して、同じsnapshotと入力から
複数の固定`range_mul`を比較する診断ツールです。各候補がno-quant勾配からどの程度
変化するかをBody／Tailとして測り、hard safety、Fidelity retained set、候補内の
相対的な強弱を自己完結HTMLへまとめます。

この診断は最終画質、量子化の採用可否、best mulを自動判定するものではありません。
比較可能性を保つため、初期Betaではrank 4、AdamW8bitFast、fp16 strictなどの
比較条件を固定します。新しい既定の`canonical-v2`はTEも量子化し、最大52実画像で
一律mul 5点（2.70 / 3.15 / 3.45 / 3.75 / 4.05）と、attn2・TE高mul型を最大3配分追加して比較します。
Body基準2配分と固定参照2.70/3.75を含み、同一配分は再利用するため最大8条件です。
`standard`は1回のwarmup後の状態を短いPrefix検算と診断本体で共有します。Prefix後は重み・optimizer・乱数などを復元し、一致を確認してから測定します。この共有化は従来の3回のwarmupを1回に減らすもので、共有化自体は画像数・反復数を変えません。CLIの追加は不要です。`strict`は従来通り独立snapshot A/Bと長いPrefixで検算します。
新標準ではどちらも追加の外側mul測定は行いません。新標準全体の実SDXL GPU受入は未実施です。

- 診断のdropoutは**OFFが既定**。`--dq-profile-dropout-on`で同じ候補のON確認も追加できます。通常学習のdropout設定は変更しません。
- `canonical-v2`の**確率的丸めは1回が既定**。`--dq-profile-quant-repeats=2`で従来の2回にできます。拡散ノイズ数・dropoutマスク数を増減する指定ではありません。旧`canonical-v1`は2回が既定です。
- `--dq-profile-uniform-only`で場所別配分を追加せず、TE込み一律5点だけを測れます。
- 初期状態とwarmup後の比較も既定で出力します。`--dq-profile-data-diagnostics=local`なら初期状態の追加forwardを省略します。
- TEを量子化しない旧方式は`--dq-profile-preset canonical-v1 --dq-profile-no-te-quantized`で明示します。新標準の追加配分とは別の診断です。
- レポートではP50・P75・Body・Tailの一律曲線と追加配分の点、部位別の勾配変化、Warmupでの誤差減少、量子化の影響を確認できます。

```bat
.\venv\Scripts\python.exe -m dq_profile ^
  --dq-profile-mode=standard ^
  --pretrained_model_name_or_path="D:\models\sdxl_base.safetensors" ^
  --dataset_config="D:\datasets\example\dataset.toml"
```

既定では`lora_output/dq_dataset_profiler`以下へrunごとの新規フォルダを作ります。
必要なCLI、固定条件、処理内容、所要時間、レポートの読み方は
[SDXL DQ Dataset Profiler利用ガイド](docs/dq_dataset_profiler-ja.md)を参照してください。

---

## 以下は本家由来の参考ドキュメントです

このforkのセットアップは[冒頭のWindows手順](#windows-installation-maruo)を参照してください。旧導入節は取り込み当時の内容を折りたたんで残しています。
<!--- ここまで自分の追記 --->


This repository contains training, generation and utility scripts for Stable Diffusion.

[__Change History__](#change-history) is moved to the bottom of the page. 
更新履歴は[ページ末尾](#change-history)に移しました。

Latest update: 2025-03-21 (Version 0.9.1)

[日本語版READMEはこちら](./README-ja.md)

The development version is in the `dev` branch. Please check the dev branch for the latest changes.

FLUX.1 and SD3/SD3.5 support is done in the `sd3` branch. If you want to train them, please use the sd3 branch.


For easier use (GUI and PowerShell scripts etc...), please visit [the repository maintained by bmaltais](https://github.com/bmaltais/kohya_ss). Thanks to @bmaltais!

This repository contains the scripts for:

* DreamBooth training, including U-Net and Text Encoder
* Fine-tuning (native training), including U-Net and Text Encoder
* LoRA training
* Textual Inversion training
* Image generation
* Model conversion (supports 1.x and 2.x, Stable Diffision ckpt/safetensors and Diffusers)

<details>
<summary>旧requirementsの説明（参考資料）</summary>

> 取り込み当時の参考資料です。現在のforkの導入・更新には使用せず、[このforkのWindows手順](#windows-installation-maruo)を参照してください。

## About requirements.txt

The file does not contain requirements for PyTorch. Because the version of PyTorch depends on the environment, it is not included in the file. Please install PyTorch first according to the environment. See installation instructions below.

The scripts are tested with Pytorch 2.1.2. PyTorch 2.2 or later will work. Please install the appropriate version of PyTorch and xformers.

</details>

## Links to usage documentation

Most of the documents are written in Japanese.

[English translation by darkstorm2150 is here](https://github.com/darkstorm2150/sd-scripts#links-to-usage-documentation). Thanks to darkstorm2150!

* [Training guide - common](./docs/train_README-ja.md) : data preparation, options etc... 
  * [Chinese version](./docs/train_README-zh.md)
* [SDXL training](./docs/train_SDXL-en.md) (English version)
* [Dataset config](./docs/config_README-ja.md) 
  * [English version](./docs/config_README-en.md)
* [DreamBooth training guide](./docs/train_db_README-ja.md)
* [Step by Step fine-tuning guide](./docs/fine_tune_README_ja.md):
* [Training LoRA](./docs/train_network_README-ja.md)
* [Training Textual Inversion](./docs/train_ti_README-ja.md)
* [Image generation](./docs/gen_img_README-ja.md)
* note.com [Model conversion](https://note.com/kohya_ss/n/n374f316fe4ad)

<details>
<summary>旧Windows導入・更新手順（参考資料・現在のforkには使用しない）</summary>

> 取り込み当時の参考資料です。現在のforkの導入・更新には使用せず、[このforkのWindows手順](#windows-installation-maruo)を参照してください。

## Windows Required Dependencies

Python 3.10.6 and Git:

- Python 3.10.6: https://www.python.org/ftp/python/3.10.6/python-3.10.6-amd64.exe
- git: https://git-scm.com/download/win

Python 3.10.x, 3.11.x, and 3.12.x will work but not tested.

Give unrestricted script access to powershell so venv can work:

- Open an administrator powershell window
- Type `Set-ExecutionPolicy Unrestricted` and answer A
- Close admin powershell window

## Windows Installation

Open a regular Powershell terminal and type the following inside:

```powershell
git clone https://github.com/kohya-ss/sd-scripts.git
cd sd-scripts

python -m venv venv
.\venv\Scripts\activate

pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install --upgrade -r requirements.txt
pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118

accelerate config
```

If `python -m venv` shows only `python`, change `python` to `py`.

Note: Now `bitsandbytes==0.44.0`, `prodigyopt==1.0` and `lion-pytorch==0.0.6` are included in the requirements.txt. If you'd like to use the another version, please install it manually.

This installation is for CUDA 11.8. If you use a different version of CUDA, please install the appropriate version of PyTorch and xformers. For example, if you use CUDA 12, please install `pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121` and `pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu121`.

If you use PyTorch 2.2 or later, please change `torch==2.1.2` and `torchvision==0.16.2` and `xformers==0.0.23.post1` to the appropriate version.

<!-- 
cp .\bitsandbytes_windows\*.dll .\venv\Lib\site-packages\bitsandbytes\
cp .\bitsandbytes_windows\cextension.py .\venv\Lib\site-packages\bitsandbytes\cextension.py
cp .\bitsandbytes_windows\main.py .\venv\Lib\site-packages\bitsandbytes\cuda_setup\main.py
-->
Answers to accelerate config:

```txt
- This machine
- No distributed training
- NO
- NO
- NO
- all
- fp16
```

If you'd like to use bf16, please answer `bf16` to the last question.

Note: Some user reports ``ValueError: fp16 mixed precision requires a GPU`` is occurred in training. In this case, answer `0` for the 6th question: 
``What GPU(s) (by id) should be used for training on this machine as a comma-separated list? [all]:`` 

(Single GPU with id `0` will be used.)

## Upgrade

When a new release comes out you can upgrade your repo with the following command:

```powershell
cd sd-scripts
git pull
.\venv\Scripts\activate
pip install --use-pep517 --upgrade -r requirements.txt
```

Once the commands have completed successfully you should be ready to use the new version.

### Upgrade PyTorch

If you want to upgrade PyTorch, you can upgrade it with `pip install` command in [Windows Installation](#windows-installation) section. `xformers` is also required to be upgraded when PyTorch is upgraded.

</details>

## Credits

The implementation for LoRA is based on [cloneofsimo's repo](https://github.com/cloneofsimo/lora). Thank you for great work!

The LoRA expansion to Conv2d 3x3 was initially released by cloneofsimo and its effectiveness was demonstrated at [LoCon](https://github.com/KohakuBlueleaf/LoCon) by KohakuBlueleaf. Thank you so much KohakuBlueleaf!

## License

The majority of scripts is licensed under ASL 2.0 (including codes from Diffusers, cloneofsimo's and LoCon), however portions of the project are available under separate license terms:

[Memory Efficient Attention Pytorch](https://github.com/lucidrains/memory-efficient-attention-pytorch): MIT

[bitsandbytes](https://github.com/TimDettmers/bitsandbytes): MIT ([license](third_party/bitsandbytes-LICENSE.txt))

[BLIP](https://github.com/salesforce/BLIP): BSD-3-Clause


## Change History

### Mar 21, 2025 /  2025-03-21 Version 0.9.1

- Fixed a bug where some of LoRA modules for CLIP Text Encoder were not trained. Thank you Nekotekina for PR [#1964](https://github.com/kohya-ss/sd-scripts/pull/1964)
  - The LoRA modules for CLIP Text Encoder are now 264 modules, which is the same as before. Only 88 modules were trained in the previous version. 

### Jan 17, 2025 /  2025-01-17 Version 0.9.0

- __important__ The dependent libraries are updated. Please see [Upgrade](#upgrade) and update the libraries.
  - bitsandbytes, transformers, accelerate and huggingface_hub are updated. 
  - If you encounter any issues, please report them.

- The dev branch is merged into main. The documentation is delayed, and I apologize for that. I will gradually improve it.
- The state just before the merge is released as Version 0.8.8, so please use it if you encounter any issues.
- The following changes are included.

#### Changes

- Fixed a bug where the loss weight was incorrect when `--debiased_estimation_loss` was specified with `--v_parameterization`. PR [#1715](https://github.com/kohya-ss/sd-scripts/pull/1715) Thanks to catboxanon! See [the PR](https://github.com/kohya-ss/sd-scripts/pull/1715) for details.
  - Removed the warning when `--v_parameterization` is specified in SDXL and SD1.5. PR [#1717](https://github.com/kohya-ss/sd-scripts/pull/1717)

- There was a bug where the min_bucket_reso/max_bucket_reso in the dataset configuration did not create the correct resolution bucket if it was not divisible by bucket_reso_steps. These values are now warned and automatically rounded to a divisible value. Thanks to Maru-mee for raising the issue. Related PR [#1632](https://github.com/kohya-ss/sd-scripts/pull/1632)

- `bitsandbytes` is updated to 0.44.0. Now you can use `AdEMAMix8bit` and `PagedAdEMAMix8bit` in the training script. PR [#1640](https://github.com/kohya-ss/sd-scripts/pull/1640) Thanks to sdbds!
  - There is no abbreviation, so please specify the full path like `--optimizer_type bitsandbytes.optim.AdEMAMix8bit` (not bnb but bitsandbytes).

- Fixed a bug in the cache of latents. When `flip_aug`, `alpha_mask`, and `random_crop` are different in multiple subsets in the dataset configuration file (.toml), the last subset is used instead of reflecting them correctly.

- Fixed an issue where the timesteps in the batch were the same when using Huber loss. PR [#1628](https://github.com/kohya-ss/sd-scripts/pull/1628) Thanks to recris!

- Improvements in OFT (Orthogonal Finetuning) Implementation
  1. Optimization of Calculation Order:
      - Changed the calculation order in the forward method from (Wx)R to W(xR).
      - This has improved computational efficiency and processing speed.
  2. Correction of Bias Application:
      - In the previous implementation, R was incorrectly applied to the bias.
      - The new implementation now correctly handles bias by using F.conv2d and F.linear.
  3. Efficiency Enhancement in Matrix Operations:
      - Introduced einsum in both the forward and merge_to methods.
      - This has optimized matrix operations, resulting in further speed improvements.
  4. Proper Handling of Data Types:
      - Improved to use torch.float32 during calculations and convert results back to the original data type.
      - This maintains precision while ensuring compatibility with the original model.
  5. Unified Processing for Conv2d and Linear Layers:
     - Implemented a consistent method for applying OFT to both layer types.
  - These changes have made the OFT implementation more efficient and accurate, potentially leading to improved model performance and training stability.

  - Additional Information
    * Recommended α value for OFT constraint: We recommend using α values between 1e-4 and 1e-2. This differs slightly from the original implementation of "(α\*out_dim\*out_dim)". Our implementation uses "(α\*out_dim)", hence we recommend higher values than the 1e-5 suggested in the original implementation.

    * Performance Improvement: Training speed has been improved by approximately 30%.

    * Inference Environment: This implementation is compatible with and operates within Stable Diffusion web UI (SD1/2 and SDXL).

- The INVERSE_SQRT, COSINE_WITH_MIN_LR, and WARMUP_STABLE_DECAY learning rate schedules are now available in the transformers library. See PR [#1393](https://github.com/kohya-ss/sd-scripts/pull/1393) for details. Thanks to sdbds!
  - See the [transformers documentation](https://huggingface.co/docs/transformers/v4.44.2/en/main_classes/optimizer_schedules#schedules) for details on each scheduler.
  - `--lr_warmup_steps` and `--lr_decay_steps` can now be specified as a ratio of the number of training steps, not just the step value. Example: `--lr_warmup_steps=0.1` or `--lr_warmup_steps=10%`, etc.

- When enlarging images in the script (when the size of the training image is small and bucket_no_upscale is not specified), it has been changed to use Pillow's resize and LANCZOS interpolation instead of OpenCV2's resize and Lanczos4 interpolation. The quality of the image enlargement may be slightly improved. PR [#1426](https://github.com/kohya-ss/sd-scripts/pull/1426) Thanks to sdbds!

- Sample image generation during training now works on non-CUDA devices. PR [#1433](https://github.com/kohya-ss/sd-scripts/pull/1433) Thanks to millie-v!

- `--v_parameterization` is available in `sdxl_train.py`. The results are unpredictable, so use with caution. PR [#1505](https://github.com/kohya-ss/sd-scripts/pull/1505) Thanks to liesened!

- Fused optimizer is available for SDXL training. PR [#1259](https://github.com/kohya-ss/sd-scripts/pull/1259) Thanks to 2kpr!
  - The memory usage during training is significantly reduced by integrating the optimizer's backward pass with step. The training results are the same as before, but if you have plenty of memory, the speed will be slower.
  - Specify the `--fused_backward_pass` option in `sdxl_train.py`. At this time, only AdaFactor is supported. Gradient accumulation is not available.
  - Setting mixed precision to `no` seems to use less memory than `fp16` or `bf16`.
  - Training is possible with a memory usage of about 17GB with a batch size of 1 and fp32. If you specify the `--full_bf16` option, you can further reduce the memory usage (but the accuracy will be lower). With the same memory usage as before, you can increase the batch size.
  - PyTorch 2.1 or later is required because it uses the new API `Tensor.register_post_accumulate_grad_hook(hook)`.
  - Mechanism: Normally, backward -> step is performed for each parameter, so all gradients need to be temporarily stored in memory. "Fuse backward and step" reduces memory usage by performing backward/step for each parameter and reflecting the gradient immediately. The more parameters there are, the greater the effect, so it is not effective in other training scripts (LoRA, etc.) where the memory usage peak is elsewhere, and there are no plans to implement it in those training scripts.

- Optimizer groups feature is added to SDXL training. PR [#1319](https://github.com/kohya-ss/sd-scripts/pull/1319)
  - Memory usage is reduced by the same principle as Fused optimizer. The training results and speed are the same as Fused optimizer.
  - Specify the number of groups like `--fused_optimizer_groups 10` in `sdxl_train.py`. Increasing the number of groups reduces memory usage but slows down training. Since the effect is limited to a certain number, it is recommended to specify 4-10.
  - Any optimizer can be used, but optimizers that automatically calculate the learning rate (such as D-Adaptation and Prodigy) cannot be used. Gradient accumulation is not available.
  - `--fused_optimizer_groups` cannot be used with `--fused_backward_pass`. When using AdaFactor, the memory usage is slightly larger than with Fused optimizer. PyTorch 2.1 or later is required.
  - Mechanism: While Fused optimizer performs backward/step for individual parameters within the optimizer, optimizer groups reduce memory usage by grouping parameters and creating multiple optimizers to perform backward/step for each group. Fused optimizer requires implementation on the optimizer side, while optimizer groups are implemented only on the training script side.

- LoRA+ is supported. PR [#1233](https://github.com/kohya-ss/sd-scripts/pull/1233) Thanks to rockerBOO!
  - LoRA+ is a method to improve training speed by increasing the learning rate of the UP side (LoRA-B) of LoRA. Specify the multiple. The original paper recommends 16, but adjust as needed. Please see the PR for details.
  - Specify `loraplus_lr_ratio` with `--network_args`. Example: `--network_args "loraplus_lr_ratio=16"`
  - `loraplus_unet_lr_ratio` and `loraplus_lr_ratio` can be specified separately for U-Net and Text Encoder.
    - Example: `--network_args "loraplus_unet_lr_ratio=16" "loraplus_text_encoder_lr_ratio=4"` or `--network_args "loraplus_lr_ratio=16" "loraplus_text_encoder_lr_ratio=4"` etc.
  - `network_module` `networks.lora` and `networks.dylora` are available.

- The feature to use the transparency (alpha channel) of the image as a mask in the loss calculation has been added. PR [#1223](https://github.com/kohya-ss/sd-scripts/pull/1223) Thanks to u-haru!
  - The transparent part is ignored during training. Specify the `--alpha_mask` option in the training script or specify `alpha_mask = true` in the dataset configuration file.
  - See [About masked loss](./docs/masked_loss_README.md) for details.

- LoRA training in SDXL now supports block-wise learning rates and block-wise dim (rank). PR [#1331](https://github.com/kohya-ss/sd-scripts/pull/1331) 
  - Specify the learning rate and dim (rank) for each block.
  - See [Block-wise learning rates in LoRA](./docs/train_network_README-ja.md#階層別学習率) for details (Japanese only).

- Negative learning rates can now be specified during SDXL model training. PR [#1277](https://github.com/kohya-ss/sd-scripts/pull/1277) Thanks to Cauldrath!
  - The model is trained to move away from the training images, so the model is easily collapsed. Use with caution. A value close to 0 is recommended.
  - When specifying from the command line, use `=` like `--learning_rate=-1e-7`.

- Training scripts can now output training settings to wandb or Tensor Board logs. Specify the `--log_config` option. PR [#1285](https://github.com/kohya-ss/sd-scripts/pull/1285)  Thanks to ccharest93, plucked, rockerBOO, and VelocityRa!
  - Some settings, such as API keys and directory specifications, are not output due to security issues.

- The ControlNet training script `train_controlnet.py` for SD1.5/2.x was not working, but it has been fixed. PR [#1284](https://github.com/kohya-ss/sd-scripts/pull/1284) Thanks to sdbds!

- `train_network.py` and `sdxl_train_network.py` now restore the order/position of data loading from DataSet when resuming training. PR [#1353](https://github.com/kohya-ss/sd-scripts/pull/1353) [#1359](https://github.com/kohya-ss/sd-scripts/pull/1359) Thanks to KohakuBlueleaf!
  - This resolves the issue where the order of data loading from DataSet changes when resuming training.
  - Specify the `--skip_until_initial_step` option to skip data loading until the specified step. If not specified, data loading starts from the beginning of the DataSet (same as before).
  - If `--resume` is specified, the step saved in the state is used.
  - Specify the `--initial_step` or `--initial_epoch` option to skip data loading until the specified step or epoch. Use these options in conjunction with `--skip_until_initial_step`. These options can be used without `--resume` (use them when resuming training with `--network_weights`).

- An option `--disable_mmap_load_safetensors` is added to disable memory mapping when loading the model's .safetensors in SDXL. PR [#1266](https://github.com/kohya-ss/sd-scripts/pull/1266) Thanks to Zovjsra!
  - It seems that the model file loading is faster in the WSL environment etc.
  - Available in `sdxl_train.py`, `sdxl_train_network.py`, `sdxl_train_textual_inversion.py`, and `sdxl_train_control_net_lllite.py`.

- When there is an error in the cached latents file on disk, the file name is now displayed. PR [#1278](https://github.com/kohya-ss/sd-scripts/pull/1278) Thanks to Cauldrath!

- Fixed an error that occurs when specifying `--max_dataloader_n_workers` in `tag_images_by_wd14_tagger.py` when Onnx is not used. PR [#1291](
https://github.com/kohya-ss/sd-scripts/pull/1291) issue [#1290](
https://github.com/kohya-ss/sd-scripts/pull/1290) Thanks to frodo821!

- Fixed a bug that `caption_separator` cannot be specified in the subset in the dataset settings .toml file.  [#1312](https://github.com/kohya-ss/sd-scripts/pull/1312) and [#1313](https://github.com/kohya-ss/sd-scripts/pull/1312) Thanks to rockerBOO!

- Fixed a potential bug in ControlNet-LLLite training. PR [#1322](https://github.com/kohya-ss/sd-scripts/pull/1322) Thanks to aria1th!

- Fixed some bugs when using DeepSpeed. Related [#1247](https://github.com/kohya-ss/sd-scripts/pull/1247)

- Added a prompt option `--f` to `gen_imgs.py` to specify the file name when saving. Also, Diffusers-based keys for LoRA weights are now supported.

#### 変更点

- devブランチがmainにマージされました。ドキュメントの整備が遅れており申し訳ありません。少しずつ整備していきます。
- マージ直前の状態が Version 0.8.8 としてリリースされていますので、問題があればそちらをご利用ください。
- 以下の変更が含まれます。

- SDXL の学習時に Fused optimizer が使えるようになりました。PR [#1259](https://github.com/kohya-ss/sd-scripts/pull/1259) 2kpr 氏に感謝します。
  - optimizer の backward pass に step を統合することで学習時のメモリ使用量を大きく削減します。学習結果は未適用時と同一ですが、メモリが潤沢にある場合は速度は遅くなります。
  - `sdxl_train.py` に `--fused_backward_pass` オプションを指定してください。現時点では optimizer は AdaFactor のみ対応しています。また gradient accumulation は使えません。
  - mixed precision は `no` のほうが `fp16` や `bf16` よりも使用メモリ量が少ないようです。
  - バッチサイズ 1、fp32 で 17GB 程度で学習可能なようです。`--full_bf16` オプションを指定するとさらに削減できます（精度は劣ります）。以前と同じメモリ使用量ではバッチサイズを増やせます。
  - PyTorch 2.1 以降の新 API `Tensor.register_post_accumulate_grad_hook(hook)` を使用しているため、PyTorch 2.1 以降が必要です。
  - 仕組み：通常は backward -> step の順で行うためすべての勾配を一時的にメモリに保持する必要があります。「backward と step の統合」はパラメータごとに backward/step を行って、勾配をすぐ反映することでメモリ使用量を削減します。パラメータ数が多いほど効果が大きいため、SDXL の学習以外（LoRA 等）ではほぼ効果がなく（メモリ使用量のピークが他の場所にあるため）、それらの学習スクリプトへの実装予定もありません。

- SDXL の学習時に optimizer group 機能を追加しました。PR [#1319](https://github.com/kohya-ss/sd-scripts/pull/1319)
  - Fused optimizer と同様の原理でメモリ使用量を削減します。学習結果や速度についても同様です。
  - `sdxl_train.py` に `--fused_optimizer_groups 10` のようにグループ数を指定してください。グループ数を増やすとメモリ使用量が削減されますが、速度は遅くなります。ある程度の数までしか効果がないため、4~10 程度を指定すると良いでしょう。
  - 任意の optimizer が使えますが、学習率を自動計算する optimizer （D-Adaptation や Prodigy など）は使えません。gradient accumulation は使えません。
  - `--fused_optimizer_groups` は `--fused_backward_pass` と併用できません。AdaFactor 使用時は Fused optimizer よりも若干メモリ使用量は大きくなります。PyTorch 2.1 以降が必要です。
  - 仕組み：Fused optimizer が optimizer 内で個別のパラメータについて backward/step を行っているのに対して、optimizer groups はパラメータをグループ化して複数の optimizer を作成し、それぞれ backward/step を行うことでメモリ使用量を削減します。Fused optimizer は optimizer 側の実装が必要ですが、optimizer groups は学習スクリプト側のみで実装されています。やはり SDXL の学習でのみ効果があります。

- LoRA+ がサポートされました。PR [#1233](https://github.com/kohya-ss/sd-scripts/pull/1233) rockerBOO 氏に感謝します。
  - LoRA の UP 側（LoRA-B）の学習率を上げることで学習速度の向上を図る手法です。倍数で指定します。元の論文では 16 が推奨されていますが、データセット等にもよりますので、適宜調整してください。PR もあわせてご覧ください。
  - `--network_args` で `loraplus_lr_ratio` を指定します。例：`--network_args "loraplus_lr_ratio=16"`
  - `loraplus_unet_lr_ratio` と `loraplus_lr_ratio` で、U-Net および Text Encoder に個別の値を指定することも可能です。
    - 例：`--network_args "loraplus_unet_lr_ratio=16" "loraplus_text_encoder_lr_ratio=4"` または `--network_args "loraplus_lr_ratio=16" "loraplus_text_encoder_lr_ratio=4"` など
  - `network_module` の `networks.lora` および `networks.dylora` で使用可能です。

- 画像の透明度（アルファチャネル）をロス計算時のマスクとして使用する機能が追加されました。PR [#1223](https://github.com/kohya-ss/sd-scripts/pull/1223) u-haru 氏に感謝します。
  - 透明部分が学習時に無視されるようになります。学習スクリプトに `--alpha_mask` オプションを指定するか、データセット設定ファイルに `alpha_mask = true` を指定してください。
  - 詳細は [マスクロスについて](./docs/masked_loss_README-ja.md) をご覧ください。

- SDXL の LoRA で階層別学習率、階層別 dim (rank) をサポートしました。PR [#1331](https://github.com/kohya-ss/sd-scripts/pull/1331) 
  - ブロックごとに学習率および dim (rank) を指定することができます。
  - 詳細は [LoRA の階層別学習率](./docs/train_network_README-ja.md#階層別学習率) をご覧ください。

- `sdxl_train.py` での SDXL モデル学習時に負の学習率が指定できるようになりました。PR [#1277](https://github.com/kohya-ss/sd-scripts/pull/1277) Cauldrath 氏に感謝します。
  - 学習画像から離れるように学習するため、モデルは容易に崩壊します。注意して使用してください。0 に近い値を推奨します。
  - コマンドラインから指定する場合、`--learning_rate=-1e-7` のように`=` を使ってください。

- 各学習スクリプトで学習設定を wandb や Tensor Board などのログに出力できるようになりました。`--log_config` オプションを指定してください。PR [#1285](https://github.com/kohya-ss/sd-scripts/pull/1285)  ccharest93 氏、plucked 氏、rockerBOO 氏および VelocityRa 氏に感謝します。
  - API キーや各種ディレクトリ指定など、一部の設定はセキュリティ上の問題があるため出力されません。

- SD1.5/2.x 用の ControlNet 学習スクリプト `train_controlnet.py` が動作しなくなっていたのが修正されました。PR [#1284](https://github.com/kohya-ss/sd-scripts/pull/1284) sdbds 氏に感謝します。

- `train_network.py` および `sdxl_train_network.py` で、学習再開時に DataSet の読み込み順についても復元できるようになりました。PR [#1353](https://github.com/kohya-ss/sd-scripts/pull/1353) [#1359](https://github.com/kohya-ss/sd-scripts/pull/1359) KohakuBlueleaf 氏に感謝します。
  - これにより、学習再開時に DataSet の読み込み順が変わってしまう問題が解消されます。
  - `--skip_until_initial_step` オプションを指定すると、指定したステップまで DataSet 読み込みをスキップします。指定しない場合の動作は変わりません（DataSet の最初から読み込みます）
  - `--resume` オプションを指定すると、state に保存されたステップ数が使用されます。
  - `--initial_step` または `--initial_epoch` オプションを指定すると、指定したステップまたはエポックまで DataSet 読み込みをスキップします。これらのオプションは `--skip_until_initial_step` と併用してください。またこれらのオプションは `--resume` と併用しなくても使えます（`--network_weights` を用いた学習再開時などにお使いください ）。

- SDXL でモデルの .safetensors を読み込む際にメモリマッピングを無効化するオプション `--disable_mmap_load_safetensors` が追加されました。PR [#1266](https://github.com/kohya-ss/sd-scripts/pull/1266) Zovjsra 氏に感謝します。
  - WSL 環境等でモデルファイルの読み込みが高速化されるようです。
  - `sdxl_train.py`、`sdxl_train_network.py`、`sdxl_train_textual_inversion.py`、`sdxl_train_control_net_lllite.py` で使用可能です。

- ディスクにキャッシュされた latents ファイルに何らかのエラーがあったとき、そのファイル名が表示されるようになりました。 PR [#1278](https://github.com/kohya-ss/sd-scripts/pull/1278) Cauldrath 氏に感謝します。

- `tag_images_by_wd14_tagger.py` で Onnx 未使用時に `--max_dataloader_n_workers` を指定するとエラーになる不具合が修正されました。 PR [#1291](
https://github.com/kohya-ss/sd-scripts/pull/1291) issue [#1290](
https://github.com/kohya-ss/sd-scripts/pull/1290) frodo821 氏に感謝します。

- データセット設定の .toml ファイルで、`caption_separator` が subset に指定できない不具合が修正されました。 PR [#1312](https://github.com/kohya-ss/sd-scripts/pull/1312) および [#1313](https://github.com/kohya-ss/sd-scripts/pull/1313) rockerBOO 氏に感謝します。

- ControlNet-LLLite 学習時の潜在バグが修正されました。 PR [#1322](https://github.com/kohya-ss/sd-scripts/pull/1322) aria1th 氏に感謝します。

- DeepSpeed 使用時のいくつかのバグを修正しました。関連 [#1247](https://github.com/kohya-ss/sd-scripts/pull/1247)

- `gen_imgs.py` のプロンプトオプションに、保存時のファイル名を指定する `--f` オプションを追加しました。また同スクリプトで Diffusers ベースのキーを持つ LoRA の重みに対応しました。


### Oct 27, 2024 / 2024-10-27:

- `svd_merge_lora.py` VRAM usage has been reduced. However, main memory usage will increase (32GB is sufficient).
- This will be included in the next release.
- `svd_merge_lora.py` のVRAM使用量を削減しました。ただし、メインメモリの使用量は増加します（32GBあれば十分です）。
- これは次回リリースに含まれます。

### Oct 26, 2024 / 2024-10-26: 

- Fixed a bug in `svd_merge_lora.py`, `sdxl_merge_lora.py`, and `resize_lora.py` where the hash value of LoRA metadata was not correctly calculated when the `save_precision` was different from the  `precision` used in the calculation. See issue [#1722](https://github.com/kohya-ss/sd-scripts/pull/1722) for details. Thanks to JujoHotaru for raising the issue.
- It will be included in the next release.

- `svd_merge_lora.py`、`sdxl_merge_lora.py`、`resize_lora.py`で、保存時の精度が計算時の精度と異なる場合、LoRAメタデータのハッシュ値が正しく計算されない不具合を修正しました。詳細は issue [#1722](https://github.com/kohya-ss/sd-scripts/pull/1722) をご覧ください。問題提起していただいた JujoHotaru 氏に感謝します。
- 以上は次回リリースに含まれます。

### Sep 13, 2024 / 2024-09-13: 

- `sdxl_merge_lora.py` now supports OFT. Thanks to Maru-mee for the PR [#1580](https://github.com/kohya-ss/sd-scripts/pull/1580). 
- `svd_merge_lora.py` now supports LBW. Thanks to terracottahaniwa. See PR [#1575](https://github.com/kohya-ss/sd-scripts/pull/1575) for details.
- `sdxl_merge_lora.py` also supports LBW. 
- See [LoRA Block Weight](https://github.com/hako-mikan/sd-webui-lora-block-weight) by hako-mikan for details on LBW.
- These will be included in the next release.

- `sdxl_merge_lora.py` が OFT をサポートされました。PR [#1580](https://github.com/kohya-ss/sd-scripts/pull/1580) Maru-mee 氏に感謝します。
- `svd_merge_lora.py` で LBW がサポートされました。PR [#1575](https://github.com/kohya-ss/sd-scripts/pull/1575) terracottahaniwa 氏に感謝します。
- `sdxl_merge_lora.py` でも LBW がサポートされました。
- LBW の詳細は hako-mikan 氏の [LoRA Block Weight](https://github.com/hako-mikan/sd-webui-lora-block-weight) をご覧ください。
- 以上は次回リリースに含まれます。

### Jun 23, 2024 / 2024-06-23: 

- Fixed `cache_latents.py` and `cache_text_encoder_outputs.py` not working. (Will be included in the next release.)

- `cache_latents.py` および `cache_text_encoder_outputs.py` が動作しなくなっていたのを修正しました。（次回リリースに含まれます。）

### Apr 7, 2024 / 2024-04-07: v0.8.7

- The default value of `huber_schedule` in Scheduled Huber Loss is changed from `exponential` to `snr`, which is expected to give better results.

- Scheduled Huber Loss の `huber_schedule` のデフォルト値を `exponential` から、より良い結果が期待できる `snr` に変更しました。

### Apr 7, 2024 / 2024-04-07: v0.8.6

#### Highlights

- The dependent libraries are updated. Please see [Upgrade](#upgrade) and update the libraries.
  - Especially `imagesize` is newly added, so if you cannot update the libraries immediately, please install with `pip install imagesize==1.4.1` separately.
  - `bitsandbytes==0.43.0`, `prodigyopt==1.0`, `lion-pytorch==0.0.6` are included in the requirements.txt.
    - `bitsandbytes` no longer requires complex procedures as it now officially supports Windows.  
  - Also, the PyTorch version is updated to 2.1.2 (PyTorch does not need to be updated immediately). In the upgrade procedure, PyTorch is not updated, so please manually install or update torch, torchvision, xformers if necessary (see [Upgrade PyTorch](#upgrade-pytorch)).
- When logging to wandb is enabled, the entire command line is exposed. Therefore, it is recommended to write wandb API key and HuggingFace token in the configuration file (`.toml`). Thanks to bghira for raising the issue.
  - A warning is displayed at the start of training if such information is included in the command line.
  - Also, if there is an absolute path, the path may be exposed, so it is recommended to specify a relative path or write it in the configuration file. In such cases, an INFO log is displayed.
  - See [#1123](https://github.com/kohya-ss/sd-scripts/pull/1123) and PR [#1240](https://github.com/kohya-ss/sd-scripts/pull/1240) for details.
- Colab seems to stop with log output. Try specifying `--console_log_simple` option in the training script to disable rich logging.
- Other improvements include the addition of masked loss, scheduled Huber Loss, DeepSpeed support, dataset settings improvements, and image tagging improvements. See below for details.

#### Training scripts

- `train_network.py` and `sdxl_train_network.py` are modified to record some dataset settings in the metadata of the trained model (`caption_prefix`, `caption_suffix`, `keep_tokens_separator`, `secondary_separator`, `enable_wildcard`).
- Fixed a bug that U-Net and Text Encoders are included in the state in `train_network.py` and `sdxl_train_network.py`. The saving and loading of the state are faster, the file size is smaller, and the memory usage when loading is reduced.
- DeepSpeed is supported. PR [#1101](https://github.com/kohya-ss/sd-scripts/pull/1101)  and [#1139](https://github.com/kohya-ss/sd-scripts/pull/1139) Thanks to BootsofLagrangian! See PR [#1101](https://github.com/kohya-ss/sd-scripts/pull/1101) for details.
- The masked loss is supported in each training script. PR [#1207](https://github.com/kohya-ss/sd-scripts/pull/1207) See [Masked loss](#about-masked-loss) for details.
- Scheduled Huber Loss has been introduced to each training scripts. PR [#1228](https://github.com/kohya-ss/sd-scripts/pull/1228/) Thanks to kabachuha for the PR and cheald, drhead, and others for the discussion! See the PR and [Scheduled Huber Loss](#about-scheduled-huber-loss) for details.
- The options `--noise_offset_random_strength` and `--ip_noise_gamma_random_strength` are added to each training script. These options can be used to vary the noise offset and ip noise gamma in the range of 0 to the specified value. PR [#1177](https://github.com/kohya-ss/sd-scripts/pull/1177) Thanks to KohakuBlueleaf!
- The options `--save_state_on_train_end` are added to each training script. PR [#1168](https://github.com/kohya-ss/sd-scripts/pull/1168) Thanks to gesen2egee!
- The options `--sample_every_n_epochs` and `--sample_every_n_steps` in each training script now display a warning and ignore them when a number less than or equal to `0` is specified. Thanks to S-Del for raising the issue.

#### Dataset settings

- The [English version of the dataset settings documentation](./docs/config_README-en.md) is added. PR [#1175](https://github.com/kohya-ss/sd-scripts/pull/1175) Thanks to darkstorm2150!
- The `.toml` file for the dataset config is now read in UTF-8 encoding. PR [#1167](https://github.com/kohya-ss/sd-scripts/pull/1167) Thanks to Horizon1704!
- Fixed a bug that the last subset settings are applied to all images when multiple subsets of regularization images are specified in the dataset settings. The settings for each subset are correctly applied to each image. PR [#1205](https://github.com/kohya-ss/sd-scripts/pull/1205) Thanks to feffy380!
- Some features are added to the dataset subset settings.
  - `secondary_separator` is added to specify the tag separator that is not the target of shuffling or dropping. 
    - Specify `secondary_separator=";;;"`. When you specify `secondary_separator`, the part is not shuffled or dropped. 
  - `enable_wildcard` is added. When set to `true`, the wildcard notation `{aaa|bbb|ccc}` can be used. The multi-line caption is also enabled.
  - `keep_tokens_separator` is updated to be used twice in the caption. When you specify `keep_tokens_separator="|||"`, the part divided by the second `|||` is not shuffled or dropped and remains at the end.
  - The existing features `caption_prefix` and `caption_suffix` can be used together. `caption_prefix` and `caption_suffix` are processed first, and then `enable_wildcard`, `keep_tokens_separator`, shuffling and dropping, and `secondary_separator` are processed in order.
  - See [Dataset config](./docs/config_README-en.md) for details.
- The dataset with DreamBooth method supports caching image information (size, caption). PR [#1178](https://github.com/kohya-ss/sd-scripts/pull/1178) and [#1206](https://github.com/kohya-ss/sd-scripts/pull/1206) Thanks to KohakuBlueleaf! See [DreamBooth method specific options](./docs/config_README-en.md#dreambooth-specific-options) for details.

#### Image tagging

- The support for v3 repositories is added to `tag_image_by_wd14_tagger.py` (`--onnx` option only). PR [#1192](https://github.com/kohya-ss/sd-scripts/pull/1192) Thanks to sdbds!
  - Onnx may need to be updated. Onnx is not installed by default, so please install or update it with `pip install onnx==1.15.0 onnxruntime-gpu==1.17.1` etc. Please also check the comments in `requirements.txt`.
- The model is now saved in the subdirectory as `--repo_id` in `tag_image_by_wd14_tagger.py` . This caches multiple repo_id models. Please delete unnecessary files under `--model_dir`.
- Some options are added to `tag_image_by_wd14_tagger.py`.
  - Some are added in PR [#1216](https://github.com/kohya-ss/sd-scripts/pull/1216) Thanks to Disty0!
  - Output rating tags `--use_rating_tags` and `--use_rating_tags_as_last_tag`
  - Output character tags first `--character_tags_first`
  - Expand character tags and series `--character_tag_expand`
  - Specify tags to output first `--always_first_tags`
  - Replace tags `--tag_replacement`
  - See [Tagging documentation](./docs/wd14_tagger_README-en.md) for details.
- Fixed an error when specifying `--beam_search` and a value of 2 or more for `--num_beams` in `make_captions.py`.

#### About Masked loss

The masked loss is supported in each training script. To enable the masked loss, specify the `--masked_loss` option.

The feature is not fully tested, so there may be bugs. If you find any issues, please open an Issue.

ControlNet dataset is used to specify the mask. The mask images should be the RGB images. The pixel value 255 in R channel is treated as the mask (the loss is calculated only for the pixels with the mask), and 0 is treated as the non-mask. The pixel values 0-255 are converted to 0-1 (i.e., the pixel value 128 is treated as the half weight of the loss). See details for the dataset specification in the [LLLite documentation](./docs/train_lllite_README.md#preparing-the-dataset).

#### About Scheduled Huber Loss

Scheduled Huber Loss has been introduced to each training scripts. This is a method to improve robustness against outliers or anomalies (data corruption) in the training data.

With the traditional MSE (L2) loss function, the impact of outliers could be significant, potentially leading to a degradation in the quality of generated images. On the other hand, while the Huber loss function can suppress the influence of outliers, it tends to compromise the reproduction of fine details in images.

To address this, the proposed method employs a clever application of the Huber loss function. By scheduling the use of Huber loss in the early stages of training (when noise is high) and MSE in the later stages, it strikes a balance between outlier robustness and fine detail reproduction.

Experimental results have confirmed that this method achieves higher accuracy on data containing outliers compared to pure Huber loss or MSE. The increase in computational cost is minimal.

The newly added arguments loss_type, huber_schedule, and huber_c allow for the selection of the loss function type (Huber, smooth L1, MSE), scheduling method (exponential, constant, SNR), and Huber's parameter. This enables optimization based on the characteristics of the dataset.

See PR [#1228](https://github.com/kohya-ss/sd-scripts/pull/1228/) for details.

- `loss_type`: Specify the loss function type. Choose `huber` for Huber loss, `smooth_l1` for smooth L1 loss, and `l2` for MSE loss. The default is `l2`, which is the same as before.
- `huber_schedule`: Specify the scheduling method. Choose `exponential`, `constant`, or `snr`. The default is `snr`.
- `huber_c`: Specify the Huber's parameter. The default is `0.1`.

Please read [Releases](https://github.com/kohya-ss/sd-scripts/releases) for recent updates.

#### 主要な変更点

- 依存ライブラリが更新されました。[アップグレード](./README-ja.md#アップグレード) を参照しライブラリを更新してください。
  - 特に `imagesize` が新しく追加されていますので、すぐにライブラリの更新ができない場合は `pip install imagesize==1.4.1` で個別にインストールしてください。
  - `bitsandbytes==0.43.0`、`prodigyopt==1.0`、`lion-pytorch==0.0.6` が requirements.txt に含まれるようになりました。
    - `bitsandbytes` が公式に Windows をサポートしたため複雑な手順が不要になりました。
  - また PyTorch のバージョンを 2.1.2 に更新しました。PyTorch はすぐに更新する必要はありません。更新時は、アップグレードの手順では PyTorch が更新されませんので、torch、torchvision、xformers を手動でインストールしてください。
- wandb へのログ出力が有効の場合、コマンドライン全体が公開されます。そのため、コマンドラインに wandb の API キーや HuggingFace のトークンなどが含まれる場合、設定ファイル（`.toml`）への記載をお勧めします。問題提起していただいた bghira 氏に感謝します。
  - このような場合には学習開始時に警告が表示されます。
  - また絶対パスの指定がある場合、そのパスが公開される可能性がありますので、相対パスを指定するか設定ファイルに記載することをお勧めします。このような場合は INFO ログが表示されます。
  - 詳細は [#1123](https://github.com/kohya-ss/sd-scripts/pull/1123) および PR [#1240](https://github.com/kohya-ss/sd-scripts/pull/1240) をご覧ください。
- Colab での動作時、ログ出力で停止してしまうようです。学習スクリプトに `--console_log_simple` オプションを指定し、rich のロギングを無効してお試しください。
- その他、マスクロス追加、Scheduled Huber Loss 追加、DeepSpeed 対応、データセット設定の改善、画像タグ付けの改善などがあります。詳細は以下をご覧ください。

#### 学習スクリプト

- `train_network.py` および `sdxl_train_network.py` で、学習したモデルのメタデータに一部のデータセット設定が記録されるよう修正しました（`caption_prefix`、`caption_suffix`、`keep_tokens_separator`、`secondary_separator`、`enable_wildcard`）。
- `train_network.py` および `sdxl_train_network.py` で、state に U-Net および Text Encoder が含まれる不具合を修正しました。state の保存、読み込みが高速化され、ファイルサイズも小さくなり、また読み込み時のメモリ使用量も削減されます。
- DeepSpeed がサポートされました。PR [#1101](https://github.com/kohya-ss/sd-scripts/pull/1101) 、[#1139](https://github.com/kohya-ss/sd-scripts/pull/1139) BootsofLagrangian 氏に感謝します。詳細は PR [#1101](https://github.com/kohya-ss/sd-scripts/pull/1101) をご覧ください。
- 各学習スクリプトでマスクロスをサポートしました。PR [#1207](https://github.com/kohya-ss/sd-scripts/pull/1207) 詳細は [マスクロスについて](#マスクロスについて) をご覧ください。
- 各学習スクリプトに Scheduled Huber Loss を追加しました。PR [#1228](https://github.com/kohya-ss/sd-scripts/pull/1228/) ご提案いただいた kabachuha 氏、および議論を深めてくださった cheald 氏、drhead 氏を始めとする諸氏に感謝します。詳細は当該 PR および [Scheduled Huber Loss について](#scheduled-huber-loss-について) をご覧ください。
- 各学習スクリプトに、noise offset、ip noise gammaを、それぞれ 0~指定した値の範囲で変動させるオプション `--noise_offset_random_strength` および `--ip_noise_gamma_random_strength` が追加されました。 PR [#1177](https://github.com/kohya-ss/sd-scripts/pull/1177) KohakuBlueleaf 氏に感謝します。
- 各学習スクリプトに、学習終了時に state を保存する `--save_state_on_train_end` オプションが追加されました。 PR [#1168](https://github.com/kohya-ss/sd-scripts/pull/1168) gesen2egee 氏に感謝します。
- 各学習スクリプトで `--sample_every_n_epochs` および `--sample_every_n_steps` オプションに `0` 以下の数値を指定した時、警告を表示するとともにそれらを無視するよう変更しました。問題提起していただいた S-Del 氏に感謝します。

#### データセット設定

- データセット設定の `.toml` ファイルが UTF-8 encoding で読み込まれるようになりました。PR [#1167](https://github.com/kohya-ss/sd-scripts/pull/1167) Horizon1704 氏に感謝します。
- データセット設定で、正則化画像のサブセットを複数指定した時、最後のサブセットの各種設定がすべてのサブセットの画像に適用される不具合が修正されました。それぞれのサブセットの設定が、それぞれの画像に正しく適用されます。PR [#1205](https://github.com/kohya-ss/sd-scripts/pull/1205) feffy380 氏に感謝します。
- データセットのサブセット設定にいくつかの機能を追加しました。
  - シャッフルの対象とならないタグ分割識別子の指定 `secondary_separator` を追加しました。`secondary_separator=";;;"` のように指定します。`secondary_separator` で区切ることで、その部分はシャッフル、drop 時にまとめて扱われます。
  - `enable_wildcard` を追加しました。`true` にするとワイルドカード記法 `{aaa|bbb|ccc}` が使えます。また複数行キャプションも有効になります。
  - `keep_tokens_separator` をキャプション内に 2 つ使えるようにしました。たとえば `keep_tokens_separator="|||"` と指定したとき、`1girl, hatsune miku, vocaloid ||| stage, mic ||| best quality, rating: general` とキャプションを指定すると、二番目の `|||` で分割された部分はシャッフル、drop されず末尾に残ります。
  - 既存の機能 `caption_prefix` と `caption_suffix` とあわせて使えます。`caption_prefix` と `caption_suffix` は一番最初に処理され、その後、ワイルドカード、`keep_tokens_separator`、シャッフルおよび drop、`secondary_separator` の順に処理されます。
  - 詳細は [データセット設定](./docs/config_README-ja.md) をご覧ください。
- DreamBooth 方式の DataSet で画像情報（サイズ、キャプション）をキャッシュする機能が追加されました。PR [#1178](https://github.com/kohya-ss/sd-scripts/pull/1178)、[#1206](https://github.com/kohya-ss/sd-scripts/pull/1206) KohakuBlueleaf 氏に感謝します。詳細は [データセット設定](./docs/config_README-ja.md#dreambooth-方式専用のオプション) をご覧ください。
- データセット設定の[英語版ドキュメント](./docs/config_README-en.md) が追加されました。PR [#1175](https://github.com/kohya-ss/sd-scripts/pull/1175) darkstorm2150 氏に感謝します。

#### 画像のタグ付け

- `tag_image_by_wd14_tagger.py` で v3 のリポジトリがサポートされました（`--onnx` 指定時のみ有効）。 PR [#1192](https://github.com/kohya-ss/sd-scripts/pull/1192) sdbds 氏に感謝します。
  - Onnx のバージョンアップが必要になるかもしれません。デフォルトでは Onnx はインストールされていませんので、`pip install onnx==1.15.0 onnxruntime-gpu==1.17.1` 等でインストール、アップデートしてください。`requirements.txt` のコメントもあわせてご確認ください。
- `tag_image_by_wd14_tagger.py` で、モデルを`--repo_id` のサブディレクトリに保存するようにしました。これにより複数のモデルファイルがキャッシュされます。`--model_dir` 直下の不要なファイルは削除願います。
- `tag_image_by_wd14_tagger.py` にいくつかのオプションを追加しました。
  - 一部は PR [#1216](https://github.com/kohya-ss/sd-scripts/pull/1216) で追加されました。Disty0 氏に感謝します。
  - レーティングタグを出力する `--use_rating_tags` および `--use_rating_tags_as_last_tag`
  - キャラクタタグを最初に出力する `--character_tags_first`
  - キャラクタタグとシリーズを展開する `--character_tag_expand`
  - 常に最初に出力するタグを指定する `--always_first_tags`
  - タグを置換する `--tag_replacement`
  - 詳細は [タグ付けに関するドキュメント](./docs/wd14_tagger_README-ja.md) をご覧ください。
- `make_captions.py` で `--beam_search` を指定し `--num_beams` に2以上の値を指定した時のエラーを修正しました。

#### マスクロスについて

各学習スクリプトでマスクロスをサポートしました。マスクロスを有効にするには `--masked_loss` オプションを指定してください。

機能は完全にテストされていないため、不具合があるかもしれません。その場合は Issue を立てていただけると助かります。

マスクの指定には ControlNet データセットを使用します。マスク画像は RGB 画像である必要があります。R チャンネルのピクセル値 255 がロス計算対象、0 がロス計算対象外になります。0-255 の値は、0-1 の範囲に変換されます（つまりピクセル値 128 の部分はロスの重みが半分になります）。データセットの詳細は [LLLite ドキュメント](./docs/train_lllite_README-ja.md#データセットの準備) をご覧ください。

#### Scheduled Huber Loss について

各学習スクリプトに、学習データ中の異常値や外れ値（data corruption）への耐性を高めるための手法、Scheduled Huber Lossが導入されました。

従来のMSE（L2）損失関数では、異常値の影響を大きく受けてしまい、生成画像の品質低下を招く恐れがありました。一方、Huber損失関数は異常値の影響を抑えられますが、画像の細部再現性が損なわれがちでした。

この手法ではHuber損失関数の適用を工夫し、学習の初期段階（ノイズが大きい場合）ではHuber損失を、後期段階ではMSEを用いるようスケジューリングすることで、異常値耐性と細部再現性のバランスを取ります。

実験の結果では、この手法が純粋なHuber損失やMSEと比べ、異常値を含むデータでより高い精度を達成することが確認されています。また計算コストの増加はわずかです。

具体的には、新たに追加された引数loss_type、huber_schedule、huber_cで、損失関数の種類（Huber, smooth L1, MSE）とスケジューリング方法（exponential, constant, SNR）を選択できます。これによりデータセットに応じた最適化が可能になります。

詳細は PR [#1228](https://github.com/kohya-ss/sd-scripts/pull/1228/) をご覧ください。

- `loss_type` : 損失関数の種類を指定します。`huber` で Huber損失、`smooth_l1` で smooth L1 損失、`l2` で MSE 損失を選択します。デフォルトは `l2` で、従来と同様です。
- `huber_schedule` : スケジューリング方法を指定します。`exponential` で指数関数的、`constant` で一定、`snr` で信号対雑音比に基づくスケジューリングを選択します。デフォルトは `snr` です。
- `huber_c` : Huber損失のパラメータを指定します。デフォルトは `0.1` です。

PR 内でいくつかの比較が共有されています。この機能を試す場合、最初は `--loss_type smooth_l1 --huber_schedule snr --huber_c 0.1` などで試してみるとよいかもしれません。

最近の更新情報は [Release](https://github.com/kohya-ss/sd-scripts/releases) をご覧ください。

## Additional Information

### Naming of LoRA

The LoRA supported by `train_network.py` has been named to avoid confusion. The documentation has been updated. The following are the names of LoRA types in this repository.

1. __LoRA-LierLa__ : (LoRA for __Li__ n __e__ a __r__  __La__ yers)

    LoRA for Linear layers and Conv2d layers with 1x1 kernel

2. __LoRA-C3Lier__ : (LoRA for __C__ olutional layers with __3__ x3 Kernel and  __Li__ n __e__ a __r__ layers)

    In addition to 1., LoRA for Conv2d layers with 3x3 kernel 
    
LoRA-LierLa is the default LoRA type for `train_network.py` (without `conv_dim` network arg). 
<!-- 
LoRA-LierLa can be used with [our extension](https://github.com/kohya-ss/sd-webui-additional-networks) for AUTOMATIC1111's Web UI, or with the built-in LoRA feature of the Web UI.

To use LoRA-C3Lier with Web UI, please use our extension. 
-->

### Sample image generation during training
  A prompt file might look like this, for example

```
# prompt 1
masterpiece, best quality, (1girl), in white shirts, upper body, looking at viewer, simple background --n low quality, worst quality, bad anatomy,bad composition, poor, low effort --w 768 --h 768 --d 1 --l 7.5 --s 28

# prompt 2
masterpiece, best quality, 1boy, in business suit, standing at street, looking back --n (low quality, worst quality), bad anatomy,bad composition, poor, low effort --w 576 --h 832 --d 2 --l 5.5 --s 40
```

  Lines beginning with `#` are comments. You can specify options for the generated image with options like `--n` after the prompt. The following can be used.

  * `--n` Negative prompt up to the next option.
  * `--w` Specifies the width of the generated image.
  * `--h` Specifies the height of the generated image.
  * `--d` Specifies the seed of the generated image.
  * `--l` Specifies the CFG scale of the generated image.
  * `--s` Specifies the number of steps in the generation.

  The prompt weighting such as `( )` and `[ ]` are working.
