# SDXL LoRA学習の機能別解説

SDXL LoRAの独自機能を使った学習で、どの処理が重みを変え、どの数値を観測しているかを説明します。実際に起動する設定は[学習設定の使用例](maruo_features_ja.md)、引数名・既定値・選択肢は[独自CLIリファレンス](maruo_cli_ja.md)から引けます。

|知りたいこと|読む章|
|---|---|
|どの学習で使えるか。1試行はどう進むか|[対象と処理の順序](#scope)、[旧版との比較](#noise-order)|
|学習する層、学習率、計算精度を変える|[TE1・TE2](#encoders)、[SDXL UNet](#unet)|
|重みを更新する、見送る、epoch末に候補を採用する|[optimizer](#optimizer)、[Guardian](#guardian)、[平均とpromote](#averaging)|
|LoRAの出力を量子化する|[固定倍率・bits](#dq)、[自動倍率](#dq-auto)、[Triton](#triton)|
|何が起きたか記録とファイルで確かめる|[8種類のCSV](#logging)、[run・設定・重み](#run-output)、[実行中の操作](#control)|

<a id="scope"></a>

## 対象と1試行の順序

学習挙動を変える独自機能は通常のAccelerateで使用します。DeepSpeedはbackward内で更新するため、CLI・TOMLやAccelerateの起動設定でDeepSpeedを有効にした場合、独自学習との併用は開始時にエラーになります。`--opportunity_log` も DeepSpeed と併用できません。独自学習とこのログが無効の場合は本家の DeepSpeed 経路を使用できます。公開されている独自学習引数は、CLI・TOMLのどちらで指定しても、実効のネットワークモジュールが `networks.lora` であることが必要です。

学習の入口は `sdxl_train_network.py --network_module networks.lora` です。独自機能で学習の挙動を変える構成は、1プロセス、勾配蓄積1、datasetのbatch size 1・実効 `network_multiplier=1.0` で、新しいrunとして開始します。datasetで同じ画像を何回学習するかは `num_repeats` で設定できます。TE出力のキャッシュ、inpainting学習、subsetの `diff_output_preservation`、optimizer途中状態からの `--resume` は、この構成の対象外です。常用例の `--cache_latents` は使用できます。本家の学習にrankやgroup lossなどの観測だけを加えた場合は、本家の `--resume` で再開でき、再開後の観測は新しいrunに記録します。既存LoRAを `--network_weights` で読み込む操作は、その重みを初期値とする新規学習です。

1. **forward前**に、完了済みの試行数から、その試行で使うDQのbits、開始条件、統計を取る部位を決めます。
2. **forward・backward**でTEとUNetを通し、対象のLoRA出力にDQを適用します。lossを計算し、勾配を作ります。promote用の入力を収集中なら、ここで実バッチを控えます。
3. **更新前**にGuardianが勾配を判定します。通過すれば通常の勾配クリップ・optimizer・LR schedulerの処理に進み、棄却すれば更新を見送ります。どちらも次の試行のために勾配をクリアします。
4. **試行末**に進捗を1つ進めます。対象の試行ではgroup loss、DQ統計・倍率の判断、rankを記録します。自動倍率の決定は以後のforwardに反映されます。この境界で定期サンプル・保存・外部操作も処理します。

画面の `steps` は同期試行の数です。Guardianが見送った回も進むため、たとえば「100試行ごと」の観測時点と、「optimizerが100回更新された時点」は別々に数えます。

<a id="noise-order"></a>

### 旧版との比較用にノイズ生成を先にする

**通常の学習では `--noise_before_text_encoder` を省略してください。** 旧版の独自forkでは、学習時の処理順を変え、テキストエンコーダー（TE）を呼ぶ前にノイズを生成していました。移植後の既定の順序と比較するときだけ、学習コマンドにこのフラグを追加します。

| 学習時の設定 | latentを用意した後の処理順 |
| --- | --- |
| 省略（既定） | TE → ノイズ生成・timestep抽選 → UNet |
| `--noise_before_text_encoder` | ノイズ生成・timestep抽選 → TE → UNet |

TE側のLoRAでdropoutや確率的な量子化を使うと、同じseedでも呼び出す順によって各処理に渡る乱数が変わり得ます。このフラグで合わせるのは上の順序だけです。画像の読み込み順は変えません。旧版と同じ重みの再現や画質の向上は保証しません。

対象は `sdxl_train_network.py` の `networks.lora` で、[DQ](#dq)の `--dq_delta_bits` または `--dq_delta_bits_sched` を指定した学習です。量子化開始を遅らせても、順序は最初の学習バッチから変わります。各バッチで一度だけ生成したノイズとtimestepをそのまま使います。検証バッチや画像生成の処理順は変わりません。

学習TOMLでは `noise_before_text_encoder = true` に相当します。実効値は `training_settings.json` の `resolved.options.noise_before_text_encoder` で確認できます。ONのときは通常のモデルメタデータにも `ss_noise_before_text_encoder=True` を記録します。`--no_metadata` の場合はこの項目を保存しません。

<a id="encoders"></a>

## TE1・TE2の対象層と学習率

`--te_mlp_fc_only` はSDXLの2本のテキストエンコーダーについて、各Transformerブロックの `mlp.fc1` と `mlp.fc2` にLoRAを付けます。先頭から末尾ブロックまでを対象とし、TE内のself-attentionや最終projectionは含みません。TE1が12ブロック・TE2が32ブロックのモデルでは、対象はそれぞれ24層・64層です。UNet側の対象層はこの指定とは独立です。

各TEの基準LRは、`--learning_rate` → 共通の `--text_encoder_lr` → 該当する `--text_encoder_lr1` または `--text_encoder_lr2` の順に決まります。たとえば共通 `2e-4`、TE1 `3e-4`、TE2省略なら、TE1は `3e-4`、TE2は `2e-4` です。本家の `--text_encoder_lr` に2値を与えた場合はそれが各TEの指定になるため、同じTEに異なる個別値を重ねると開始時にエラーになります。

LRが0のグループはoptimizerの更新から外れます。すでに取り付けたTEのLoRAはforwardに残るので、`--dq_delta_scope both` ならその出力も量子化の対象です。run内の `training_settings.json` の `resolved.text_encoder_lrs` で基準LR、`resolved.optimizer_groups_at_start` で実際に作られたグループを確かめられます。

<a id="unet"></a>

## SDXL UNetの精度とtimestep埋め込み

|機能|変わる演算|適用範囲|
|---|---|---|
|fp16での正規化 `--fp16_safe_norms_mode strict`|入力がfp16のとき、ResNet・出力部のGroupNorm、空間TransformerのGroupNorm、TransformerブロックのLayerNormをfp32で計算し、演算直後に元のfp16へ戻します。通常attentionのsoftmaxもfp32で計算してスコアのdtypeへ戻します。|SDXL UNet内の対象演算のみ。SDPAやxformersを使うattention本体は選んだバックエンドで実行します。bf16入力にはstrictのfp16専用分岐は掛かりません。|
|周波数シフト `--downscale_freq_shift`|拡散ノイズのtimestepをsin/cosで埋め込むときの周波数シフトを0から1にします。|UNetの拡散timestep埋め込みのみ。SDXLが別に使う元画像サイズ・crop位置・目標サイズの埋め込みは本家の計算を使います。|

どちらの指定も今回のrunの `training_settings.json` の `resolved.sdxl_unet` に記録されます。TEの学習対象やoptimizerの状態精度は、それぞれ専用の設定で決まります。

<a id="optimizer"></a>

## LoRAを更新するoptimizer

`AdamW8bitFast` はbitsandbytesのAdamW8bitの更新と状態形式を使います。対応する単一CUDAデバイスでは、小さいLoRAテンソルを1つ更新するたびにCPUが待つ処理をまとめ、optimizerの1ステップ末に同期します。上限と専用ログが無効であれば、条件に合わないケースではbitsandbytes標準の更新経路を使います。コンソールに選択した経路が表示されます。

`AdamWBnb` も同じ同期の仕組みを使いますが、8bit状態へ切り替えるテンソルサイズの閾値を高く固定します。通常のLoRAでは32bitのoptimizer状態を使う選択肢です。両者ともoptimizer内部の選択であり、学習中のLoRA出力のbitsは[別途DQ](#dq)で選びます。たとえば `AdamW8bitFast` はDQを無効にした学習でも使えます。

<a id="adam-update-bound"></a>

### AdamW8bitFast の TE 更新上限

SDXL LoRA のテキストエンコーダー（TE1・TE2）で、一度の更新で極端に大きく動く重みを成分ごとに抑えます。通常の学習コマンドに以下を加えます。

```text
--optimizer_type AdamW8bitFast --adam_update_bound te
```

| AdamW8bitFast に追加する引数 | 重みの処理 | 上限ログ |
|---|---|---|
| なし、または `--adam_update_bound off` | 従来どおり | なし |
| `--adam_update_bound_log` | 従来どおり | `observe`。仮に補正した場合の差を含む |
| `--adam_update_bound te` | TE の超過分を抑える | なし |
| `--adam_update_bound te --adam_update_bound_log` | 同じ補正 | `te`。補正前の超過と補正量 |

**なぜ TE だけか。** 勾配の向きを記憶する一次モーメント `m` と、勾配の二乗を記憶する二次モーメント `v` は、8bit で別々に丸められます。TE の LoRA では、同じブロックに大きな値があると、一部の成分で `m` が残っているのに `v` がゼロになり、次の更新の分母が小さくなる例を確認しました。このとき、丸めのない Adam では生じない大きさの更新が起こり得ます。

U-Net にも同じ仕組みで超過が生じ得ます。U-Net 全体へ補正を広げたときの学習への影響と処理負荷は十分に検証できていません。そこで、過大な更新と補正の作用を確認した TE に適用範囲を絞っています。補正後の TE は次の学習に使われるので、その後の U-Net の勾配や仕上がりは変わり得ます。

#### 上限の計算と処理順

固定した `β₁, β₂`、ゼロ初期状態で、同じ勾配列を丸めずに記憶すると仮定します。各テンソルの実際の Adam 更新回数を `t` とし、最新の勾配を `i=0`、最初を `i=t−1` とします。バイアス補正後の一次・二次の係数は次の通りです。

```text
aᵢ = (1 − β₁) β₁ⁱ / (1 − β₁ᵗ)
bᵢ = (1 − β₂) β₂ⁱ / (1 − β₂ᵗ)
R  = √Σᵢ(aᵢ² / bᵢ)
```

Cauchy–Schwarz の不等式より `|Σᵢ aᵢ gᵢ| ≤ R √Σᵢ(bᵢ gᵢ²)` です。従って Adam の適応更新の倍率は最大でも `R` です。学習率を `η`、weight decay を `λ` とし、bitsandbytes の blockwise AdamW が適応更新の後に掛ける係数を `d = 1 − ηλ` とします。

1. Guardian や AMP が更新を見送った回は補正しません。更新する場合は対象の重み `w` を控え、bitsandbytes の更新処理を実行します。
2. 更新後の重みと `d × w` の差を成分ごとに調べます。有限な差の絶対値が `η × d × R` を FP32 の丸めの余裕を超えて上回った場合だけ、符号を保って上限まで戻します。
3. 勾配と Adam の状態は書き換えません。学習率ゼロの回は Adam の回数だけ進み、上限の集計対象から外れます。

Guardian は勾配を見て更新全体を見送ります。この機能は実行された更新のうち、TE の超過成分だけを扱います。LoRA の出力差分を量子化する DQ とは独立しており、bitsandbytes 本体の改変も不要です。NaN・Inf の修復や、同じ方向への累積移動の制限は行いません。画質向上や学習結果の再現を保証する機能ではありません。

#### 適用条件とログの見方

- `sdxl_train_network.py` と `networks.lora`、単一 CUDA デバイス・1プロセス・勾配蓄積1の新規学習で使います。上限と専用ログはどちらも `AdamW8bitFast` 専用です。`AdamW8bit` や `AdamWBnb`、`--resume` とは併用できません。高速経路を利用できない場合はエラーになります。
- TE の学習対象のうち、パラメータが FP32 で、一次・二次モーメントがブロック単位の8bitのものが対象です。`--mixed_precision fp16` に対応し、`--full_fp16` と `--full_bf16` は対象外です。`skip_zeros=False`、固定の β を使ってください。学習率のウォームアップや減衰は可能です。
- 開始時に TE 別の対象数を表示します。`min_8bit_size` 未満などの FP32 状態のテンソルや凍結対象は除き、対象ゼロなら停止します。学習中に対象の更新が一度もなければ、その旨を終了時に表示します。補正を使った通常の保存メタデータには `ss_adam_update_bound=te` が入ります。
- `adam_bound.csv` は同じ TE・更新回数・上限条件のグループごとに1行です。`attempt_step` は試行番号、`optimizer_calls_after` は optimizer の呼出回数、`tensor_step` はそのテンソルの Adam 更新回数です。学習率が正の対象更新だけを記録します。
- `over_count` は補正前に超過した要素数です。割合は全行の `over_count` の合計を `numel` の合計で割ります。`max_ratio` は上限に対する最大倍率、`max_streak` と `max_same_direction` は同じ成分での最長連続回数と同方向の最長連続回数です。
- `prior_m_only_codes` は超過成分のうち直前の `m` のコードが非ゼロで `v` のコードがゼロだった数です。`correction_l2` は補正による変化の大きさです。ログを有効にすると統計計算と GPU からの転送が増えます。

<a id="guardian"></a>

## Guardianによる勾配更新のスキップ

Guardianはbackward直後、AMPのunscaleと勾配クリップより前の勾配ノルムを見ます。初期閾値は200,000、履歴が200件たまると現在の観測を含む窓の「平均＋2.5×標準偏差」で判定します。常用の `stable_no_threshoff` は有限値で窓を作り、閾値の上限を200,000とします。`stable` は非有限値も窓に含めるため、影響が後続の閾値にも及び得ます。`gamble` は有限値で窓を作り、動的閾値に上限を置かず、非有限の勾配ノルムは直ちに棄却します。

棄却でも `gradient.csv` にその回のノルム、閾値、loss、AMPスケールが残り、進捗の `skipped` が増えます。DQ統計と自動倍率の更新、rank観測、group lossのEMAはその回を見送ります。たとえば100試行目が棄却なら、100試行目のrank行は書かれず、通常の次の候補は200試行目です。`skipped` はGuardianだけの累計です。AMP側による見送りもあるため、実更新回数を `steps − skipped` で決めることはできません。

<a id="averaging"></a>

## epoch末の平均とpromote採点

`--avg_cp` を使うと、開始割合 `--avg_begin` に達した各epoch末に、LoRAの重みをCPUのfp32で窓に保管します。`uniform` は窓全体の単純平均、`ema` は窓の中の新しいepochを重くする平均です。40 epoch・開始割合0.6・窓4なら24 epoch目から窓に入り、27 epoch目に最初の平均候補ができます。

|モード|窓が揃った後の処理|
|---|---|
|`live`|平均した重みを採用し、次の学習に使います。|
|`promote`|同じ採点用バッチ集合（bank）で現在の重みと平均候補を比べます。候補の平均lossが所定の改善幅を超えて下がり、指定の連勝回数に達すると採用します。|

bankには訓練中に得たノイズ付き潜在、目標、timestep、トークンなどを保存し、クラスや画像の偏りを抑えて固定します。収集はGuardian判定前です。採点時にはTE1・TE2で各候補のテキスト条件を再計算します。2候補は同じTorch乱数状態から採点し、終わったら学習用の乱数位置に戻します。採点にはoptimizer更新、DQの統計収集・倍率更新、rank・group loss観測を含めません。bankの判定値は、この固定入力での学習lossの比較です。画像の仕上がりは、保存した重みで生成して確認します。[画像比較の手順](maruo_tools_ja.md#compare)

平均採用時、既定のresetは存在する `exp_avg`、`exp_avg_sq`、`exp_avg_max` をゼロにします。既存のstepとbitsandbytesの `state1`・`state2` は保持します。`optimizer_reset_applied=true` はこの処理を通った記録です。常用例の `--no-avg_reset_stats` ではreset自体を省きます。採用・保留の理由を調べる際は `promote.csv` の `row_type=decision` を選び、`status`、2つのproxy loss、`win_streak`、`promote_applied` を順に見ます。`window_epoch` 行は候補に入ったepochの内訳です。

<a id="dq"></a>

## DQで量子化する値、開始時期、固定倍率

DQは学習forwardでLoRAが元の層に加える**出力差分（delta）**に作用します。LoRAのdown・dropout・upを通し、倍率とscaleを掛けた後に差分を量子化し、元の層の出力へ足します。保存するLoRA重みは通常の保存形式・精度のままです。

1. チャンネル別RMSから、指定した `range_mul` に応じて表現できる幅と刻みを決めます。8bitなら対称な整数段階は−127から127です。
2. 各値を隣の2段階のどちらかへ確率的に丸め、範囲の外は端にクリップします。backwardでは量子化前の差分へ勾配を通します。
3. 倍率を大きくすると表現範囲が広がり、同じbitsで刻みも大きくなります。`dq.csv` の `clip_rate_raw` と `quant_error_rms_raw` を一緒に見ると、端に達した割合と丸めを含む誤差の両方を確認できます。

量子化は固定bits、または進捗に応じたbitsスケジュールで有効にします。最低は2bitです。`--dq_delta_begin_after_lr_warmup` は、正のLR warmup指定から**予定の試行数**で開始点を決め、`--dq_delta_begin` より優先します。2,000試行で `--lr_warmup_steps 0.05` なら、100試行を終えた直後の101試行目からです。Guardian棄却で実際のLR更新が遅れても、開始位置は同じです。

固定倍率の例では基本倍率2.70、UNetのattn2と両TEは3.75です。TE1・TE2の個別倍率を指定した側は、TE共通倍率より優先します。場所別上書きは固定bits専用で、bitsスケジュールや自動倍率との組合せは開始前に検査されます。`training_settings.json` の `resolved.dq.mul` には設定、対象名、割り当て結果を照合する指紋が残ります。

<a id="dq-auto"></a>

## DQ自動倍率で何を判定するか

|対象を決める引数|自動倍率の設定例での動作|
|---|---|
|`--dq_delta_scope both`|UNetとTE1・TE2のLoRA出力を量子化します。|
|`--dq_delta_log_scope` を省略|量子化scopeを引き継ぎ、ログの観測時点でUNetとTEの集計を別行に記録します。|
|`--dq_delta_auto_scope` を省略|UNetも学習するこの構成ではUNetの観測で自動倍率を判断します。決定した共通倍率は、両TEを含む量子化対象で使います。|

自動倍率の例では `clip_rate_high` の目標帯（0.3〜0.5%）を使い、目標帯から初期倍率を求めます。既定では50試行ごとに観測し、該当する試行のforwardで集めたclip率のEMAを見ます。`--dq_delta_auto_use_raw` もあれば、EMAとその回の生のclip率が同じ側に外れた場合に倍率を調整します。上側に外れれば倍率を上げて範囲を広げ、下側なら下げます。判断後の値は次のforwardから使います。

開始直後はauto自身のwarmupで観測を蓄えます。これはLR warmupとは別に進み、有効な測定でEMAが帯内に3回続けば早期に終了します。`dq_auto.csv` の `event_type=init` と `check`、`warmup_active`、`auto_reason`、`common_mul_before`／`common_mul_after` で、「未判定」「観測して維持」「倍率変更」を区別できます。初期倍率そのものは `resolved.dq.auto.init.mul` に記録します。`clip_rate_low_auto` は低帯で開始し、所定の進捗区間で量子化誤差の条件が続いた場合に一度だけ中帯へ移行できる方式です。

<a id="triton"></a>

## DQのTriton経路

`--dq_delta_use_triton` は、対応するCUDAテンソルのRMS・確率丸めにTritonカーネルを使います。`--dq_delta_triton_stats` を併用すると、詳細な統計を取る回には丸めと集計の融合も試します。形状・dtype・メモリ配置などに応じて、融合、通常のTriton丸め、PyTorch参照実装へ段階的に切り替えます。経路を切り替えても、そのforwardで用意した丸め乱数を再利用します。

Triton指定があるだけで、すべての層が融合カーネルを通ったとは判定できません。`training_settings.json` で指定を、`dq.csv` と `dq_auto.csv` で学習中に観測した値を確認します。計算経路の性能を比較するときはbits・scope・観測間隔を揃えます。

<a id="logging"></a>

## 8種類のCSVの読み分け

各CSVは機能を有効にしたrunに作られます。欠けた観測や空欄を数値0として補わず、`run.json` の記録状態と併せて読みます。

|ファイル|1行が表すもの|最初に見る値|
|---|---|---|
|`gradient.csv`|Guardianが判定する前に求めた勾配ノルムと、その回のしきい値・loss。棄却回も記録|epoch内の `batch_index`、`grad_norm`、`threshold`、`grad_scale`|
|`dq.csv`|指定間隔の同期試行で集めたdelta統計。両側を記録する場合は部位ごとに1行|同じ `attempt_step` の `scope`、`bits`、clip率と誤差|
|`dq_auto.csv`|自動倍率の初期化または判定1回|観測scope、倍率の前後、warmup、判定理由|
|`rank.csv`|100同期試行ごと、Guardianを通過した回のUNet LoRA 1モジュール|有効rank／設定rankの `rank_sat`、最も強い成分のエネルギー割合 `rank_top1`、総エネルギー `rank_energy`|
|`adam_bound.csv`|TE の更新条件ごとの延べ要素数と超過数|[適用範囲・連続超過の見方](#adam-update-bound)|
|`opportunity.csv`|画像ごとの試行・timestep・学習率・更新結果|[画像IDと学習機会の見方](#opportunity)|
|`group_loss.csv`|勾配を同期した回の最後のバッチのloss。Guardianが棄却した回とlossが非有限の回は省く|groupとsubset、`timestep`、`bucket_reso`、loss、groupごとのEMAと観測数|
|`promote.csv`|1 epochの候補判断または平均窓の内訳|採点・採用の件数を数えるときは `decision` 行を使用|

group lossは `--group_loss_log` を指定し、dataset TOMLの `[[datasets.subsets]]` に `group = "standing"` のように名前を付けます。勾配蓄積が1なら各バッチが記録対象です。蓄積が2なら、2バッチごとに最後の1バッチのgroupとlossを記録します。グループごとの観測数とEMA（直前の値の重みは0.98）は、記録した行だけで更新し、同名のgroupを持つsubset間で共有します。`group` は `[general]` → `[[datasets]]` → `[[datasets.subsets]]` の順で内側の指定を優先します。継承元にも指定がない場合、または内側で空白名を指定した場合は `__ungrouped__` にまとまります。rankのTE1・TE2 LR列は実optimizerグループから得た学習率で、rank観測自体の対象はUNetです。run間で推移を並べるときの手順は[診断レポート](maruo_tools_ja.md#report)と[診断比較](maruo_tools_ja.md#viewer)にあります。

<a id="opportunity"></a>

### 画像ごとの学習機会を記録する

`--opportunity_log` を追加すると、`opportunity.csv` に学習ループが実際に処理した画像を1提示につき1行記録します。データローダーの先読みは数えません。画像順も timestep の抽選も変更しません。上限補正や optimizer の種類には依存しません。SDXL の `networks.lora`、1プロセス、dataset の batch size 1、勾配蓄積1、DeepSpeed 無効で使います。

- `dataset_index` と `subset_index` で所属を、`image_index` で dataset 内の画像キー昇順の番号（1始まり）を識別します。`image_id` は画像キーの SHA-256 の先頭16桁に `I` を付けた値です。この CSV に元の画像パスやキャプションは出ません。キーの変更で ID は変わります。ハッシュは完全な匿名化を保証しません。
- `timestep` は学習に使った拡散時刻です。過去の CSV と列を合わせるため `sampled_timestep` と `biased_timestep` にも同じ値を記録します。`attempt_step` は見送りも含む試行番号です。
- `outcome` が `guardian_skip` は Guardian の見送り、`amp_skip` は混合精度での見送り、`optimizer_step` は optimizer を呼び出した回です。`optimizer_calls_after` はこの実行での累積呼出回数です。
- 画像ごとに `outcome=optimizer_step` かつ `lr_nonzero=true` を数えると、少なくとも1グループの学習率がゼロでなかった更新機会が分かります。部位ごとの学習率は `unet_lr_min`・`unet_lr_max` と同様に TE1・TE2 でも記録します。全ての部位が更新されたことや、その画像の学習効果の強さまでは分かりません。
- 更新結果を確認できない場合は `unknown` とし、以降の累積呼出回数を空欄にします。旧形式の21列・22列も読み取れます。足りない timestep 列は直前の段階の値で補います。

<a id="run-output"></a>

## runの識別、設定、どの重みを選ぶか

学習1回ごとに `<output_dir>/YYYYMMDD-HHMMSS_<output_name>/` ができます。同名・同秒なら連番が付きます。`run.json` のUUIDで学習回を識別し、`training_settings.json` の `requested` で指定内容、`resolved` で実際の設定を確認できます。台帳を作る前でも、このrun単独で設定と結果を読めます。

|選ぶ重み|使いどころ|
|---|---|
|step、epoch|途中の特定時点を比較する。定期epoch保存は、そのepochの平均・promote決定前。40 epoch・毎epoch保存の例では1〜39のepochファイルが該当します。|
|final|通常終了後に使う標準のLoRA。最終epochの平均・promoteの判断を反映した重みです。|
|final_raw|平均を有効にして `--avg_save_final_raw` を指定した場合の、最終epoch判定直前の重み。それまでのepochで採用した平均の影響は含まれます。|

重みの役割・epoch・試行・保存状態は `run.json` に記録されます。`--report_after_training` を指定すれば、正常終了してログが確定した後にこのrunの `diagnostic_report/` に診断を生成します。新runから評価を積み上げる方法は[研究台帳](maruo_tools_ja.md#ledger)を参照してください。

<a id="control"></a>

## 実行中の観測・サンプル・保存・停止

初期化が終わると「学習開始前の初期化時間」を表示し、進捗バーは実際の学習に入る境界から計時します。Guardian使用時の `skipped` とあわせて、起動時の待ち時間と学習中の進み方を読み分けられます。

`--run_control` を有効にすると、本家の操作CLIからサンプル画像生成・重み保存・一時停止・再開・停止を要求できます。実行中のコマンドは同期試行の境界で処理します。定期・手動サンプル画像は共有の `<output_dir>/sample/` に置き、ファイル名にrunの識別子を含めます。サンプル生成には解像度や生成条件に応じた時間と追加のVRAMが必要です。[本家のRun Control操作](run_control.md)

一時停止からの再開は、同じ学習プロセスを続行する操作です。stopで終了すると、その操作で要求したstep重み・stateを保存し、runの状態は `stopped` になります。通常終了のfinal・epoch末判定・終了後レポートはこの経路では作成しません。旧LoRAや保存したstep重みから新しい学習を始めるには `--network_weights` を使います。Guardianの履歴・平均窓・DQの自動倍率などを含む独自学習の途中状態を復元する機能は、現在のサポート範囲外です。
