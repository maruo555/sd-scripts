# SDXL LoRA の更新上限と画像別ログ

3つの引数は既定ですべて無効です。CSV は `--output_dir` 直下に保存します。以前の記録を保護するため、同名の CSV がある場合は開始時に停止します。試行ごとに `--output_name` を変えてください。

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
- `adam_bound+<output_name>.csv` は同じ TE・更新回数・上限条件のグループごとに1行です。`attempt_step` は試行番号、`optimizer_calls_after` は optimizer の呼出回数、`tensor_step` はそのテンソルの Adam 更新回数です。学習率が正の対象更新だけを記録します。
- `over_count` は補正前に超過した要素数です。割合は全行の `over_count` の合計を `numel` の合計で割ります。`max_ratio` は上限に対する最大倍率、`max_streak` と `max_same_direction` は同じ成分での最長連続回数と同方向の最長連続回数です。
- `prior_m_only_codes` は超過成分のうち直前の `m` のコードが非ゼロで `v` のコードがゼロだった数です。`correction_l2` は補正による変化の大きさです。ログを有効にすると統計計算と GPU からの転送が増えます。

<a id="opportunity"></a>

### 画像ごとの学習機会を記録する

`--opportunity_log` を追加すると、`opportunity+<output_name>.csv` に学習ループが実際に処理した画像を1提示につき1行記録します。データローダーの先読みは数えません。画像順も timestep の抽選も変更しません。上限補正や optimizer の種類には依存しません。SDXL の `networks.lora`、1プロセス、dataset の batch size 1、勾配蓄積1、DeepSpeed 無効で使います。

- `dataset_index` と `subset_index` で所属を、`image_index` で dataset 内の画像キー昇順の番号（1始まり）を識別します。`image_id` は画像キーの SHA-256 の先頭16桁に `I` を付けた値です。この CSV に元の画像パスやキャプションは出ません。キーの変更で ID は変わります。ハッシュは完全な匿名化を保証しません。
- `timestep` は学習に使った拡散時刻です。過去の CSV と列を合わせるため `sampled_timestep` と `biased_timestep` にも同じ値を記録します。`attempt_step` は見送りも含む試行番号です。
- `outcome` が `guardian_skip` は Guardian の見送り、`amp_skip` は混合精度での見送り、`optimizer_step` は optimizer を呼び出した回です。`optimizer_calls_after` はこの実行での累積呼出回数です。
- 画像ごとに `outcome=optimizer_step` かつ `lr_nonzero=true` を数えると、少なくとも1グループの学習率がゼロでなかった更新機会が分かります。部位ごとの学習率は `unet_lr_min`・`unet_lr_max` と同様に TE1・TE2 でも記録します。全ての部位が更新されたことや、その画像の学習効果の強さまでは分かりません。
