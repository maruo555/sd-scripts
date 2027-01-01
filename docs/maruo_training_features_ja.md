# SDXL LoRA学習の機能別解説

SDXL LoRAの独自機能を使った学習で、どの処理が重みを変え、どの数値を観測しているかを説明します。実際に起動する設定は[学習設定の使用例](maruo_features_ja.md)、引数名・既定値・選択肢は[独自CLIリファレンス](maruo_cli_ja.md)から引けます。

|知りたいこと|読む章|
|---|---|
|どの学習で使えるか。1試行はどう進むか|[対象と処理の順序](#scope)、[旧版との比較](#noise-order)|
|複数の学習で画像を同じ順に提示する|[提示順専用の乱数](#image-shuffle)|
|U-Netの順伝播・逆伝播とAdam更新を個別に高速化する|[対応条件、bucket、適用回数、DataLoaderの設定](maruo-unet-fast-paths.md)|
|学習する層、学習率、計算精度を変える|[TE1・TE2](#encoders)、[SDXL UNet](#unet)|
|8bitのTE更新幅を補正し、縮小・拡大を確かめる|[プリセット](#adam-te-preset)、[双方向補正](#adam-te-balanced)、[診断](#adam-diagnostics)|
|重みを更新する、見送る、epoch末に候補を採用する|[optimizer](#optimizer)、[Guardian](#guardian)、[平均とpromote](#averaging)|
|LoRAの出力を量子化する|[固定倍率・bits](#dq)、[自動倍率](#dq-auto)、[Triton](#triton)|
|何が起きたか記録とファイルで確かめる|[10種類のCSV](#logging)、[run・設定・重み](#run-output)、[実行中の操作](#control)|

<a id="scope"></a>

## 対象と1試行の順序

学習挙動を変える独自機能は通常のAccelerateで使用します。DeepSpeedはbackward内で更新するため、CLI・TOMLやAccelerateの起動設定でDeepSpeedを有効にした場合、独自学習との併用は開始時にエラーになります。`--opportunity_log` も DeepSpeed と併用できません。独自学習とこのログが無効の場合は本家の DeepSpeed 経路を使用できます。公開されている独自学習引数は、CLI・TOMLのどちらで指定しても、実効のネットワークモジュールが `networks.lora` であることが必要です。

学習の入口は `sdxl_train_network.py --network_module networks.lora` です。独自機能で学習の挙動を変える構成は、1プロセス、勾配蓄積1、datasetのbatch size 1・実効 `network_multiplier=1.0` で、新しいrunとして開始します。datasetで同じ画像を何回学習するかは `num_repeats` で設定できます。TE出力のキャッシュ、inpainting学習、subsetの `diff_output_preservation`、optimizer途中状態からの `--resume` は、この構成の対象外です。常用例の `--cache_latents` は使用できます。本家の学習にrankやgroup lossなどの観測だけを加えた場合は、本家の `--resume` で再開でき、再開後の観測は新しいrunに記録します。既存LoRAを `--network_weights` で読み込む操作は、その重みを初期値とする新規学習です。

1. **forward前**に、完了済みの試行数から、その試行で使うDQのbits、開始条件、統計を取る部位を決めます。
2. **forward・backward**でTEとUNetを通し、対象のLoRA出力にDQを適用します。lossを計算し、勾配を作ります。promote用の入力を収集中なら、ここで実バッチを控えます。
3. **更新前**にGuardianが勾配を判定します。通過すれば通常の勾配クリップ・optimizer・LR schedulerの処理に進み、棄却すれば更新を見送ります。どちらも次の試行のために勾配をクリアします。
4. **試行末**に進捗を1つ進めます。対象の試行ではgroup loss、DQ統計・倍率の判断、rankを記録します。自動倍率の決定は以後のforwardに反映されます。この境界で定期サンプル・保存・外部操作も処理します。

画面の `steps` は同期試行の数です。Guardianが見送った回も進むため、たとえば「100試行ごと」の観測時点と、「optimizerが100回更新された時点」は別々に数えます。

<a id="image-shuffle"></a>

### 画像の提示順をそろえる

optimizerやログ設定を比較するときは、両方の学習に `--seed 39 --image_shuffle_seed 39` を指定します。前者は学習用、後者は訓練画像の提示順専用です。同じ数値でも別々の乱数を使います。提示順だけ変えたいときは後者だけを変更します。0も有効な指定です。

- 省略すると従来どおり、準備中に決まったseedによるbucketのシャッフルとDataLoaderのシャッフルを使います。既存の `--seed` だけの学習を、新しい指定で遡って再現することはできません。
- 指定時は組み込みdatasetのbatch size 1を利用し、サイズ別のbucket内を画像キー順に固定します。繰り返し分も含め、全datasetの参照位置を専用seedとepoch番号から1回ずつ並べ替えます。各workerは最初の画像からそのepochの番号を使います。独自の `--dataset_class` は対象外です。
- 学習画像の登録内容、順序、繰り返し回数、bucket設定、訓練と検証の分割はそろえてください。検証用画像の分割、キャプションのシャッフル、反転、ノイズ、dropoutには別の設定や乱数が関わります。画像の提示順が一致しても学習結果の完全一致は保証されません。
- 指定値は `training_settings.json` の `resolved.options.image_shuffle_seed` と、通常の重みメタデータの `ss_image_shuffle_seed` で確認できます。各epoch末のログ `Image order epoch=… id=…` は学習ループで受け取った画像キー列の照合用IDです。更新を見送った画像も含みます。画像キーが変わるとIDも変わります。各試行の詳細には `--opportunity_log` を併用します。
- 提示順を照合するときは、まず各epochのIDを比べます。一致しても、GuardianやAMPが更新を見送った位置は異なる場合があります。`opportunity.csv` の `attempt_step`、`sample_index`、`worker_epoch`、`timestep`、`outcome` を順に照らし合わせてください。複数のdatasetを連結した場合、`sample_index` は各 `dataset_index` 内の位置です。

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

<a id="adam-te-preset"></a>

### `--adam_te_preset` の補正と適用先

**`balanced_te2` ＝ 両TEの `standard` ＋ TE2だけの[双方向補正](#adam-te-balanced)**

`--adam_te_preset balanced_te2` だけで `standard` の全6項目が有効になります。TE1は従来どおりです。TE2ではさらに、8bitの記録誤差で大きくなりすぎた更新を縮め、小さくなりすぎた更新を補います。

```text
--optimizer_type AdamW8bitFast --adam_te_preset balanced_te2 --report_after_training
```

個別指定で上書きしない場合の補正を、テキストエンコーダー（TE1・TE2）ごとに示します。

| `--adam_te_preset` | TE1の補正 | TE2の補正 | 使い分け |
|---|---|---|---|
| `off`（既定） | なし | なし | プリセットを使わず、必要な項目だけを個別指定 |
| `standard` | `standard` | `standard` | 従来の補正。比較の基準 |
| **`balanced_te2`（推奨）** | `standard` | **`standard` ＋ 双方向補正** | TE2だけに追加 |
| `balanced_both` | `standard` ＋ 双方向補正 | `standard` ＋ 双方向補正 | 両TEに追加して比較 |
| `balanced_te1` | `standard` ＋ 双方向補正 | `standard` | TE1だけに追加して比較 |

#### `standard` の内訳

`standard` と3種類の `balanced` は、**更新上限・継続補助・占有率制限**と2種類のログを共通で有効にします。占有率制限は最初の16更新を記録した後、TEごとに判定します。

| 項目 | 適用先 | 設定 | 処理 |
|---|---|---|---|
| [更新上限](#adam-update-bound) | TE1・TE2 | `--adam_update_bound te` | 重みの移動量を要素ごとの上限に収める |
| [継続補助](#adam-variance-support) | TE1・TE2 | `--adam_variance_support te` | 8bitの二次履歴が消えた成分をFP32の控えで補う |
| [占有率制限](#adam-share-limit) | TE1 | `--adam_te1_share_limit 0.98` | 今回の勾配の占有率を最大98%に制限する |
| [占有率制限](#adam-share-limit) | TE2 | `--adam_te2_share_limit 0.93` | 今回の勾配の占有率を最大93%に制限する |
| [Adamの診断ログ](#adam-diagnostics) | TE1・TE2 | `--adam_update_bound_log` | 従来の補正を記録し、双方向補正を使う場合はその対象分も記録する |
| [画像別ログ](#opportunity) | 各画像 | `--opportunity_log` | timestepと更新の採否を記録する |

`off` 以外のプリセットには、両TEに学習可能な8bit状態が必要です。1プロセス、1画像、勾配蓄積1で使います。

- 既定の `--adam_te_preset off` は個別指定だけを使います。プリセットと併用した個別指定は、引数の並びにかかわらず優先されます。学習設定TOMLでも個別の値を優先します。
- 例として `--adam_te_preset standard --adam_te2_share_limit 0.97 --no-opportunity_log` はTE2の上限を97%に変更し、画像別ログを省きます。双方向補正を含むAdamのログを省くには `--no-adam_update_bound_log` を追加します。
- `standard` では `--adam_variance_support off` で継続補助を解除できます。双方向補正には対象のTEのFP32の控えが必要です。例えば `balanced_te2` は `te` または `te2` を受け付けます。必要な継続補助や更新上限を無効にした組み合わせはエラーになります。片側だけの占有率制限や上限なしの観測には、プリセットを外して必要な項目だけを指定します。
- optimizer、`--report_after_training`、[画像提示順専用seed](#image-shuffle)、U-Netの履歴精度は別に指定します。どのプリセットもtimestepの抽選方法やGuardianの判定式は変えません。通常の保存メタデータには `off` 以外の値を `ss_adam_te_preset` に記録します。
- 実験版の学習設定TOMLを使う場合は、[採用を見送った研究用の設定](reports/balanced_te_sdxl_ja.md#deferred)を取り除きます。無効値のまま残してもエラーになります。

<a id="adam-te-balanced"></a>

### TEの更新が大きすぎる場合と小さすぎる場合を補う

Adamは過去の勾配の二乗を使って重みの移動幅を決めます。8bitで保存した値が小さすぎると次の移動が大きくなり、逆に大きすぎると動きにくくなります。`balanced_te2` は継続補助のためにすでに持っているFP32の二次履歴を使って、TE2の移動幅を成分ごとに見直します。

1. **更新前**に対象の8bit二次履歴を復元します。占有率制限後にAdamが使う勾配を、8bit側とFP32の控えの両方に1回ずつ反映して分母を比べます。
2. **分母の比**（8bitから復元した側 ÷ FP32の控え側）が **0.90以上1.10以下** なら従来の補正結果を使います。範囲外では、重み減衰を除いたAdamの元の移動にこの比を掛け、[従来の上限](#adam-update-bound)を適用します。補正済みの値に倍率を重ねる処理は行いません。
3. **拡大は従来の補正後の移動の1.25倍まで**です。元の提案が上限にかかった成分と継続補助の対象は縮小だけを許します。元の移動がゼロ、計算が非有限、丸め後に向きが反転する、拡大上限を超える、といった場合は従来の値を使います。

学習率が正で、対象テンソルのAdam更新が2回目以降のときに判定します。初回が学習率ゼロでも履歴は始まります。勾配のないテンソルや更新を見送った回は進みません。小さいテンソルなどで元からFP32の履歴を使う場合は対象外です。

- `AdamW8bitFast` のブロック単位8bit状態を使い、二次履歴を256要素ごとのスケールと256項目の表から復元します。末尾の端数はテンソルごとに扱います。形式が合わない場合はエラーになります。
- 双方向補正はAdamの一次・二次履歴に補正値を書き戻しません。変わった重みは次回の勾配や継続補助の判定に影響し得ます。追加の逆伝播は不要ですが、対象の復元と比較に一時メモリと計算時間がかかります。
- [検証記録](reports/balanced_te_sdxl_ja.md)では、32bitとの数値差、生成結果の目隠し評価、TE1への追加を推奨から外した理由を分けて説明します。[従来の補正とK/Vの記録](reports/adamw8bit_sdxl_ja.md)も参照してください。

<a id="adam-unet-kv"></a>

### U-NetのK・VだけにFP32のAdam履歴を使う実験

```text
--optimizer_type AdamW8bitFast --adam_unet_state_fp32 kv_up
```

SDXLのU-Netでテキストを受け取る交差注意のうち、`attn2.to_k` と `attn2.to_v` のLoRA出力側 `lora_up.weight` に限り、Adamの一次・二次履歴（m、v）をFP32にします。ここでの `up` はLoRAを元の特徴次元に戻す行列を指します。U-Netの入力側・中間・出力側の全ブロックが対象になり得ます。

既定は `off` です。TEの補正とは独立に指定できます。K・Vの `lora_down`、Qと出力投影、自己注意、TEの状態精度、および保存する重みの精度は従来の指定に従います。TEの更新上限や継続補助、占有率制限をU-Netに適用する機能ではありません。

- 新規の単一プロセス学習に使います。対象の学習可能な重みがない場合や `AdamW8bitFast` 以外では停止します。
- 開始時に、8bitから切り替えるテンソル数（`promoted`）、その要素数（`elements`）、小さいテンソルなど元からFP32の数（`already_fp32`）を表示します。元からFP32の重みには追加の状態を作りません。
- 変更する2つの履歴の本体は1要素あたり計6バイト増えます。8bit用の付随データや作業領域も変わるため、この計算だけでは実際のピークVRAMは決まりません。
- 通常の保存メタデータには有効時に `ss_adam_unet_state_fp32=kv_up` を記録します。TEのプリセットから独立して指定できます。選んだ場所の更新が変わると、以後の勾配は他の層にも波及します。再現性や画質の向上を保証する設定ではありません。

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

Cauchy–Schwarz の不等式より `|Σᵢ aᵢ gᵢ| ≤ R √Σᵢ(bᵢ gᵢ²)` です。従って Adam の適応更新の倍率は最大でも `R` です。学習率を `η`、weight decay を `λ`、減衰係数を `d = 1 − ηλ`、減衰を含まない適応更新を `Δ` とします。

[bitsandbytes 0.51.0](https://github.com/bitsandbytes-foundation/bitsandbytes/releases/tag/0.51.0) で CUDA 版 AdamW の減衰順序が変わりました。実行中の bitsandbytes のバージョンで上限幅を切り替えます。

| CUDA 版 blockwise AdamW | 更新後の重み | 補正の中心 | 上限幅 |
|---|---|---|---|
| 0.51.0 未満（0.48.2、0.50.2 など） | `d × (w + Δ)` | `d × w` | `η × d × R` |
| 0.51.0 以降 | `d × w + Δ` | `d × w` | `η × R` |

更新上限、観測だけのログ、継続補助は同じ上限幅を使います。占有率制限は Adam の更新前に働くため、計算式は共通です。実際の更新処理はインストールした版に従います。減衰が有効なら、版をまたいで同じ学習結果になる保証はありません。バージョンを解釈できない場合は上限・専用ログの初期化時にエラーになります。

1. Guardian や AMP が更新を見送った回は補正しません。更新する場合は対象の重み `w` を控え、bitsandbytes の更新処理を実行します。
2. 更新後の重みと `d × w` の差を成分ごとに調べます。有限な差の絶対値が表の上限幅を FP32 の丸めの余裕を超えて上回った場合だけ、符号を保って上限まで戻します。
3. 勾配と Adam の状態は書き換えません。学習率ゼロの回は Adam の回数だけ進み、上限の集計対象から外れます。

Guardian は勾配を見て更新全体を見送ります。この機能は実行された更新のうち、TE の超過成分だけを扱います。LoRA の出力差分を量子化する DQ とは独立しており、bitsandbytes 本体の改変も不要です。NaN・Inf の修復や、同じ方向への累積移動の制限は行いません。画質向上や学習結果の再現を保証する機能ではありません。

#### 適用条件とログの見方

- `sdxl_train_network.py` と `networks.lora`、単一 CUDA デバイス・1プロセス・勾配蓄積1の新規学習で使います。上限と専用ログはどちらも `AdamW8bitFast` 専用です。`AdamW8bit` や `AdamWBnb`、`--resume` とは併用できません。高速経路を利用できない場合はエラーになります。
- TE の学習対象のうち、パラメータが FP32 で、一次・二次モーメントがブロック単位の8bitのものが対象です。`--mixed_precision fp16` に対応し、`--full_fp16` と `--full_bf16` は対象外です。`skip_zeros=False`、固定の β を使ってください。学習率のウォームアップや減衰は可能です。
- 開始時に TE 別の対象数を表示します。`min_8bit_size` 未満などの FP32 状態のテンソルや凍結対象は除き、対象ゼロなら停止します。学習中に対象の更新が一度もなければ、その旨を終了時に表示します。補正を使った通常の保存メタデータには `ss_adam_update_bound=te` が入ります。
- `adam_bound.csv` は同じ TE・更新回数・上限条件のグループごとに1行です。`attempt_step` は試行番号、`optimizer_calls_after` は optimizer の呼出回数、`tensor_step` はそのテンソルの Adam 更新回数です。学習率が正の対象更新だけを記録します。
- `over_count` は補正前に超過した要素数です。割合は全行の `over_count` の合計を `numel` の合計で割ります。`max_ratio` は上限に対する最大倍率、`max_streak` と `max_same_direction` は同じ成分での最長連続回数と同方向の最長連続回数です。
- `prior_m_only_codes` は超過成分のうち直前の `m` のコードが非ゼロで `v` のコードがゼロだった数です。`correction_l2` は補正による変化の大きさです。ログを有効にすると統計計算と GPU からの転送が増えます。

<a id="adam-variance-support"></a>

#### TE の二次モーメントの継続補助

```text
--optimizer_type AdamW8bitFast --adam_update_bound te --adam_variance_support te1
```

`--adam_variance_support` は `off`（既定）、`te1`、`te2`、`te`（両方）から選びます。補助を使うには `--adam_update_bound te` が必要です。補助に指定した各エンコーダーに学習対象の blockwise 8bit テンソルがない場合は停止します。選択しなかった TE には従来の上限だけを適用します。U-Net は対象外です。保存メタデータには有効な場合だけ `ss_adam_variance_support` に指定値が入ります。

上限内に収めても、二次モーメントがゼロのままだと同じ成分が続けて大きく動くことがあります。そこで対象成分ごとに、勾配の二乗の移動平均を FP32 でも保持します。上限を超えた成分のうち、更新直前に `m` のコードだけが非ゼロだったものを補助し、その状態が続く間は上限未満の回にも補助します。条件が外れると解除し、再度超過するまで待ちます。

1. テンソルの実更新ごとに `V ← β₂V + (1 − β₂)g²` を計算します。学習率ゼロの回も含め、勾配がないテンソルや更新を見送った回は進めません。
2. `e = ε√(1 − β₂ᵗ)` とし、減衰分を除く補正前の移動量に `(√(1 − β₂)|g| + e) / (√V + e)` を 0〜1 に収めた倍率を掛けます。その後に上限を適用します。丸めによって従来の上限補正より移動量が増えたり、符号が逆転したりするのを防ぎます。
3. 追加の記録は optimizer 状態に保持し、bitsandbytes の一次・二次モーメント自体は変更しません。正の有限な ε が必要です。独自学習の `--resume` 制限は従来どおりです。

`--adam_update_bound_log` の超過数・連続数は引き続き補正前の集計です。`bounded_l2` と `correction_l2` は継続補助を含む結果を使います。超過数から補助の適用数は求められません。FP32 の Adam との一致や生成品質の改善は保証しません。

<a id="adam-share-limit"></a>

#### 1回の勾配が各 TE の二次モーメントに占める割合を制限する

```text
--optimizer_type AdamW8bitFast --adam_update_bound te --adam_variance_support te --adam_te1_share_limit 0.99 --adam_te2_share_limit 0.99
```

大きな勾配の二乗が長く残ると、その後の画像への反応が弱くなる場合があります。`--adam_te1_share_limit` と `--adam_te2_share_limit` はそれぞれ TE1、TE2 用です。[プリセット](#adam-te-preset)が `off` の場合、省略した側の制限は無効です。`standard` と各 `balanced` では、省略した側にプリセットの上限が残ります。上限には 0 より大きく 1 未満の値を指定し、`--adam_update_bound te` と併用します。継続補助は独立に選択できます。0.99 は実験例です。

対象はその回に勾配がある各 TE の blockwise 8bit テンソルです。TE1 と TE2 は別々に集計・判定します。各テンソルの最初の16更新は記録だけ行います。学習率ゼロで Adam が動いた回も含め、Guardian や AMP が見送った回は除きます。

- 通常の勾配クリップ後、8bit に変換する前の勾配で二乗和の履歴を別に計算します。過去の履歴を β₂ 倍した合計を H、今回の勾配の二乗和に (1 − β₂) を掛けた合計を E とします。実際の8bitコードから復元した値とは異なります。
- 対象全てが初期期間を過ぎ、H が正で、今回分の割合 `E / (H + E)` が上限 L を超えたときだけ、対象勾配に共通の倍率 `√(H × L / (E × (1 − L)))` を掛けます。今回の勾配の寄与をこの割合に収めるための処理です。
- Adam の一次・二次モーメント、継続補助の控え、次回の判定に使う履歴には縮小後の勾配が入ります。発動した TE にだけ倍率を掛け、U-Net の勾配は変更しません。発動時は対象の TE、実更新の呼び出し番号、縮小前の割合、倍率を表示します。指定した側の設定値を保存メタデータ `ss_adam_te1_share_limit` または `ss_adam_te2_share_limit` に記録します。

上限を決めるときは、過去分 H の何倍まで今回分を許すかに換算すると比較しやすくなります。許容倍率は `L / (1 − L)` です。

| 上限 L | 許容倍率 | 設定の意図 |
|---|---:|---|
| 0.99 | 99 倍 | 極端な集中だけを調べる出発点 |
| 0.98 | 49 倍 | 99% の直前にある集中も調べる比較用 |
| 0.93 | 約 13.29 倍 | 後述の TE2 の設定例。93% を超える回も対象にする強めの制限 |

99% から 98% に下げると許容する二乗和は約半分、98% から 93% に下げると約 27% になります。新たに対象になる回に加え、従来から対象だった回の縮小も強まります。履歴の短い序盤ほど割合は大きくなりやすく、エンコーダーごとに分布も異なります。これらは設定例です。まずは各 TE の判定対象の最大値と、そのときの勾配の倍率を確認してください。

局所的に重みの移動量を制限する従来の上限補正とは作用が異なります。有用な大きな勾配も縮める可能性があります。設定を変えたときは発動の有無、後続の学習への影響、生成結果を合わせて判断してください。

<a id="adam-diagnostics"></a>

#### 学習後の診断と設定の選び方

観測だけを行う場合は `--optimizer_type AdamW8bitFast --adam_update_bound_log --report_after_training` を使います。ログだけでは補正は有効になりません。双方向補正の測定には `balanced_te2` などを指定します。次は比較のため、`standard` のAdam関連の設定を個別に指定し、画像別ログを省く例です。

```text
--optimizer_type AdamW8bitFast --adam_update_bound te --adam_variance_support te --adam_te1_share_limit 0.98 --adam_te2_share_limit 0.93 --adam_update_bound_log --report_after_training
```

この例ではTE1で過去の二乗履歴の49倍、TE2で約13.3倍を超える今回分が制限対象になります。どちらも試すための値で、既定値や全データセット共通の目標ではありません。特に93%は99%より強い抑制です。占有率制限を外すときはプリセットを使わず、必要な引数だけを指定します。継続補助と占有率制限は互いに独立して選択でき、どちらにも上限の指定が必要です。

診断レポートは `diagnostic_report/report.html` に出ます。以前の `adam_bound.csv` だけでも上限の推移を再集計できます。

| 見る場所 | 読み方 |
|---|---|
| 上限 | 100万要素あたりの超過数と最大倍率をepoch別に見ます。超過は補正前の提案です。占有率制限が有効な場合は、すでに占有率制限の適用後にAdamが計算した提案です。 |
| 継続補助 | 変わった延べ要素のうち、今回も上限を超えた分と、上限内で補助が続いた分に分けます。適用後の連続は減衰を除いた移動が同じ向きに上限の99.9%以上だった長さです。提案と適用後の最長記録が同一の要素とは限りません。 |
| 双方向補正 | TEごとに、従来の補正から縮小・拡大した延べ要素数、変更率、最大拡大倍率、相対距離を表で確認します。集計できる行がない場合と補正による変更が0件の場合を区別します。 |
| 占有率 | 判定対象の最大と95%点（小さい順に並べ、件数の95%を切り上げた順位）を確認します。TEとepochを選び、点や上位の行から提示番号、Adam呼出番号、適用前後、倍率を読めます。初期の判定対象外も散布図には残ります。 |

`adam_adjustment.csv` は1回のAdam呼出につき、記録対象のTEごとに1行です。継続補助の `positive_numel`、`support_changed`、`support_continued`、`support_delta_l2` は、正の学習率の対象要素、従来の上限だけの場合から変わった要素、そのうち今回超過しなかった要素、変化分のL2ノルムです。移動後の同方向最長は `applied_same_direction`、適用後の移動量は `applied_l2` です。継続補助を使わなかった場合は補助固有の列を空欄にします。

`adam_balance.csv` は、双方向補正の対象で `--adam_update_bound_log` が有効な場合に出力します。条件を満たす更新のグループごとに1行あり、同じTE・同じ試行に複数行ある場合があります。`--no-adam_update_bound_log` を指定しても重みの補正は続きます。過去のrunにこのCSVがなければ、双方向補正の表は表示しません。

| 列 | 読み方 |
|---|---|
| `scope`、`tensor_step`、`numel` | 対象のTE、そのテンソルのAdam更新回数、照合した要素数。見送り回や学習率ゼロは照合に含めません。 |
| `ratio_low`、`ratio_high`、`protected` | 分母の比が0.90未満、1.10超、拡大を禁止した要素の数。拡大禁止と範囲外は重複し得ます。 |
| `reduced`、`enlarged`、`max_factor` | 従来の補正後に比べ、最終的な移動幅が小さくなった数、大きくなった数、最大拡大倍率（拡大なしは1）。変更率は両方の件数の合計を延べ要素数で割ります。 |
| `standard_l2`、`balance_delta_l2`、`applied_l2` | 同じ重み・勾配から求めた従来の移動、追加補正による差、適用後の移動のL2ノルム。重み減衰分は除きます。 |

表の相対距離は、各行の `balance_delta_l2` の二乗和の平方根を、同様にまとめた `standard_l2` で割った値です。分母がゼロなら「—」です。継続補助の件数は双方向補正を加える前の値を使い、`applied_l2` や同方向の連続は最終的な移動で計算します。いずれも学習中の動作を示す値で、画像の採点には使いません。

占有率制限の `share_min_step` は対象テンソルの最小更新回数です。`share_eligible` は初期期間を過ぎ履歴があるかを表します。`share_before` は制限を指定しなくても観測します。指定した場合は `share_limit`、実際にAdamに渡した勾配による `share_after`、`gradient_factor` も残ります。倍率が1未満の行が発動です。見送り時は行が出ません。`--opportunity_log` も有効なら、見送りが確認できた位置を散布図に示します。

占有率の散布図で気になる提示を選ぶと、その前10提示と後20提示までの上限超過数と継続補助の変更数を確認できます。直後の更新への影響を調べる場合は、提示番号とAdam呼出番号を区別してください。専用ログ同士の照合にはTE・epoch・提示番号・Adam呼出番号を使い、同じ呼出に複数の学習率グループがある場合は超過数を合算します。大きな勾配があった回と、その後に大きな更新が提案された回は一致するとは限りません。

占有率制限の発動が0回でも、個々の要素で上限超過や継続補助が起きることがあります。全体の占有率が低い回でも、8bit の履歴の丸め方は要素によって異なるためです。継続補助の変更数は、その時点の重みと履歴を共通にして上限だけを適用した場合との差です。別の設定で学習し直した結果や、画質の改善率は表しません。

ログには統計用の演算と転送、一時メモリ、CSV保存の負荷があります。観測用の占有率はoptimizerの保存状態に追加しません。制限を使う場合は実際の判定で求めた二乗和を再利用します。グラフでの改善だけから、仕上がりや再学習時の成功率は判定できません。

### 勾配とその後の履歴

学習後の診断 HTML の「勾配とその後の履歴」で、調べたい提示を選べます。既存ログの再集計だけを行います。学習の採否や診断の総合点は変わりません。

- **D01　調べる回を選ぶ**　全体勾配ノルム G は `gradient.csv` の `grad_norm` をその回の `grad_scale` で割り、クリップ前の大きさを比べます。しきい値も同じ尺度に換算します。Adam 呼出、Guardian・AMP の見送り、学習率ゼロの呼出を切り替えられます。初期は Guardian のしきい値も過去の二乗履歴の長さも異なるので、epoch を絞った比較も有用です。
- **D02　この回の分は③の集計にどれだけ残るか**　③の占有率の散布図と同じ提示を行き来できます。TE ごとに、直後の割合に後続の各呼出の「1 − 適用後の割合」を順に掛けます。観測だけの場合は観測値を使います。＋32回、＋200回の割合と、集計全体の50%・10%を初めて下回る時点を確認できます。見送りは数えず、履歴が進む学習率ゼロの呼出は数えます。直後順と＋200回順は、③の判定対象で、指定時点まで追跡できる回に限定します。

画像別ログがあれば同じ実行の epoch と batch 番号で照合し、画像番号・timestep・解像度・処理結果を表示します。比較用には同じ画像の別の回、同じ epoch・dataset・解像度・timestep 帯の中央の例を選べます。後者は G の昇順で偶数件なら中央の小さい側です。画像別ログなしでも勾配は epoch と batch で、③は独立に Adam ログから確認できます。勾配ログは Guardian 有効時に記録されます。未計測・照合不能・非有限の値をゼロとして順位付けしません。

D02 は同一の対象成分と共通の固定 β₂ を仮定した集計です。対象数が同じでも成分の入れ替わりは判別できません。履歴が途切れた先は追跡せず、β₂ の混在が分かった場合は曲線を出しません。G は特定の重みを変えた際の感度を直接測るものではなく、③の履歴から Adam の各要素の状態や生成画質を推定することもできません。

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

<a id="triton-rank4"></a>

### rank 4の一括処理

`--dq_delta_use_triton` を使うと、対応する層ではLoRAのup射影、倍率、RMS、確率丸め、STEの引き算と足し戻し、本体への加算を一つのカーネルで処理します。行数の区分3種と集計順序2種の組み合わせで6種類を共用します。通常のdropoutとrank dropoutは一括処理の前に、丸め用の乱数生成は従来どおりPyTorchで行います。

- 対象はCUDAのSM 12.0、PyTorch `2.9.1+cu130`、Triton `3.5.1` の組み合わせです。集計順序がコンパイラとGPUに依存するため、他の環境では従来の処理を使います。
- 学習中の8 bit DQ、rank 4、LoRA multiplier 1、FP16 autocast、バッチ1の連続した3次元入力が対象です。下表の行数は画像の縦横サイズではなく、層に入る系列長です。

| 系列長 | 出力チャネル数 |
| --- | --- |
| 77 | 640、768、1280、3072、5120 |
| 448、468、480、484、504 | 1280、10240 |
| 1792、1872、1920、1936、2016 | 640、5120 |

rankが混在する場合も層ごとに選びます。対象外の層、DQ開始前、統計や自動倍率の観測回、up層にフックがある場合などは従来の処理を維持します。初回は形状と倍率の組み合わせごとに、学習とは独立した乱数で合成入力の出力をビット単位で比較し、不一致の組み合わせを除外します。この確認は全入力や学習全体の再現性を保証するものではありません。

起動ログの `candidate modules` は候補数です。初めて検査を通った時点で `DQ rank-4 fusion active` と表示します。

| ログに含まれる文字列 | 意味 |
| --- | --- |
| `DQ rank-4 fusion OFF: detected PyTorch` | バージョンが対象外、またはTritonを読み込めません。検出した版と必要な版を警告に表示します。 |
| `DQ rank-4 fusion OFF: detected SM` | 最初の対象入力でGPUの世代が条件と異なりました。 |
| `OFF by configuration` / `no rank-4 modules in DQ scope` | 設定で無効、または選択範囲にrank 4の層がありません。 |

`OFF` は一括処理だけが無効という意味です。従来のDQが入力に応じてTritonまたはPyTorchを使います。Windowsではパッケージ名の `triton-windows` と、実行時に判定する `triton.__version__` の表記が異なります。例として `3.5.1.post24` の内部バージョンは `3.5.1` です。

従来のTriton量子化だけを使うには `--no-dq_delta_triton_rank4` を追加するか、TOMLで `dq_delta_triton_rank4 = false` を指定します。

一括処理が有効でも、TEとU-Netの更新方法や決定性の設定は変えません。初回検査で一致しない形状と倍率は以後も従来処理を使います。検査やカーネル起動で例外を検出した場合は、その学習で一括処理を停止します。起動前に生成済みの丸め乱数は、従来処理で再利用します。

[回帰テストの実行方法](../tests/migration/README.md#dq-rank4)では、同じ入力と乱数で出力・勾配・乱数状態を照合できます。所要時間を比較するときは、初回のコンパイルと検査を含む時間と、準備後の1更新の時間を分けてください。

<a id="logging"></a>

## 10種類のCSVの読み分け

各CSVは機能を有効にしたrunに作られます。欠けた観測や空欄を数値0として補わず、`run.json` の記録状態と併せて読みます。

|ファイル|1行が表すもの|最初に見る値|
|---|---|---|
|`gradient.csv`|Guardianが判定する前に求めた勾配ノルムと、その回のしきい値・loss。棄却回も記録|epoch内の `batch_index`、`grad_norm`、`threshold`、`grad_scale`|
|`dq.csv`|指定間隔の同期試行で集めたdelta統計。両側を記録する場合は部位ごとに1行|同じ `attempt_step` の `scope`、`bits`、clip率と誤差|
|`dq_auto.csv`|自動倍率の初期化または判定1回|観測scope、倍率の前後、warmup、判定理由|
|`rank.csv`|100同期試行ごと、Guardianを通過した回のUNet LoRA 1モジュール|有効rank／設定rankの `rank_sat`、最も強い成分のエネルギー割合 `rank_top1`、総エネルギー `rank_energy`|
|`adam_bound.csv`|TE の更新条件ごとの延べ要素数と超過数|[適用範囲・連続超過の見方](#adam-update-bound)|
|`adam_adjustment.csv`|TE とAdam呼出ごとの継続補助、適用後の連続、勾配の占有率と制限の発動|[学習後の診断](#adam-diagnostics)|
|`adam_balance.csv`|TEの更新条件ごとの分母の比、縮小・拡大、従来の補正との差|[双方向補正の表と各列](#adam-diagnostics)|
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
