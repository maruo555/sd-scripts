# 独自機能の回帰テスト

リポジトリのルートで実行します。学習の設定、DQ、Guardian、平均重み、ログ、診断・画像比較・研究台帳を合成入力で確認できます。個人のデータセットや学習済みのrunを用意する必要はありません。

```powershell
.\venv\Scripts\python.exe -m pytest tests/migration
```

CUDAやQtなど、実行環境に依存するケースがあります。実行結果の `skipped` は個別に確認してください。CSVの列順、旧項目の保持・復元・廃止を照合する期待値は [csv-contract.json](fixtures/csv-contract.json) にあります。採点用サンプルの選び方は [promote-bank.json](fixtures/promote-bank.json) の合成ケースで照合します。

## 画像の提示順とAdamのTE補正

```powershell
.\venv\Scripts\python.exe -m pytest -q -rs tests/migration/test_image_shuffle.py tests/migration/test_config.py tests/migration/test_adam_balance.py tests/migration/test_adam_diagnostics.py
```

- 専用seedの並べ替えには順序を固定したテストがあります。既存のseedとepochで提示順が変わる場合、期待値を更新する前に旧設定との互換性を確認してください。
- CPUでは分母比の境界、ブロック末尾、重み減衰と丸め、学習率ゼロ、更新回数の違いを検証します。CUDAとbitsandbytesを使うテストでは、補正対象以外の重みとAdamの状態が保たれ、ログの有無で結果が変わらないことを確認します。
- [診断の確認](../../docs/maruo_training_features_ja.md#adam-diagnostics)には `adam_balance.csv` を含むrunと従来のrunが使えます。下記の `verify_diagnostic_run.py` は既存レポートを更新するため、元の状態を残す場合はrunを丸ごと複製し、複製したフォルダを指定します。

<a id="unet-fast-paths"></a>

## U-NetのCUDA GraphとAdam一括更新

```powershell
.\venv\Scripts\python.exe -m pytest -q -rs tests/migration/test_unet_fast_paths.py tests/migration/test_unet_fast_paths_cuda.py
```

設定の衝突、両方OFF、解像度の選択、記録前の切り替え、記録失敗時の停止と復元を確認します。対応GPUでは複数サイズの再生、乱数、勾配、重みの参照、FP32と8bit履歴、一部の勾配がない場合や更新途中の異常も検査します。

PyTorchなどの更新時は[実学習での4通りの照合手順](../../docs/maruo-unet-fast-paths.md#verify)まで行います。`verify_unet_fast_paths.py` は検証用の独立プロセスでのみ逆伝播を固定します。速度は通常の入口で別に測ってください。

<a id="dq-rank4"></a>

## rank 4のTriton量子化

```powershell
.\venv\Scripts\python.exe -m pytest -q -rs tests/migration/test_dq_rank4.py tests/migration/test_dq_triton.py tests/migration/test_config.py
```

[対応環境](../../docs/maruo_training_features_ja.md#triton-rank4)では、6種類のカーネルで対象の全形状を通し、従来処理と出力・入力勾配・LoRAの両重みの勾配・CPUとCUDAの乱数状態をビット単位で比較します。統計取得や初回検査の失敗、起動エラーの際に従来処理へ戻ることも確認します。対応外の環境でGPU試験がスキップされた場合は、出力や勾配の一致は未確認です。

### PyTorch・Tritonの対応版を増やすとき

初回の合成入力が一致しても、別の入力で差が出ることがあります。SM 12.0でTriton 3.8.0を試した際は、従来処理のRMSから求めたスケールが3.5.1と異なり、通常の初回検査を通過した形状でも不一致がありました。新環境内の比較だけでは、従来処理自体が変わったことを検出できません。

1. 更新前の環境を残し、別環境に候補版を用意します。GPUのSM、PyTorchのCUDAサフィックス、Tritonの内部版と配布パッケージの版を記録します。可能なら一度に片方だけ変更します。
2. 検証用コピーでのみ [dq_rank4.py](../../library/dq_rank4.py) の版指定を候補に合わせ、上記コマンドを実行します。GPU試験がスキップされていないこと、一括処理と従来のTriton処理が実際に動いたことを確認します。`test_reference_rounding_boundaries` は丸めの境目付近で集計の微差を検出する試験です。学習時の乱数は変更しません。
3. 同じ重み・入力・倍率・丸め乱数を使い、更新前の従来処理、候補版の従来処理、候補版の一括処理を比較します。全形状、複数の倍率とdropoutマスクで、加算前後の値と勾配、乱数状態をビット単位で照合します。差があればup射影、FP16丸め、RMSスケール、確率丸め、STEの順に切り分けます。
4. 実モデルでも演算順を固定し、複数の解像度で予測・loss・勾配と連続更新後の重みを照合します。統計取得と無効化の経路、初回検査の負荷と準備後の速度も確認します。差や未確認の経路が残る組み合わせは対象に加えません。
5. 確認した組み合わせだけを許可し、[学習機能の解説](../../docs/maruo_training_features_ja.md#triton-rank4)と警告の表示を合わせます。Windows用の推奨導入版を変える場合は [依存ファイル](../../requirements-triton-windows.txt) も確認します。

## 診断比較画面のブラウザ試験

Node.jsからPlaywrightとChromiumを使用します。別途インストールしたブラウザを使う場合は `LORA_VIEWER_BROWSER` に実行ファイルのパスを指定してください。レポート2件の読込、条件別の表示、HTMLの保存と再読込を試験します。

```powershell
node tests/migration/test_diagnostic_viewer.cjs
```

## 任意の手動試験

| 試験 | 入力と確認内容 |
|---|---|
| [LoRAの更新比較](../local/migration_lora_reference.py) | 合成した小さなLoRAを3回更新。CPUまたはCUDAで勾配・optimizer状態・乱数を記録し、同じ機器・環境で得た基準値と比較します。 |
| [重みの読戻し](check_lora_load.py) | 手元のSDXLモデルと対応するLoRA重みを指定し、CPUでパラメータの形状・値・倍率を照合します。結果の書出し先には新しいファイル名を指定します。 |
| [GuardianとAMPの更新順](guardian_step_probe.py) | SDXLの通常の学習引数で、Guardian棄却とAMP overflowを含む4試行を実行します。手元のモデル・データセットとfp16のGradScalerが必要です。入力に応じて勾配が変わるため、試験で期待する更新・棄却の並びも確認してください。 |
| [終了後診断と手動診断の一致](verify_diagnostic_run.py) | `--run_dir` に、重みのepoch推移を生成できる完走runを指定します。診断レポートを2経路で実際に再生成し、生成日時・生成IDを除いた分析値を比べます。 |

たとえば、CPU用のLoRA更新基準値を取得して照合する場合は、比較元・比較先の各リポジトリのルートで対応するコマンドを実行します。基準ファイルは両者から見える同じパスを指定してください。

```powershell
$reference = Join-Path $env:TEMP 'lora-reference-cpu.safetensors'
.\venv\Scripts\python.exe tests/local/migration_lora_reference.py record --device cpu --reference $reference
.\venv\Scripts\python.exe tests/local/migration_lora_reference.py compare --device cpu --reference $reference
```
