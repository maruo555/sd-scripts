"""Presentation-only filtering and copy for the standalone diagnostic HTML."""

import math
import re
from html import escape
import json
from pathlib import Path
from typing import Any, Dict, Optional

from tools.lora_diagnostic_numbers import safe_float, sanitize_json, fmt_float, fmt_percent

SECTION_NAMES = {
    "grad": "GradNorm", "dq": "DQ Delta", "dq_auto": "DQ 自動mul調整の監視", "dq_guard": "DQ Guard", "dq_direct": "DQ Direct", "rank": "Rank",
    "group_loss": "Group Loss", "lora_trend": "LoRA 情報密度エポック推移",
}
CONSTANT_CHARTS = {"rank_dim", "dq_rank_dim", "dq_bits", "dq_range_mul", "thresh_off"}
REFERENCE_NAMES = {
    "threshold", "activecliplow", "activecliphigh", "limit", "windowdecisionlimit",
}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def text(value):
    return "—" if value is None else escape(str(value), quote=True)


def number(value):
    return f"{value:.6g}" if finite(value) else "—"


def is_reference(series):
    name = str(series.get("name", "")).lower()
    return series.get("is_reference", False) or name in REFERENCE_NAMES or name.startswith(("run threshold ", "fixed reference "))


def prepare_display(report):
    """Copy charts without mutating the analysis payload; inspect valid (x, y) pairs."""
    charts, notes = {}, {}
    for section, source_charts in (report.get("charts") or {}).items():
        charts[section], notes[section] = [], []
        for original in source_charts or []:
            chart = dict(original)
            kept, observations, all_observations = [], [], []
            title = chart.get("title") or chart.get("id", "グラフ")
            for original_series in chart.get("series") or []:
                series = dict(original_series)
                xs = series.get("x") or chart.get("x") or []
                ys = series.get("y") or []
                pairs = [(x, y) for x, y in zip(xs, ys) if finite(x) and finite(y)]
                if not pairs:
                    notes[section].append(f"{title} / {series.get('name', '系列')}：有効値なし")
                    continue
                # Keep the positions of missing values so the renderer never bridges gaps.
                series["y"] = [y if finite(y) else None for y in ys]
                kept.append(series)
                observation = (series, pairs, len(pairs) < max(len(xs), len(ys)))
                all_observations.append(observation)
                if not is_reference(series):
                    observations.append(observation)
            if not observations:
                if kept:
                    notes[section].append(f"{title}：実測値なし（参考線のみ）")
                continue
            chart["series"] = kept
            names = {s.get("name") for s in kept}
            chart["legend_rows"] = [r for r in chart.get("legend_rows", []) if r.get("name") in names]
            # Older trend titles contain a series count that must follow the visible legend.
            chart["title"] = re.sub(r"\(\d+/(\d+)系列\)", lambda m: f"({len(kept)}/{m[1]}系列)", title)
            missing = any(item[2] for item in observations)
            if missing:
                notes[section].append(f"{title}：一部欠測")
            chart["display_values"] = [
                {"name": s.get("name", "系列"), "value": pairs[0][1], "x": pairs[0][0], "missing": gaps}
                for s, pairs, gaps in observations
            ]
            # One sample is an observation, not evidence of a constant time series.
            if all(len(pairs) == 1 for _, pairs, _ in all_observations):
                chart["display_mode"] = "single"
                chart["display_values"] = [
                    {"name": s.get("name", "系列"), "value": pairs[0][1], "x": pairs[0][0], "missing": gaps}
                    for s, pairs, gaps in all_observations
                ]
            elif (
                chart.get("id") in CONSTANT_CHARTS
                and all(len(pairs) >= 2 and all(y == pairs[0][1] for _, y in pairs) for _, pairs, _ in observations)
                and (chart.get("id") != "thresh_off" or all(pairs[0][1] == 0 for _, pairs, _ in observations))
            ):
                chart["display_mode"] = "constant"
            else:
                chart["display_mode"] = "chart"
            chart["display_missing"] = missing
            if chart.get("id") == "dq_qerr_per_clip" and str(chart.get("subtitle", "")).startswith("QErrPerClip ="):
                chart["subtitle"] = "Run threshold：実行時の閾値／Fixed reference：固定参考値（ある場合）"
            if chart.get("id") in {"cosine", "cosine_by_epoch"}:
                original_note = chart.get("subtitle") or ""
                caution = "隣接stepの勾配方向の近さ。上昇だけで過学習は判定できません。"
                chart["subtitle"] = original_note if "過学習" in original_note else " ".join(filter(None, [original_note, caution]))
            charts[section].append(chart)
    return {**report, "charts": charts}, notes


def table(headers, rows, numeric_columns=()):
    if not rows:
        return ""
    table_class = "table-scroll wide-table" if len(headers) >= 4 else "table-scroll"
    return f"<div class='{table_class}'><table><thead><tr>" + "".join(
        f"<th class='num'>{text(h)}</th>" if i in numeric_columns else f"<th>{text(h)}</th>" for i, h in enumerate(headers)
    ) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td class='num'>{cell}</td>" if i in numeric_columns else f"<td>{cell}</td>" for i, cell in enumerate(row)) + "</tr>" for row in rows
    ) + "</tbody></table></div>"


def details(label, body, css="help"):
    return f"<details class='{css}'><summary>{text(label)}</summary>{body}</details>" if body else ""


def panel(title, body, section_id=""):
    return f"<section class='panel' id='{text(section_id)}'><h2>{text(title)}</h2>{body}</section>" if body else ""


def cards(items):
    visible = [item for item in items if finite(item[1])]
    if not visible:
        return ""
    return "<div class='grid cards'>" + "".join(
        f"<div class='card'><div class='title'>{text(label)}</div><div class='value'>{text(fmt(value))}</div>"
        + (f"<div class='caption'>{text(caption)}</div>" if caption else "") + "</div>"
        for label, value, fmt, caption in visible
    ) + "</div>"


def section_help(section, charts):
    if not charts:
        return ""
    ids = {c.get("id", "") for c in charts}
    if section == "rank":
        rows = [
            ("RankSat", "高いほど、設定したrankの成分を広く使用"),
            ("WMean / P50 / P95 / Max", "重み付き平均／中央値／95パーセンタイル／最大値"),
            ("Top1P95", "最大成分への集中度の95パーセンタイル"),
            ("Energy", "LoRA重み量"),
        ]
        if any("energy_share" in i for i in ids):
            rows.append(("Energy Share", "重み量の構成比"))
        if any("per_param" in i for i in ids):
            rows.append(("Energy Share Per Param", "パラメータ数で補正した重み量の構成比"))
        if any("path" in i for i in ids):
            rows.append(("Path", "UNetの位置：Down（入力側）・Mid（中央）・Up（出力側）"))
        if any("role" in i for i in ids):
            rows.append(("Role", "層の役割：Q・K・V・Out（Attention）、FF（特徴変換）、その他"))
        return details("指標と系列の見方", table(["用語", "意味"], [(text(a), text(b)) for a, b in rows])
                       + "<p class='sub'>重み量とrank成分の広がりは一致するとは限りません。</p>")
    if section == "grad":
        return details("指標の見方", "<p>Loss MAは移動平均です。低下率は開始側・終了側の各15%の平均を比較します。"
                       "ScaleはGradScalerの値、ThreshOffはしきい値判定の無効化に関する記録です。</p>")
    if section == "lora_trend":
        return details("指標の見方", "<p>情報密度は、正規化エントロピー・非ゼロ率・正規化RMSの積です。"
                       "RMSの正規化基準は各チェックポイント内の最大値のため、基準自体の変化も推移に含まれます。</p>")
    if section == "dq" and "dq_qerr_per_clip" in ids:
        return details("指標の見方", "<p>QErrPerClip = auto quant-error EMA / max(ClipRateEMA, floor)。"
                       "Run thresholdは実行時の閾値、Fixed referenceは固定参考値です。</p>")
    return ""


def constant_summary(chart):
    items = []
    for item in chart.get("display_values", []):
        qualifier = "有効な記録では一定・一部欠測" if item["missing"] else "記録期間中一定"
        if chart.get("id") == "thresh_off":
            value = "有効な記録では発生なし・一部欠測" if item["missing"] else "発生なし"
        else:
            value = f"{number(item['value'])}（{qualifier}）"
        items.append(f"<span class='constant-value'>{text(item['name'])}：{text(value)}</span>")
    return "".join(items)


def dq_context(data):
    scope, control = data.get("raw_scope"), data.get("auto_scope")
    info = f"<p>ログの範囲 {text(scope)} ／ 自動調整の範囲 {text(control)}</p>"
    if data.get("multiplier_counts"):
        info += table(["開始時の部位別倍率", "対象モジュール数"], [[text(m), text(n)] for m,n in data["multiplier_counts"]])
    stats = data.get("summary", {})
    if data.get("events"):
        info += table(["check数", "帯内率の対象", "帯内率の対象外", "倍率適用"],
                      [[text(stats.get(k)) for k in ("check_count","eligible_band_checks","excluded_band_checks","applied_count")]])
        decisions = [[text(row.get(k)) for k in ("attempt_step", "event_type", "auto_reason",
                      "common_mul_before", "common_mul_after", "low_auto_phase", "low_auto_decision")]
                     for row in data["events"]]
        info += details("倍率の判定履歴", table(["試行", "種別", "理由", "判定前", "判定後", "low_auto 段階", "low_auto 判定"], decisions))
        mode = data.get("controller_preset")
        if mode:
            info += "<p>制御プリセット " + text(mode) + ("。誤差はlow_autoの判定に使用します。" if mode == "clip_rate_low_auto" else "。誤差は参考値です。") + "</p>"
    return info


def render_settings(settings):
    if not settings:
        return ""
    content = "<p>" + text(settings["status"]) + "</p>"
    for key, title in (("requested", "指定値"), ("resolved", "実効設定")):
        if settings.get(key) is not None:
            body = "<pre>" + text(json.dumps(settings[key], ensure_ascii=False, indent=2)) + "</pre>"
            content += details(title, body)
    return panel("学習設定", content)


def _adam_share_summary(groups):
    rows = []
    for group in groups:
        if not group["measured"]:
            continue
        limit = group["share_limit"]
        mode = "設定混在" if group["mixed_limits"] else ("観測のみ" if limit is None else f"{100 * limit:g}%")
        peak = group["share_peak"]
        rows.append([text(group["scope"].upper()), mode, f'{group["measured"]:,}', f'{group["eligible"]:,}',
                     "—" if peak is None else f"{peak:.4f}%",
                     "—" if mode == "観測のみ" else f'{group["interventions"]:,}'])
    if not rows:
        return "<p class='sub'>勾配の占有率は未計測です。</p>"
    return (
        "<h3>1回の勾配が二乗履歴に占める割合</h3>"
        "<p class='sub'>各TEの対象全体で測ります。最初の16更新と、過去の二乗履歴がない回は分布から除外します。"
        "学習率がゼロでもAdamが履歴を更新した回は含みます。観測のみのときも同じ条件で集計します。</p>"
        + table(["対象", "上限", "計測回数", "判定対象", "判定前の最大", "発動回数"], rows, range(2, 6))
        + "<div id='charts-adam_share' class='chart-grid'></div>"
        + """<div id="adam-detail" class="chart-card">
          <div class="adam-controls">
            <b>提示ごとの内訳</b>
            <label>対象 <select id="adam-scope"></select></label>
            <label>epoch <select id="adam-epoch"></select></label>
            <button type="button" id="adam-peak">全期間の最大へ</button>
          </div>
          <p class="sub" id="adam-description"></p>
          <canvas class="chart-canvas" id="adam-points" tabindex="0"
            aria-label="各提示の占有率。左右キーで前後の提示を確認"></canvas>
          <output id="adam-reading" aria-live="polite"></output>
          <button type="button" id="adam-inspect" hidden>選んだ提示の勾配とその後の履歴を見る</button>
          <p class="sub">横軸は通算の提示番号、縦軸は占有率（%）です。点に触れるか左右キーで値を読めます。
          上位の提示を選ぶと、その位置に移ります。見送りの印は画像別ログで確認できた回だけに付きます。</p>
          <div id="adam-window" hidden>
            <div class="adam-controls">
              <b>選んだ提示の前後で重みはどう動いたか</b>
              <button type="button" id="adam-largest">このepochの最大倍率へ</button>
              <button type="button" id="adam-most">このepochで継続補助の変更数が最多の提示へ</button>
            </div>
            <p class="sub">点線の左が最大10提示、右が最大20提示です。縦軸は延べ要素数です。
            継続補助の継続分は変化した要素の内数です。線の切れ目は未計測または見送りです。</p>
            <canvas class="chart-canvas" id="adam-nearby" tabindex="0"
              aria-label="上限を超える提案と継続補助。左右キーで前後の提示を確認"></canvas>
            <output id="adam-nearby-value" aria-live="polite"></output>
          </div>
          <div class="table-scroll wide-table"><table><thead><tr><th>上位と発動</th><th>提示</th><th>Adam呼出</th>
          <th>判定前</th><th>適用後</th><th>勾配倍率</th></tr></thead><tbody id="adam-events"></tbody></table></div>
        </div>"""
    )


def _adam_balance_summary(balance):
    body = "<h3>balanced の双方向補正</h3>"
    if balance["status"] != "complete" or balance["omitted"]:
        body += f"<p>記録の状態 {text(balance['status'])}、集計から除外した行数 {text(balance['omitted'])}。</p>"
    if not balance["groups"]:
        return body + "<p>集計できる行がありません。対象テンソルの2回目以降で、学習率が正の更新を記録します。</p>"
    rows = []
    for group in balance["groups"]:
        distance = group["distance_pct"]
        rows.append([text(group["scope"].upper()), f"{group['numel']:,}", f"{group['reduced']:,}",
                     f"{group['enlarged']:,}", f"{group['changed_pct']:.3f}%", f"{group['max_factor']:.4f}倍",
                     "—" if distance is None else f"{distance:.3f}%"])
    body += table(["対象", "照合した延べ要素数", "縮小", "拡大", "変更率", "最大拡大", "相対距離"], rows, range(1, 7))
    body += ("<p class='sub'>同じ重み・勾配に上限と継続補助まで適用した場合を基準に、重み減衰を除いた移動を比べます。"
             "上限にかかった要素と継続補助の対象は拡大しません。相対距離は追加補正の差のL2ノルムを"
             "基準の移動のL2ノルムで割った値です。変更率や距離から画質の良し悪しは判定できません。</p>")
    return body


def render_adam_bound(data, adjustment=None, balance=None):
    if not data and not adjustment:
        return panel("AdamW8bitFast の更新上限", _adam_balance_summary(balance), "adam_bound") if balance else ""
    data = data or dict(status="disabled", groups=[], omitted=0)

    def count(value):
        return f"{value:,}" if value is not None else "—"

    body = ""
    if data["status"] != "complete" or data["omitted"]:
        body += f"<p>記録の状態 {text(data['status'])}、集計から除外した行数 {text(data['omitted'])}。</p>"
    rows = []
    for group in data["groups"]:
        rows.append([text(group["scope"].upper()), "補正" if group["mode"] == "te" else "観測のみ",
                     f"{group['numel']:,}", f"{group['over_count']:,}", f"{group['over_ppm']:.3f}",
                     text(group["max_streak"]), text(group["max_same_direction"]),
                     count(group.get("prior_m_only_codes")), number(group.get("max_ratio"))])
    if rows:
        body += table(["対象", "動作", "延べ要素数", "上限超過", "超過数 / 100万要素", "最長連続", "同方向の最長連続",
                       "直前にmだけ残存", "最大倍率"], rows, range(2, 9))
        body += ("<p class='sub'>正の学習率で更新した8bit状態の要素について、補正前の超過を集計します。"
                 "「直前にmだけ残存」は超過のうち、直前に一次履歴だけが非ゼロだった件数です。"
                 "観測のみの場合は重みを補正しません。各グラフの横軸はepochです。</p>"
                 "<div id='charts-adam_bound' class='chart-grid'></div>")
    else:
        body += "<p>集計できるテキストエンコーダーの更新記録はありません。</p>"
    if not adjustment:
        body += "<p class='sub'>継続補助の適用後と勾配の占有率は未計測です。上限の記録だけでは復元できません。</p>"
    else:
        if adjustment["status"] != "complete" or adjustment["omitted"]:
            body += (f"<p>補助記録の状態 {text(adjustment['status'])}、"
                     f"集計から除外した行数 {text(adjustment['omitted'])}。</p>")
        support = []
        for group in adjustment["groups"]:
            if not group["positive_numel"]:
                continue
            distance = group.get("distance_pct")
            support.append([text(group["scope"].upper()), "有効" if "support_changed" in group else "なし",
                            count(group.get("support_changed")), count(group.get("support_continued")),
                            text(group["applied_same_direction"]), "—" if distance is None else f"{distance:.4f}%"])
        if support:
            body += ("<h3>継続補助と適用後の移動</h3>"
                     "<p class='sub'>正の学習率で、上限だけを適用した重みから変わった延べ要素数です。"
                     "継続分は今回の提案が上限内だった要素です。相対距離は継続補助による差のL2ノルムを最終移動のL2ノルムで割った値です。"
                     "同方向の連続は要素ごとに数え、epochをまたぎます。適用後は重み減衰分を除き上限の99.9%以上の移動を数えます。</p>")
            body += table(["対象", "継続補助", "変化した要素", "うち継続分", "適用後の同方向最長", "相対距離"], support, range(2, 6))
            body += "<div id='charts-adam_support' class='chart-grid'></div>"
        body += _adam_share_summary(adjustment["groups"])
    if balance:
        body += _adam_balance_summary(balance)
    return panel("AdamW8bitFast の更新上限", body, "adam_bound")


def render_opportunity(data):
    if not data:
        return ""
    total = data["counts"]
    body = ""
    if data["status"] != "complete" or data["omitted"] or data["gaps"]:
        body += (f"<p>一部の記録だけを集計しています。状態 {text(data['status'])}、"
                 f"除外 {text(data['omitted'])} 行、提示番号の途切れ {text(data['gaps'])} か所。</p>")
    body += (f"<p>{len(data['images'])} 画像、{total.get('presented', 0):,} 提示。"
             f"同じ画像の連続は {total.get('adjacent', 0):,} 回。"
             f"optimizer 呼出のうち学習率が非ゼロのグループがあった回は {total.get('nonzero_steps', 0):,} 回です。</p>")
    summary = []
    for label, prefix in (("全体", ""), ("t < 50", "lt50"), ("t < 100", "lt100"), ("t < 200", "lt200")):
        keys = ("optimizer_step", "nonzero_steps", "guardian_skip", "amp_skip", "unknown")
        summary.append([text(label), text(total.get(prefix or "presented", 0))] +
                       [text(total.get(f"{prefix}_{k}" if prefix else k, 0)) for k in keys])
    body += table(["範囲", "提示", "optimizer 呼出", "うち学習率非ゼロ", "Guardian 見送り", "AMP 見送り", "不明"],
                  summary, range(1, 7))
    body += ("<p class='sub'>t は画像に足すノイズの段階です。範囲は重複します。"
             "呼出には学習率ゼロの回も含みます。回数から重みの変化量や画質は判断できません。</p>")
    if data["promoted_epochs"]:
        body += "<p>平均を採用した epoch　" + "、".join(map(text, data["promoted_epochs"])) + "</p>"
    rows, rates = [], []
    for image in data["images"]:
        counts = image["counts"]
        label = f"D{image['dataset_index']} / #{image['image_index']}"
        row = [f"<span title='{text(image['image_id'])}'>{text(label)}</span>", text(image["bucket_reso"])]
        row.extend(text(counts.get(k, 0)) for k in ("presented", "optimizer_step", "guardian_skip", "amp_skip", "unknown",
                                                   "adjacent", "within_four", "lt100"))
        row.extend([f"{image['expected_low']:.1f}", text(counts.get("lt100_optimizer_step", 0)),
                    text(counts.get("lt100_nonzero_steps", 0))])
        rows.append(row)
        lr = image["lr_sum"]
        rates.append([text(label), text(image["image_id"]), text(counts.get("nonzero_steps", 0))] +
                     [number(lr.get(f"{component}_lr_{suffix}"))
                      for component in ("unet", "te1", "te2") for suffix in ("min", "max")])
    body += table(["画像", "解像度", "提示", "呼出", "Guardian", "AMP", "不明", "連続", "4回以内",
                   "t < 100 提示", "期待数", "t < 100 呼出", "うち学習率非ゼロ"], rows, range(2, 13))
    body += ("<p class='sub'>D は dataset 番号、# は画像キーの昇順で付けた番号です。Guardian と AMP は見送り回数。"
             "「4回以内」は直前の4提示に同じ画像があった回数で、連続を含みます。"
             "期待数は同じ epoch・dataset・解像度の中で t を無作為に割り当てた場合の平均です。</p>")
    lr_table = table(["画像", "画像ID", "非ゼロ呼出", "UNet 最小", "UNet 最大", "TE1 最小", "TE1 最大",
                      "TE2 最小", "TE2 最大"], rates, range(2, 9))
    body += details("画像IDと学習率の累計", "<p>呼出直前の学習率を部位別に集計。グループが複数なら各回の最小・最大をそれぞれ合計します。</p>" + lr_table)
    body += details("別の学習と画像順・t 順を照合する", table(["有効行の順番", "SHA-256"], [
        ["画像", text(data["image_order_sha256"])], ["t", text(data["timestep_order_sha256"])]
    ]))
    return panel("画像別の学習機会", body, "opportunity")


def render_body(report, notes, heatmaps=""):
    """Render visible sections, leaving numerical diagnostics and raw JSON intact."""
    diagnostics = report.get("diagnostics") or {}
    summary = lambda key: (report.get(key) or {}).get("summary") or {}
    pct = lambda value: f"{value * 100:.2f}%"
    dec = lambda value: f"{value:.4f}"
    score = diagnostics.get("score")
    body = f"<h1>LoRA Diagnostic Report</h1><p class='sub'>{text(report.get('base_name', '—'))} / {text(report.get('generated_at', '—'))}</p>"
    overall = f"<div class='overall'>総合診断：<span class='score {text(diagnostics.get('overall_class', 'info'))}'>"
    overall += text(diagnostics.get("overall_status", "情報不足"))
    overall += f"（{text(score)}点）" if score is not None else ""
    overall += "</span></div>"
    overall += cards([
        ("Grad しきい値超過率", summary("grad").get("threshold_exceeded_ratio"), pct, ""),
        ("Loss MA 低下率", summary("grad").get("loss_ma_drop_ratio"), pct, "開始・終了側の各15%を比較"),
        ("DQ Auto in-band比率", summary("dq").get("in_band_ratio"), pct, ""),
        ("最終 QuantErrRatioEMA", summary("dq").get("final_quant_err_ratio_ema"), dec,
         "ログ対象合算の学習ログ値" if len((report.get("dq") or {}).get("scope_rows") or {}) > 1 else "学習ログの記録値"),
        ("最終 RankSatP95", summary("rank").get("final_rank_sat_p95"), dec, ""),
    ])
    check_rows = []
    missing_checks = []
    labels = {"good": "良好", "warn": "注意", "bad": "要改善", "info": "情報"}
    for check in diagnostics.get("checks") or []:
        status = check.get("status", "info")
        value = check.get("value")
        if status == "info" and value in (None, "-", "—", ""):
            missing_checks.append(f"{check.get('name', '診断')}：{check.get('note', 'データ不足')}")
            continue
        note = re.sub(r"^(良好|注意|要改善)\s*", "", check.get("note") or "")
        if note.startswith("(") and note.endswith(")"):
            note = note[1:-1]
        check_rows.append([text(check.get("section", "")), text(check.get("name", "")), text(value if value is not None else "—"),
                           f"<span class='badge {text(status)}'>{text(labels.get(status, status))}</span>", text(note)])
    overall += table(["カテゴリ", "項目", "値", "判定", "メモ"], check_rows, (2,))
    overall += "<p class='sub'>判定は参考基準に基づく目安です。</p>"
    body += f"<section class='panel'>{overall}</section>"

    if missing_checks:
        body += details("算出できなかった診断項目", "<ul>" + "".join("<li>" + text(v) + "</li>" for v in missing_checks) + "</ul>")
    if report.get("inspection"):
        body += (Path(__file__).parent / "lora_report_assets" / "inspection.html").read_text(encoding="utf-8")
    body += render_adam_bound(report.get("adam_bound"), report.get("adam_adjustment"), report.get("adam_balance"))
    body += render_opportunity(report.get("opportunity"))
    body += render_settings(report.get("training_settings"))

    errors = [report.get(k) for k in ("lora_error", "lora_trend_error") if report.get(k)]
    if errors:
        body += "<div class='analysis-errors' role='status'><strong>解析に関する確認事項</strong>"
        for error in errors:
            short = str(error).split(":", 1)[0].split("：", 1)[0]
            body += f"<p>{text(short)}</p>"
        body += "</div>"

    descriptions = {
        "grad": "勾配・Lossの推移", "dq": "量子化指標の推移",
        "rank": "重み量とrank成分の広がりを確認します。",
        "group_loss": "グループ別Lossの推移", "lora_trend": "ブロック・層別の情報密度推移",
    }

    def chart_panel(section):
        charts = (report.get("charts") or {}).get(section) or []
        extra = heatmaps if section == "rank" else ""
        warnings = (report.get(section) or {}).get("warnings") or []
        if isinstance(warnings, str):
            warnings = [warnings]
        if not charts and not extra and not warnings:
            return ""
        description = descriptions.get(section)
        content = f"<p class='sub'>{text(description)}</p>" if description else ""
        if section == "dq":
            content += dq_context(report.get("dq") or {})
        if section == "dq_auto":
            monitor = (report.get("dq") or {}).get("auto_monitor") or {}
            content += "".join(f"<p class='sub'>{text(note)}</p>" for note in monitor.get("notes", []))
        if warnings:
            content += "<div class='analysis-errors'><strong>記録された確認事項</strong>" + "".join(f"<p>{text(w)}</p>" for w in warnings) + "</div>"
        if charts:
            axes = {str(c.get("x_label", "")).lower() for c in charts}
            axis = "横軸：epoch" if axes == {"epoch"} or section == "lora_trend" else (
                "横軸：step" if axes <= {"trainstep", "step", "global_step"} else "横軸：step／epoch（各グラフに表示）"
            )
            if any(c.get("markers") for c in charts):
                axis += "／縦線：epoch境界・イベント"
            content += f"<p class='axis-note'>{text(axis)}</p>"
        content += section_help(section, charts)
        # The allocation above is authoritative for spatial mul. Keep the raw
        # RangeMul chart in the disclosure, without a misleading uniform badge.
        spatial_mul = section == "dq" and len((report.get("dq") or {}).get("multiplier_counts") or []) > 1
        constants = "".join(constant_summary(c) for c in charts
                            if c.get("display_mode") == "constant" and not (spatial_mul and c.get("id") == "dq_range_mul"))
        if constants:
            content += f"<div class='constant-values'>{constants}</div>"
        content += f"<div id='charts-{text(section)}' class='chart-grid'></div>" + extra
        return panel(SECTION_NAMES.get(section, section.replace("_", " ").title()), content, f"section-{section}")

    for section in (report.get("charts") or {}):
        # The Adam cards already have anchors beside their own tables. Repeating
        # those IDs here creates empty panels below the diagnostic summary.
        if section not in ("lora_trend", "adam_bound", "adam_support", "adam_share"):
            body += chart_panel(section)
    if "rank" not in (report.get("charts") or {}) and heatmaps:
        body += chart_panel("rank")

    lora = report.get("lora") or {}
    lc = lora.get("summary_cards") or {}
    lora_body = cards([
        ("総ブロック数", lc.get("total_blocks"), lambda v: f"{v:,.0f}", ""),
        ("総パラメータ", lc.get("total_params"), lambda v: f"{v:,.0f}", "up/down重み合算"),
        ("情報密度中央値", lc.get("density_median"), dec, "重み統計から算出した指標"),
        ("RMS中央値", lc.get("rms_median"), dec, "重みの大きさ"),
        ("Entropy中央値", lc.get("entropy_median"), dec, "重み分布のエントロピー"),
        ("Sparsity中央値", lc.get("sparsity_median"), dec, "ゼロ値の割合"),
    ])
    for key, title, headers in [
        ("module_summary", "モジュール別統計", ["モジュール", "ブロック数", "総パラメータ", "情報密度平均", "情報密度中央値", "RMS中央値", "Entropy中央値"]),
        ("unet_block_summary", "UNetブロック別概要", ["UNetブロック", "LoRA数", "総パラメータ", "情報密度平均", "情報密度中央値", "RMS中央値"]),
    ]:
        rows = []
        for entry in lora.get(key) or []:
            values = [entry.get("block_count"), entry.get("total_params"), (entry.get("density") or {}).get("mean"),
                      (entry.get("density") or {}).get("median"), (entry.get("rms") or {}).get("median")]
            if key == "module_summary":
                values.append((entry.get("entropy_norm") or {}).get("median"))
            if not any(finite(v) for v in values):
                continue
            label = entry.get("module") if key == "module_summary" else entry.get("label")
            if key == "module_summary":
                label = {"unet": "UNet", "te1": "TE1 (Text Encoder 1)", "te2": "TE2 (Text Encoder 2)"}.get(label, label)
            elif label:
                label = re.sub(r"^input_blocks_", "Input ", label)
                label = re.sub(r"^output_blocks_", "Output ", label).replace("middle_block", "Middle Block")
            rows.append([text(label or "—")] + [text(f"{v:,.0f}" if index < 2 else f"{v:.4f}") if finite(v) else "—" for index, v in enumerate(values)])
        if rows:
            lora_body += f"<h3>{text(title)}</h3>" + table(headers, rows, range(1, len(headers)))
    body += panel("LoRA Checkpoint Analysis", lora_body, "section-lora")
    body += chart_panel("lora_trend")

    inputs = report["provenance"]["inputs"]
    status_rows = [[text(k), text(v["status"]), text(v.get("rows")), text(v.get("path") or "—"),
                    text(" / ".join(v.get("issues", [])))] for k, v in inputs.items()]
    body += details("入力ログの状態・観測範囲", table(["入力", "状態", "読取行", "ファイル", "確認事項"], status_rows))
    promote = report.get("promote") or {}
    if promote.get("rows"):
        rows = [[text(r.get(k)) for k in ("epoch","status","window","raw_proxy_loss","selected_proxy_loss",
                 "difference_percent","margin_ok","win_streak","promote_applied","optimizer_reset_applied")] for r in promote["rows"]]
        body += panel("Promoteの判定履歴", table(["Epoch","状態","窓","raw","候補","差 (%)","margin勝ち","連勝","採用","reset"], rows))
    errors = report.get("analysis_issues") or []
    if errors:
        body += details("解析時の確認事項", "<ul>" + "".join("<li>" + text(issue) + "</li>" for issue in errors) + "</ul>")
    return body


def heatmap_display_label(kind: str, label: str) -> str:
    if kind == "path":
        return {"down": "Down", "mid": "Mid", "up": "Up"}.get(label, label)
    if kind == "role":
        return {
            "to_q": "Q",
            "to_k": "K",
            "to_v": "V",
            "to_out": "Out",
            "ff": "FF",
            "other": "Other",
        }.get(label, label)
    return label


def heatmap_cell_style(value: Optional[float], max_value: Optional[float], *, fixed_max: Optional[float] = None) -> str:
    if value is None:
        return "background: #f8fafc; color: #94a3b8;"
    denom = fixed_max if fixed_max is not None else max_value
    if not denom or denom <= 0:
        ratio = 0.0
    else:
        ratio = max(0.0, min(1.0, value / denom))
    hue = 210 - int(22 * ratio)
    sat = 70
    light = 98 - int(34 * ratio)
    text_light = 18 if ratio >= 0.48 else 24
    return f"background: hsl({hue} {sat}% {light}%); color: hsl(217 33% {text_light}%);"


def render_rank_heatmap_card(
    title: str,
    subtitle: str,
    heatmap: Optional[Dict[str, Any]],
    *,
    fixed_max: Optional[float] = None,
) -> str:
    if not heatmap or not (heatmap.get("rows") or []):
        return ""
    role_labels = heatmap.get("role_labels") or []
    rows = heatmap.get("rows") or []
    max_value = heatmap.get("max_value")
    train_step = heatmap.get("TrainStep")
    epoch = heatmap.get("Epoch")
    header_cells = "".join(f"<th class='num'>{heatmap_display_label('role', label)}</th>" for label in role_labels)
    body_rows: List[str] = []
    for row in rows:
        cells_html: List[str] = []
        for cell in row.get("cells") or []:
            value = cell.get("value")
            text = fmt_float(value, 3) if value is not None else "-"
            style = heatmap_cell_style(value, max_value, fixed_max=fixed_max)
            cells_html.append(f"<td class='num heatmap-cell' style='{style}'>{text}</td>")
        body_rows.append(
            "<tr>"
            f"<th>{heatmap_display_label('path', row.get('label', '-'))}</th>"
            f"{''.join(cells_html)}"
            "</tr>"
        )
    caption_bits = []
    if epoch is not None:
        caption_bits.append(f"Epoch {epoch}")
    if train_step is not None:
        caption_bits.append(f"TrainStep {train_step}")
    caption = " / ".join(caption_bits)
    caption_html = f"<p class='sub' style='margin: 0 0 8px 0;'>{caption}</p>" if caption else ""
    return (
        "<div class='heatmap-card'>"
        f"<div class='chart-title'>{title}</div>"
        f"<div class='chart-subtitle'>{subtitle}</div>"
        f"{caption_html}"
        "<table class='heatmap-table'>"
        "<thead><tr><th></th>"
        f"{header_cells}"
        "</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )

def build_html(report):
    display_report, display_notes = prepare_display(report)
    report_json = json.dumps(sanitize_json(display_report), ensure_ascii=False).replace("</", "<\\/")
    heatmap_cards = []
    final_heatmaps = (report.get("rank") or {}).get("final_heatmaps") or {}
    for key, title, subtitle, fixed_max in [
        ("energy_share_per_param", "Final Energy Share Per Param Heatmap", "位置×役割ごとの正規化重み量シェア（合計1.0）", None),
        ("rank_sat_wmean", "Final RankSatWMean Heatmap", "位置×役割ごとのrank成分の広がり", 1.0),
    ]:
        heatmap = final_heatmaps.get(key)
        if heatmap and any(
            safe_float(cell.get("value")) is not None
            for row in heatmap.get("rows") or [] for cell in row.get("cells") or []
        ):
            heatmap_cards.append(render_rank_heatmap_card(title, subtitle, heatmap, fixed_max=fixed_max))
    heatmaps = "<div class='heatmap-grid'>" + "".join(heatmap_cards) + "</div>" if heatmap_cards else ""
    body_html = render_body(display_report, display_notes, heatmaps)

    assets = Path(__file__).parent / "lora_report_assets"
    template = (assets / "diagnostic.html").read_text(encoding="utf-8")
    identity = "".join(f'<meta name="{k}" content="{escape(str(report["provenance"][k]), quote=True)}">' for k in ("run_id","session_id","generation_id"))
    script = (assets / "adam.js").read_text(encoding="utf-8") if display_report.get("adam_adjustment") else ""
    if display_report.get("inspection"):
        script += "\n" + (assets / "inspection.js").read_text(encoding="utf-8")
    substitutions = {"IDENTITY": identity, "BODY_HTML": body_html, "REPORT_JSON": report_json, "ADAM_SCRIPT": script}
    return re.sub(r"@@(IDENTITY|BODY_HTML|REPORT_JSON|ADAM_SCRIPT)@@", lambda match: substitutions[match.group(1)], template)
