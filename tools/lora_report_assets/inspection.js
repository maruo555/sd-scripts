// Build the selection index from the existing gradient and Adam arrays, once per report.
function inspectionIndex(report) {
  const config = report.inspection, links = config.links;
  const nonfinite = new Set(config.nonfinite), initial = new Set(config.initial);
  const images = report.opportunity?.images || [];
  const byStep = new Map(), scopes = [];
  const rows = (report.grad?.rows || []).map((r, i) => {
    const scale = r.grad_scale ?? (config.unscaled ? 1 : null);
    const ratio = value => {
      if (!Number.isFinite(value) || value < 0 || !Number.isFinite(scale) || scale <= 0) return null;
      return Number.isFinite(value / scale) ? value / scale : null;
    };
    const g = ratio(r.grad_norm);
    let reason = '欠測';
    if (nonfinite.has(i)) reason = '非有限';
    else if (!(scale > 0)) reason = '倍率不明';
    return {epoch:r.epoch, batch:r.batch_index, g, reason, initial:initial.has(i),
      threshold:ratio(r.threshold), outcome:'unknown'};
  });
  for (let i = 0; i < links.attempt.length; i++) {
    const idx = links.grad_index[i];
    const row = idx == null ? {epoch:links.epoch[i]} : rows[idx];
    Object.assign(row, {step:links.attempt[i], call:links.call[i], outcome:links.outcome[i],
      lr:links.lr_nonzero[i], t:links.timestep[i], image:images[links.image[i]]});
    if (idx == null) rows.push(row);
    byStep.set(row.step, row);
  }

  // Invalid clocks and discontinuities have already been identified before
  // column projection. Never carry an earlier event through a break.
  for (const group of report.adam_adjustment?.groups || []) {
    if (!group.measured || !group.history) continue;
    const key = group.scope;
    scopes.push(key);
    const {beta, starts, invalid} = group.history;
    const first = new Set(starts), bad = new Set(invalid);
    const points = [];
    for (const epoch of group.epochs) {
      const s = epoch.samples;
      if (!s) continue;
      const hits = new Map(epoch.hits.map(hit => [hit.attempt_step, hit]));
      for (let i = 0; i < s.attempt_step.length; i++) {
        const step = s.attempt_step[i], call = s.optimizer_calls_after[i];
        const hit = hits.get(step), limit = s.share_limit ? s.share_limit[i] : epoch.share_limit;
        const p = {step, epoch:epoch.epoch, call, beta, eligible:s.share_eligible[i], hit:!!hit,
          observed:limit == null, value:hit ? hit.share_after : s.share_before[i], t:s.timestep?.[i]};
        if (bad.has(step)) p.error = '記録の不一致';
        else if (beta === 'mixed') p.error = 'β₂ が混在';
        points.push(p);
      }
    }
    points.sort((a,b) => a.step - b.step);
    let prev;
    for (const p of points) {
      let row = byStep.get(p.step);
      if (!row) {
        row = {step:p.step, epoch:p.epoch, call:p.call, t:p.t, fromAdam:true,
          outcome:p.error === '記録の不一致' ? 'unknown' : 'optimizer_step'};
        rows.push(row);
        byStep.set(row.step, row);
      }
      if (row.call !== p.call || row.epoch !== p.epoch || row.outcome !== 'optimizer_step') {
        p.error = '記録の不一致';
        // Another encoder can supply a conflicting clock even without opportunity.csv.
        if (row.fromAdam) {
          row.outcome = 'unknown';
          for (const other of scopes) if (row[other]) row[other].error = p.error;
        }
      }
      row[key] = p;
      if (prev && !prev.error && !p.error && !first.has(p.step)) prev.next = p;
      else if (prev) prev.interrupted = true;
      prev = p;
    }
  }
  return {rows, byStep, scopes};
}

// Linear in the recorded suffix of a single selected call. +200 sorting
// uses at most 200 factors per eligible row, cached only on demand.
function inspectionShare(point, lag) {
  if (!point || point.error) return null;
  if (lag === 0) return point.value;
  if (lag === 200 && point.at200 !== undefined) return point.at200;
  let value = point.value, p = point;
  for (let i = 0; i < lag; i++) {
    p = p.next;
    if (!p || p.error) { value = null; break; }
    value *= 1 - p.value;
  }
  if (lag === 200) point.at200 = value;
  return value;
}

function inspectionCurve(point) {
  if (!point || point.error) return null;
  const points = [point], values = [point.value];
  let p = point;
  while (p.next && !p.next.error) {
    p = p.next;
    values.push(values[values.length-1] * (1 - p.value));
    points.push(p);
  }
  return {points, values, interrupted:!!(p.interrupted || p.next)};
}

(function mountInspection(report) {
  const el = id => document.getElementById('inspect-' + id);
  const root = document.getElementById('inspection');
  if (!root || !report.inspection) return;
  const {rows, byStep, scopes} = inspectionIndex(report);
  const config = report.inspection;
  const filter = el('filter'), sort = el('sort'), epoch = el('epoch'), history = el('history');
  const pageSize = 10;
  let chosen, sameImage, results = [], offset = 0, curves = [], range, position, chart;
  const number = n => n.toLocaleString('ja-JP');
  const gText = g => finite(g) ? Number(g.toPrecision(5)).toString() : '—';
  const percent = v => !finite(v) ? '—' : v > 0 && v < .00005 ? '＜0.01%' : (100*v).toFixed(2) + '%';
  const resultText = x => x.outcome === 'optimizer_step' ? (x.lr === false ? '呼出・LR 0' : '呼出')
    : x.outcome === 'guardian_skip' ? 'Guardian 見送り' : x.outcome === 'amp_skip' ? 'AMP 見送り' : '不明';
  const stepText = x => finite(x.step) ? String(x.step) : 'E' + x.epoch + ' / B' + x.batch;
  const imageName = x => x.image ? 'D' + x.image.dataset_index + ' / #' + x.image.image_index : '—';
  const teName = key => key.toUpperCase();
  const tableCell = (row, value, tag = 'td') => {
    const cell = document.createElement(tag);
    cell.textContent = value;
    row.appendChild(cell);
    return cell;
  };
  const link = (label, action) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.addEventListener('click', action);
    return button;
  };
  const count = label => rows.filter(x => x.outcome === label).length;
  const summary = ['Adam 呼出 ' + number(count('optimizer_step')) + '件',
    'Guardian 見送り ' + number(count('guardian_skip')) + '件', 'AMP 見送り ' + number(count('amp_skip')) + '件'];
  if (config.unmatched) summary.push('提示未照合の勾配 ' + number(config.unmatched) + '件');
  if (config.ambiguous) summary.push('座標不明・重複の画像別ログ ' + number(config.ambiguous) + '件');
  if (report.grad?.ambiguous) summary.push('座標不明・重複の勾配 ' + number(report.grad.ambiguous) + '件');
  if (!report.grad?.rows?.length) summary.push('勾配ログなし');
  if (!scopes.length) summary.push('③の記録なし');
  if (['opportunity','gradient','adam_adjustment'].some(k => {
    const s = report.provenance?.inputs?.[k]?.status;
    return s && s !== 'complete' && s !== 'disabled';
  })) summary.push('一部の記録だけを集計');
  el('summary').textContent = summary.join('　');

  const epochs = [...new Set(rows.map(x => x.epoch))].sort((a,b) => a-b);
  epoch.replaceChildren(new Option('全期間',''), ...epochs.map(e => new Option('E' + e,e)));
  el('jump').hidden = !byStep.size;
  if (!count('optimizer_step')) filter.value = 'all';
  for (const key of scopes) {
    sort.add(new Option(teName(key) + ' 直後順',key));
    sort.add(new Option(teName(key) + ' ＋200順',key + '-200'));
  }
  const hasG = rows.some(x => finite(x.g));
  // Keep a gap or a truncated input distinct from an observed end of training.
  const incomplete = report.provenance?.inputs?.adam_adjustment?.status !== 'complete'
    || report.provenance?.run_status !== 'completed';
  sort.options[0].disabled = !hasG;
  if (!hasG) sort.value = 'time';
  function reset() {
    sameImage = null;
    epoch.value = '';
    filter.value = 'all';
    sort.value = hasG ? 'g' : 'time';
  }
  function jumpTo(x) {
    reset();
    query(x);
    el('title').focus({preventScroll:true});
    el('selection').scrollIntoView({block:'nearest'});
  }
  function query(target) {
    const [key, horizon] = sort.value.split('-');
    const byTE = scopes.includes(key);
    if (byTE) filter.value = 'optimizer_step';
    const matches = rows.filter(x =>
      (!epoch.value || x.epoch === Number(epoch.value)) && (!sameImage || x.image === sameImage)
      && (filter.value === 'all' || (filter.value === 'zero' ? x.outcome === 'optimizer_step' && x.lr === false
        : filter.value === x.outcome)));
    const value = x => byTE ? inspectionShare(x[key], Number(horizon || 0)) : x.g;
    results = byTE ? matches.filter(x => x[key]?.eligible && finite(value(x))) : matches.slice();
    const time = (a,b) => a.epoch - b.epoch || (a.step ?? Infinity) - (b.step ?? Infinity) || a.batch - b.batch;
    results.sort((a,b) => (key !== 'time' && ((value(b) ?? -1) - (value(a) ?? -1))) || time(a,b));
    let text = number(results.length) + '件';
    if (sameImage) text += '　画像 #' + sameImage.image_index + ' に限定';
    if (byTE) text += '　判定対象外・追跡不足など ' + number(matches.length-results.length) + '件を除外';
    else {
      const missing = results.filter(x => !finite(x.g)).length;
      if (missing) text += '　G の順位外 ' + number(missing) + '件（非有限・欠測など）';
    }
    el('count').textContent = text;
    const headings = ['提示','画像','t','G','処理',...scopes.map(k => teName(k) + (horizon ? ' ＋200' : ' 直後'))];
    const head = document.createElement('tr');
    headings.forEach(label => tableCell(head,label,'th'));
    el('head').replaceChildren(head);
    const index = target ? results.indexOf(target) : 0;
    showPage(Math.max(0,index));
  }

  function showPage(index) {
    offset = Math.floor(index/pageSize)*pageSize;
    const end = Math.min(offset + pageSize,results.length);
    el('prev').disabled = offset === 0;
    el('next').disabled = end >= results.length;
    el('page').textContent = end ? number(offset+1) + '〜' + number(end) + ' / ' + number(results.length) : '該当なし';
    const body = el('list');
    body.replaceChildren();
    for (let i=offset;i<end;i++) {
      const x = results[i], tr = body.insertRow();
      const button = link(stepText(x), () => {
        select(i);
        if (window.innerWidth <= 1100) el('selection').scrollIntoView({block:'start'});
      });
      tr.insertCell().appendChild(button);
      tableCell(tr,imageName(x));
      tableCell(tr,x.t ?? '—');
      tableCell(tr,finite(x.g) ? gText(x.g) : x.reason || '欠測');
      tableCell(tr,resultText(x));
      for (const key of scopes) tableCell(tr,percent(inspectionShare(x[key], sort.value.endsWith('-200') ? 200 : 0)));
    }
    select(index);
  }


  function compare(x) {
    el('controls').hidden = !x.image || !finite(x.t);
    if (el('controls').hidden) return;
    const band = Math.floor(x.t/100)*100;
    const pool = rows.filter(y => y !== x && y.image && y.outcome === 'optimizer_step' && y.lr === true
      && finite(y.g) && y.t >= band && y.t < band + 100 && finite(y.t)).sort((a,b) => a.g - b.g);
    const same = pool.filter(y => y.image === x.image);
    const n = same.length, local = same.filter(y => y.epoch === x.epoch).length;
    const a = el('similar');
    a.textContent = '同じ画像・t ' + band + '〜' + (band+99) + ' は ' + number(n) + '件（同じ epoch は ' + local + '件）';
    if (n) {
      const median = (same[Math.floor((n-1)/2)].g + same[Math.floor(n/2)].g)/2;
      a.append('　中央値 ' + gText(median) + '　', link('最大 ' + gText(same[n-1].g) + ' を見る', () => jumpTo(same[n-1])));
    }
    const peers = pool.filter(y => y.epoch === x.epoch && y.image.dataset_index === x.image.dataset_index
      && x.image.bucket_reso && x.image.bucket_reso === y.image.bucket_reso);
    const mid = peers[Math.floor((peers.length-1)/2)];
    const b = el('control');
    b.textContent = '同じ epoch・解像度・t 帯（他画像を含む）は ' + number(peers.length) + '件　';
    if (mid) b.append(link('中央の例 ' + mid.step + '提示目　G ' + gText(mid.g), () => jumpTo(mid)));
  }

  function select(i) {
    chosen = results[i];
    const x = chosen;
    const list = el('list').rows;
    for (let j=0;j<list.length;j++) {
      list[j].classList.toggle('selected',j === i-offset);
      list[j].querySelector('button').setAttribute('aria-pressed',String(j === i-offset));
    }
    el('step').setCustomValidity('');
    el('step').value = x?.step ?? '';
    el('selection').hidden = !x;
    if (!x) return;
    el('title').textContent = x.step ? x.step + '提示目' : 'E' + x.epoch + '・batch ' + x.batch;
    const meta = ['E' + x.epoch, resultText(x)];
    if (x.outcome === 'optimizer_step' && finite(x.call)) meta.push('Adam ' + number(x.call) + '回目');
    if (x.initial) meta.push('Guardian 初期しきい値');
    if (x.image) meta.push(imageName(x), x.image.bucket_reso || '解像度不明', x.image.image_id);
    if (finite(x.t)) meta.push('t = ' + x.t);
    el('meta').textContent = meta.join('　');
    const labels = ['G ' + (finite(x.g) ? gText(x.g) : x.reason || '欠測')];
    if (finite(x.threshold)) labels.push('換算しきい値 ' + gText(x.threshold));
    if (sort.value !== 'time' && (sort.value !== 'g' || finite(x.g))) {
      labels.push('一覧内 ' + number(i+1) + '位');
    }
    el('measure').textContent = labels.join('　');
    const skip = ['guardian_skip','amp_skip'].includes(x.outcome);
    const scatter = el('scatter');
    const firstKey = scopes.find(k => x[k] && x[k].error !== '記録の不一致');
    const canSkip = skip && scopes.find(k => report.adam_adjustment.groups.find(g => g.scope === k)
      ?.epochs.some(e => e.epoch === x.epoch && e.samples));
    scatter.hidden = !firstKey && !canSkip;
    scatter.onclick = () => root.dispatchEvent(new CustomEvent('show-adam', {detail:{step:x.step, scope:firstKey || canSkip}}));
    const notes = [];
    curves = [];
    for (const key of scopes) {
      const p = x[key];
      if (!p || p.error) {
        if (!skip) notes.push(teName(key) + ' ' + (p?.error || '未照合'));
        continue;
      }
      const state = p.observed ? '観測のみ' : p.hit ? '制限発動' : p.eligible ? '発動なし' : '判定対象外';
      notes.push(teName(key) + ' ' + state + (p.beta === 'unknown' ? '（β₂ 未確認）' : ''));
      const curve = inspectionCurve(p);
      curves.push({key,...curve});
    }
    if (skip) notes.push('見送りのため、この回の分は履歴に加わりません。');
    else if (!scopes.length) notes.push('この学習では③の記録がありません。');
    else if (!x.step) notes.push('提示番号を照合できません。');
    if (curves.some(c => c.interrupted)) notes.push('履歴の途切れまたは対象変更までを表示します。');
    el('note').textContent = notes.join('　');
    el('series').hidden = !curves.length;
    if (curves.length) {
      const times = el('times');
      times.replaceChildren();
      for (const c of curves) {
        const tr = times.insertRow();
        tableCell(tr,teName(c.key));
        for (const lag of [0,32,200]) tableCell(tr, c.values.length > lag ? percent(c.values[lag]) : '記録不足');
        for (const limit of [.5,.1]) {
          const j = c.values.findIndex(v => v < limit);
          const cell = tableCell(tr, j === 0 ? '初めから' : j < 0 ? (c.interrupted || incomplete ? '記録不足' : '未到達') : '＋' + number(j));
          if (j > 0) {
            const pt = c.points[j];
            cell.append(document.createElement('br'), 'E' + pt.epoch + '・' + pt.step + '提示');
          }
        }
      }
      position = 200;
      plot();
    }
    compare(x);
  }


  const canvas = el('chart'), slider = el('lag');
  function readLag(k) {
    position = Math.max(0, Math.min(range, Math.round(k)));
    slider.value = position;
    const value = [position ? '＋' + number(position) + '回' : '直後'];
    const marks = chart.epochs.slice();
    for (const c of curves) {
      const pt = c.points[position];
      value.push(teName(c.key) + ' ' + (pt ? percent(c.values[position]) + '（E' + pt.epoch + '・' + pt.step + '提示）' : '記録不足'));
    }
    marks.push({x:position});
    chart.markers = marks;
    el('value').textContent = value.join('　');
    slider.setAttribute('aria-valuetext',el('value').textContent);
    drawChart(canvas,chart);
  }
  function plot() {
    if (!chosen || !curves.length || !history.open) return;
    const longest = curves.reduce((a,b) => a.values.length >= b.values.length ? a : b);
    range = Math.min(longest.values.length-1, Number(el('span').value) || Infinity);
    slider.max = range;
    slider.disabled = !range;
    const epochs = [];
    for (let i=1;i<=range;i++) {
      if (longest.points[i].epoch !== longest.points[i-1].epoch) epochs.push({x:i,label:'E'+longest.points[i].epoch});
    }
    const series = curves.map(c => ({name:teName(c.key) + ' (%)', color:c.key === 'te1' ? '#0f766e' : '#6830a6',
      dashed:c.key === 'te2', y:c.values.slice(0,range+1).map(x => 100*x)}));
    chart = {id:'adam_share_history', x:Array.from({length:range+1}, (_,i) => i), series,
      epochs, x_min_fixed:0, x_max_fixed:Math.max(1,range), y_min_fixed:0, y_max_fixed:100, y_tick_step:25};
    readLag(position);
  }
  el('jump').onsubmit = event => {
    event.preventDefault();
    const input = el('step');
    const x = byStep.get(input.valueAsNumber);
    if (x) jumpTo(x);
    else {
      input.setCustomValidity('照合できる提示番号がありません');
      input.reportValidity();
    }
  };
  el('step').oninput = () => el('step').setCustomValidity('');
  el('image').onclick = () => {
    reset();
    sameImage = chosen.image;
    query(chosen);
    el('count').scrollIntoView({block:'nearest'});
  };
  el('reset').onclick = () => { reset(); query(); };
  el('prev').onclick = () => showPage(offset-pageSize);
  el('next').onclick = () => showPage(offset+pageSize);
  filter.onchange = () => {
    if (filter.value !== 'optimizer_step' && sort.value.startsWith('te')) sort.value = hasG ? 'g' : 'time';
    query();
  };
  sort.onchange = epoch.onchange = () => query();
  el('span').onchange = plot;
  slider.oninput = () => readLag(slider.valueAsNumber);
  canvas.onclick = e => { if (canvas.dataX) readLag(canvas.dataX(e)); };
  history.ontoggle = plot;
  window.addEventListener('resize', plot);
  root.addEventListener('show-inspection', event => {
    const row = byStep.get(event.detail.step);
    if (row) jumpTo(row);
  });
  query();
})(reportData);
