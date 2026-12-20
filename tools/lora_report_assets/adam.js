// Per-attempt inspection. No fetches or external chart runtime are needed.
(function mountAdamDetail(data) {
  const el = id => document.getElementById('adam-' + id);
  if (!data || !el('detail')) return;
  const groups = data.groups.filter(g => g.measured > 0);
  const scope = el('scope'), epoch = el('epoch'), canvas = el('points');
  const pct = v => finite(v) ? (100 * v).toFixed(4) + '%' : '—';
  const factor = v => finite(v) ? '×' + Number(v.toPrecision(6)) : '—';
  let epochs, points, chart, selected;
  let byAttempt, around, inspected, start, end, lastAttempt;
  const nearby = el('nearby');

  function inspect(x) {
    inspected = Math.max(start, Math.min(end, x));
    const p = byAttempt.get(inspected);
    const values = ['提示 ' + inspected];
    if (!p) values.push('記録なし');
    else if (p.skip) values.push(p.skip === 'guardian_skip' ? 'Guardian 見送り' : 'AMP 見送り');
    else {
      if (finite(p.timestep)) values.push('timestep ' + p.timestep);
      values.push('占有率 ' + pct(p.before));
      if (p.hit) values.push('占有率制限が発動');
      const count = n => finite(n) ? n.toLocaleString('ja-JP') : '—';
      values.push('超過 ' + count(p.over), 'うち直前にmだけ残存 ' + count(p.prior), '最大 ' + factor(p.ratio));
      if (finite(p.changed)) values.push('継続補助で変化 ' + count(p.changed), 'うち継続 ' + count(p.continued));
    }
    el('nearby-value').textContent = values.join('　');
    const anchor = points[selected].x;
    around.markers = [{x: anchor}];
    if (inspected !== anchor) around.markers.push({x: inspected, label: String(inspected)});
    drawChart(nearby, around);
  }

  function renderWindow(center) {
    if (el('window').hidden) return;
    start = Math.max(1, center - 10);
    end = Math.min(lastAttempt, center + 20);
    const x = Array.from({length: end - start + 1}, (_, i) => start + i);
    const series = [
      ['over', '上限超過', '#b45309'], ['changed', '継続補助で変化', '#0f766e'], ['continued', 'うち継続', '#2563eb'],
    ].map(([key, name, color]) => ({name, color, y: x.map(k => byAttempt.get(k)?.[key] ?? null)}))
      .filter(s => s.y.some(finite));
    around = {id: 'adam_nearby', x, series, y_min_fixed: 0, y_tick_nice_integer: true,
      marker_color: '#475569', x_min_fixed: start, x_max_fixed: end};
    inspect(center);
  }

  function read(i) {
    selected = Math.max(0, Math.min(points.length - 1, i));
    const p = points[selected];
    const label = ['提示 ' + p.x];
    if (p.skip) {
      label.push(p.skip === 'guardian_skip' ? 'Guardian 見送り' : 'AMP 見送り');
    } else {
      const status = !p.eligible ? (p.clock <= 16 ? '最初の16更新' : '履歴なし')
        : p.hit ? '発動' : p.limit == null ? '観測のみ' : '発動なし';
      label.push('Adam呼出 ' + p.call, status, '判定前 ' + pct(p.before));
      if (finite(p.limit)) label.push('設定 ' + pct(p.limit), '適用後 ' + pct(p.after), '勾配 ' + factor(p.scale));
    }
    el('reading').textContent = label.join('　');
    chart.markers = [{x: p.x}];
    drawChart(canvas, chart);
    renderWindow(p.x);
  }

  function renderTable(ranked) {
    const tbody = el('events');
    tbody.replaceChildren();
    ranked.forEach((p, index) => {
      if (index >= 5 && !p.hit) return;
      const row = tbody.insertRow();
      row.insertCell().textContent = (index + 1) + '位' + (p.hit ? ' ・発動' : '');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = String(p.x);
      button.addEventListener('click', () => read(p.index));
      row.insertCell().appendChild(button);
      [p.call, pct(p.before), pct(p.after), factor(p.scale)].forEach(v => row.insertCell().textContent = v);
    });
    if (!ranked.length) {
      const cell = tbody.insertRow().insertCell();
      cell.colSpan = 6;
      cell.textContent = 'このepochには判定対象の更新がありません。';
    }
  }

  function epochPoints(e) {
    const s = e.samples;
    const hits = new Map(e.hits.map(h => [h.attempt_step, h]));
    const items = s.attempt_step.map((x, i) => {
      const hit = hits.get(x), before = s.share_before[i];
      const limit = s.share_limit ? s.share_limit[i] : e.share_limit;
      return {x, call: s.optimizer_calls_after[i], clock: s.share_min_step[i], eligible: s.share_eligible[i],
        over: s.over_count?.[i], prior: s.prior_m_only_codes?.[i], ratio: s.max_ratio?.[i],
        changed: s.support_changed?.[i], continued: s.support_continued?.[i], timestep: s.timestep?.[i],
        before, limit, hit, after: hit ? hit.share_after : finite(limit) ? before : null,
        scale: hit ? hit.gradient_factor : finite(limit) ? 1 : null};
    });
    for (const [x, skip] of data.skips[e.epoch] || []) items.push({x, skip});
    items.sort((a, b) => a.x - b.x);
    items.forEach((p, i) => p.index = i);
    return items;
  }

  function renderEpoch() {
    const e = epochs[epoch.selectedIndex];
    points = e.items;
    const targets = [['largest', 'ratio'], ['most', 'changed']];
    for (const [id, key] of targets) {
      const valid = points.filter(p => finite(p[key]));
      const button = el(id);
      button.hidden = !valid.length;
      if (valid.length) {
        const peak = valid.reduce((a, b) => a[key] >= b[key] ? a : b);
        button.onclick = () => read(peak.index);
      }
    }
    el('window').hidden = !points.some(p => finite(p.over) || finite(p.changed));
    const ranked = points.filter(p => p.eligible).sort((a, b) => b.before - a.before || a.x - b.x);
    const series = [];
    const dots = (items, name, color, ordinate, symbol, radius = 2) => {
      if (!items.length) return;
      series.push({name, color, x: items.map(p => p.x), y: items.map(ordinate), points_only: true, symbol, radius});
    };
    if (finite(e.share_limit)) {
      const limit = 100 * e.share_limit;
      series.push({name: '設定 ' + Number(limit.toFixed(5)) + '%', color: '#a3490b', dashed: true,
        x: [points[0].x, points[points.length - 1].x], y: [limit, limit]});
    }
    dots(ranked, '判定前', '#0f766e', p => 100 * p.before);
    dots(points.filter(p => !p.skip && !p.eligible), '判定対象外', '#778597', p => 100 * p.before);
    dots(points.filter(p => p.hit), '発動前', '#c2410c', p => 100 * p.before, 'dot', 4);
    dots(points.filter(p => p.hit), '発動後', '#2454c5', p => 100 * p.after, 'square');
    dots(points.filter(p => p.skip), '見送り', '#64748b', () => 0, 'cross');
    chart = {series, y_min_fixed: 0, y_max_fixed: 100, y_tick_step: 25, legend_max_rows: 4, marker_color: '#334155'};
    const count = e.mixed_limits ? '設定混在' : e.share_limit == null ? '観測のみ' : '発動 ' + e.interventions + '回';
    el('description').textContent = ['計測 ' + e.measured + '回', '判定対象 ' + e.eligible + '回', count,
      '対象の最大 ' + pct(ranked[0]?.before)].join('　');
    renderTable(ranked);
    read(ranked[0]?.index ?? 0);
  }

  function renderScope() {
    const previous = epoch.value;
    epochs = groups[scope.selectedIndex].epochs.filter(e => e.samples).map(e => ({...e, items: epochPoints(e)}));
    byAttempt = new Map();
    lastAttempt = 0;
    for (const e of epochs) for (const p of e.items) {
      byAttempt.set(p.x, p);
      lastAttempt = Math.max(lastAttempt, p.x);
    }
    epoch.replaceChildren(...epochs.map(e => new Option(e.epoch + (e.interventions ? ' ・発動あり' : ''), e.epoch)));
    if (epochs.some(e => String(e.epoch) === previous)) epoch.value = previous;
    el('peak').disabled = !epochs.some(e => e.eligible);
    renderEpoch();
  }

  function pointAt(event) {
    if (!canvas.dataX) return;
    const x = canvas.dataX(event);
    let lo = 0, hi = points.length - 1;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (points[mid].x < x) lo = mid + 1;
      else hi = mid;
    }
    const closest = lo && x - points[lo - 1].x < points[lo].x - x ? lo - 1 : lo;
    if (closest !== selected) read(closest);
  }

  scope.replaceChildren(...groups.map(g => new Option(g.scope.toUpperCase(), g.scope)));
  scope.addEventListener('change', renderScope);
  epoch.addEventListener('change', renderEpoch);
  el('peak').addEventListener('click', () => {
    const choice = epochs.filter(e => e.eligible).reduce((a, b) => a.share_peak >= b.share_peak ? a : b);
    epoch.value = String(choice.epoch);
    renderEpoch();
  });
  canvas.addEventListener('pointermove', pointAt);
  canvas.addEventListener('pointerdown', pointAt);
  canvas.addEventListener('keydown', e => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    read(selected + (e.key === 'ArrowLeft' ? -1 : 1));
  });
  const inspectAt = e => {
    if (!nearby.dataX) return;
    const x = Math.round(nearby.dataX(e));
    if (x !== inspected) inspect(x);
  };
  nearby.addEventListener('pointermove', inspectAt);
  nearby.addEventListener('pointerdown', inspectAt);
  nearby.addEventListener('keydown', e => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    inspect(inspected + (e.key === 'ArrowLeft' ? -1 : 1));
  });
  window.addEventListener('resize', () => {
    drawChart(canvas, chart);
    if (!el('window').hidden) drawChart(nearby, around);
  });
  const inspection = document.getElementById('inspection');
  if (inspection) {
    el('inspect').hidden = false;
    el('inspect').onclick = () => {
      inspection.dispatchEvent(new CustomEvent('show-inspection', {detail:{step:points[selected].x}}));
    };
    inspection.addEventListener('show-adam', event => {
      const {step, scope:key} = event.detail;
      scope.value = key;
      renderScope();
      const p = byAttempt.get(step);
      if (!p) return;
      epoch.selectedIndex = epochs.findIndex(e => e.items.includes(p));
      renderEpoch();
      read(p.index);
      canvas.focus({preventScroll:true});
      el('detail').scrollIntoView({block:'start'});
    });
  }
  renderScope();
})(reportData.adam_adjustment);
