/* Detonation Chamber — Sample analysis page.
   Mirrors the "Sample analysis" tab and sidebar of src/dashboard/app.py, using
   data exported by src/dashboard/export_website_samples.py into website/data/. */
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (s) => document.querySelector(s);
  const EVENT_TYPES = ['process_create', 'file_create', 'file_modify', 'file_delete', 'registry_set', 'registry_delete'];
  // Six-slot categorical order, validated for CVD on #14161c (dark surface).
  const EVENT_COLORS = { process_create: '#d6861a', file_create: '#1fa7e0', file_modify: '#e5506c', file_delete: '#2a9c82', registry_set: '#8f74f0', registry_delete: '#a89a2e' };
  const EVENT_NAMES = { process_create: 'Process create', file_create: 'File create', file_modify: 'File modify', file_delete: 'File delete', registry_set: 'Registry set', registry_delete: 'Registry delete' };
  const MACHINES = { 332: 'x86 (0x14c)', 34404: 'x64 (0x8664)', 452: 'ARM (0x1c4)', 43620: 'ARM64 (0xaa64)' };

  let data = null, filter = 'all', current = null, eventsReq = 0;

  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (n) => (n == null ? '—' : Number(n).toLocaleString('en-US'));
  const short = (h) => h.slice(0, 12) + '…' + h.slice(-8);

  /* ---------- SVG + tooltip helpers (same look as the overview charts) ---------- */
  function svg(w, h) { const s = document.createElementNS(NS, 'svg'); s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.setAttribute('role', 'img'); return s; }
  function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v); if (parent) parent.appendChild(e); return e; }
  function text(p, x, y, str, cls, anchor = 'start') { const t = el('text', { x, y, class: cls, 'text-anchor': anchor, 'dominant-baseline': 'middle' }, p); t.textContent = str; return t; }
  function barH(x, y, w, h, r = 4) { r = Math.min(r, w, h / 2); if (w <= 0) return ''; return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`; }
  const tip = $('#tip');
  const row = (k, v, color) => `<div class="row"><span>${color ? `<i class="sw" style="background:${color}"></i>` : ''}${esc(k)}</span><span>${esc(v)}</span></div>`;
  function place(e) {
    const pad = 14, r = tip.getBoundingClientRect();
    let x = e.clientX + pad, y = e.clientY + pad;
    if (x + r.width > innerWidth - 8) x = e.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = e.clientY - r.height - pad;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function bindTip(node, html, chartEl) {
    node.addEventListener('pointerenter', (e) => { tip.innerHTML = html; tip.classList.add('on'); place(e); chartEl.classList.add('dim'); node.classList.add('hot'); });
    node.addEventListener('pointermove', place);
    node.addEventListener('pointerleave', () => { tip.classList.remove('on'); chartEl.classList.remove('dim'); node.classList.remove('hot'); });
  }
  function table(id, head, rows) {
    $(id).innerHTML = `<thead><tr>${head.map((h) => `<th class="${h.num ? 'num' : ''}">${h.label}</th>`).join('')}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td class="${head[i].num ? 'num' : ''}">${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
  }

  /* Horizontal bar chart: one bar per category, values labelled at the bar end. */
  function hbars(host, items) {
    host.innerHTML = '';
    const W = Math.max(300, host.clientWidth || 520), rowH = 30, labW = 118, top = 4, H = top + items.length * rowH + 4;
    const max = Math.max(1, ...items.map((d) => d.value));
    const plotW = W - labW - 56;
    const s = svg(W, H);
    items.forEach((d, i) => {
      const y = top + i * rowH, bh = 14, by = y + (rowH - bh) / 2;
      text(s, 0, y + rowH / 2, d.label, 'cat-label');
      el('rect', { x: labW, y: by, width: plotW, height: bh, rx: 4, fill: '#1a1d25' }, s);
      const w = (d.value / max) * plotW;
      if (w > 0) el('path', { d: barH(labW, by, Math.max(w, 2), bh), fill: d.color, class: 'mark' }, s);
      text(s, labW + Math.max(w, 0) + 8, y + rowH / 2, fmt(d.value), 'val-label');
      const hit = el('rect', { x: 0, y, width: W, height: rowH, fill: 'transparent', class: 'mark' }, s);
      bindTip(hit, `<b>${esc(d.label)}</b>${row('Count', fmt(d.value), d.color)}`, host);
    });
    host.appendChild(s);
  }

  /* Cumulative line chart over the 10/30/60/180 s windows, one line per event type. */
  function timeline(host, windows) {
    host.innerHTML = '';
    const ts = Object.keys(windows).map(Number).sort((a, b) => a - b);
    const W = Math.max(420, host.clientWidth || 900), H = 260, L = 52, R = 24, T = 14, B = 34;
    const max = Math.max(1, ...ts.flatMap((t) => EVENT_TYPES.map((k) => windows[t][k] || 0)));
    const nice = (() => { const p = 10 ** Math.floor(Math.log10(max)); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= max) return m * p; return 10 * p; })();
    const x = (t) => L + (ts.indexOf(t) / Math.max(1, ts.length - 1)) * (W - L - R);
    const y = (v) => T + (1 - v / nice) * (H - T - B);
    const s = svg(W, H);
    for (let i = 0; i <= 4; i++) {
      const v = (nice / 4) * i;
      el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'grid-line' }, s);
      text(s, L - 10, y(v), fmt(Math.round(v)), 'axis-label', 'end');
    }
    ts.forEach((t) => text(s, x(t), H - 12, `${t} s`, 'axis-label', 'middle'));
    EVENT_TYPES.forEach((k) => {
      const pts = ts.map((t) => [x(t), y(windows[t][k] || 0)]);
      el('path', { d: 'M' + pts.map((p) => p.join(',')).join('L'), fill: 'none', stroke: EVENT_COLORS[k], 'stroke-width': 2, 'stroke-linejoin': 'round', class: 'mark' }, s);
      pts.forEach(([px, py]) => el('circle', { cx: px, cy: py, r: 4, fill: EVENT_COLORS[k], stroke: '#14161c', 'stroke-width': 2, class: 'mark' }, s));
    });
    // Crosshair + tooltip per window column.
    const cross = el('line', { y1: T, y2: H - B, stroke: '#6b7282', 'stroke-dasharray': '3 3', opacity: 0 }, s);
    ts.forEach((t, i) => {
      const half = (W - L - R) / Math.max(1, ts.length - 1) / 2;
      const hit = el('rect', { x: x(t) - (i ? half : 20), y: T, width: (i ? half : 20) + (i < ts.length - 1 ? half : 20), height: H - T - B, fill: 'transparent' }, s);
      const html = `<b>By ${t} seconds</b>` + EVENT_TYPES.map((k) => row(EVENT_NAMES[k], fmt(windows[t][k] || 0), EVENT_COLORS[k])).join('');
      hit.addEventListener('pointerenter', (e) => { cross.setAttribute('x1', x(t)); cross.setAttribute('x2', x(t)); cross.setAttribute('opacity', 1); tip.innerHTML = html; tip.classList.add('on'); place(e); });
      hit.addEventListener('pointermove', place);
      hit.addEventListener('pointerleave', () => { cross.setAttribute('opacity', 0); tip.classList.remove('on'); });
    });
    host.appendChild(s);
  }

  /* ---------- Sidebar: label filter + executable dropdown (like the dashboard) ---------- */
  function visible() {
    return data.samples.filter((s) => filter === 'all' || (filter === 'malware') === (s.is_malware === 1));
  }
  function renderList() {
    const sel = $('#saSelect'), items = visible();
    sel.disabled = !items.length;
    if (!items.length) { sel.innerHTML = '<option>No matching samples</option>'; return; }
    sel.innerHTML = items.map((s) => `<option value="${s.sha256}">${s.sha256.slice(0, 10)}…${s.sha256.slice(-6)} · ${esc(s.class_label)}</option>`).join('');
    if (!current || !items.some((s) => s.sha256 === current.sha256)) select(items[0].sha256);
    else sel.value = current.sha256;
  }
  function select(sha) {
    const s = data.samples.find((x) => x.sha256 === sha);
    if (!s) return;
    current = s;
    $('#saSelect').value = sha;
    $('#saPicked').innerHTML = `<span class="tag">${esc(s.class_label)}</span><span class="tag ${s.is_malware ? 'mal' : 'ben'}">${s.is_malware ? 'Malware' : 'Benign'}</span>`;
    history.replaceState(null, '', '#' + sha);
    render(s);
  }

  /* ---------- Main panel ---------- */
  function verdict(p) { return p ? `<span class="${p.label === 'Malware' ? 'is-mal' : 'is-ben'}">${p.label}</span>` : 'Unavailable'; }
  function setVerdict(id, p) { const n = $(id); n.className = 'v ' + (p ? (p.label === 'Malware' ? 'is-mal' : 'is-ben') : ''); n.textContent = p ? p.label : 'N/A'; }

  function render(s) {
    const st = s.static, b = s.behavior, pr = s.predictions || {};
    $('#saSha').textContent = s.sha256;
    $('#saTags').innerHTML = `<span class="tag">${esc(s.class_label)}</span><span class="tag ${s.is_malware ? 'mal' : 'ben'}">Dataset label: ${s.is_malware ? 'Malware' : 'Benign'}</span>` +
      (b ? `<span class="tag">${b.thin_data ? 'Thin run (≤10 events)' : 'Rich run (>10 events)'}</span>` : '<span class="tag">No behavior record</span>');
    setVerdict('#kPred', pr.static);
    $('#kScore').textContent = pr.static && pr.static.score != null ? pr.static.score.toFixed(3) : 'N/A';
    $('#kSize').innerHTML = st.file_size != null ? `${fmt(st.file_size)}<small style="font-size:13px;color:var(--text-muted);font-weight:500"> bytes</small>` : '—';
    $('#kSections').textContent = fmt(st.number_of_sections);

    table('#tblStatic', [{ label: 'Attribute' }, { label: 'Value', num: true }], [
      ['Reported family', esc(s.class_label)],
      ['Machine type', esc(MACHINES[st.machine_type] || st.machine_type)],
      ['Imported functions', fmt(st.number_of_imports)],
      ['Entry point', st.entry_point != null ? '0x' + Number(st.entry_point).toString(16) : '—'],
      ['Average section entropy', st.average_section_entropy != null ? st.average_section_entropy.toFixed(3) : '—'],
      ['High-entropy sections', fmt(st.high_entropy_sections)],
    ]);
    table('#tblAllStatic', [{ label: 'Feature' }, { label: 'Value', num: true }],
      data.static_features.map((f) => [`<code>${f}</code>`, st[f] == null ? '—' : esc(st[f])]));
    hbars($('#chApi'), [
      { label: 'Registry', value: st.registry_api_count || 0, color: '#d6861a' },
      { label: 'Network imports', value: st.network_api_count || 0, color: '#d6861a' },
      { label: 'Process', value: st.process_api_count || 0, color: '#d6861a' },
      { label: 'File', value: st.file_api_count || 0, color: '#d6861a' },
    ]);

    // Static / dynamic / combined verdicts
    const sc = (p) => (p && p.score != null ? `Score ${p.score.toFixed(3)}` : 'Score unavailable');
    $('#saVerdicts').innerHTML = [['Static', pr.static], ['Dynamic', b ? pr.dynamic : null], ['Combined', b ? pr.combined : null]]
      .map(([k, p]) => `<div><div class="l">${k}</div><div class="v">${verdict(p)}</div><div class="s">${p ? sc(p) : (b ? 'Model export not included' : 'No behavior record')}</div></div>`).join('');
    const co = data.cohorts || {};
    $('#saCohorts').textContent = data.has_models
      ? `Model cohorts: static ${co.static ?? '—'}, dynamic ${co.dynamic ?? '—'}, combined ${co.combined ?? '—'}. Displayed scores are in-sample and not directly comparable to held-out metrics.`
      : 'Predictions unavailable: the exported data was generated without artifacts/final_predictors.';

    $('#saBehavior').hidden = !b;
    $('#saNoBehavior').hidden = !!b;
    if (b) {
      $('#kEvents').textContent = fmt(b.total_observed_events);
      $('#kProc').textContent = fmt(b.process_create_count);
      $('#kObs').textContent = b.observation_seconds != null ? `${b.observation_seconds} s` : '—';
      $('#kQuality').textContent = b.thin_data ? 'Thin (≤10)' : 'Rich (>10)';
      table('#tblEvents', [{ label: 'Event type' }, { label: 'Count', num: true }],
        EVENT_TYPES.map((k) => [`<i class="sw" style="background:${EVENT_COLORS[k]}"></i>${k}`, fmt(b[k + '_count'])]));
      hbars($('#chEvents'), EVENT_TYPES.map((k) => ({ label: EVENT_NAMES[k], value: b[k + '_count'] || 0, color: EVENT_COLORS[k] })));
      $('#saUnique').textContent = `Unique file paths written: ${fmt(b.unique_file_paths_written)} • Unique registry keys written: ${fmt(b.unique_registry_keys_written)}`;
    }

    // Timeline + event details
    const card = $('#saTimelineCard'), noT = $('#saNoTimeline');
    card.hidden = !b || !s.windows;  // no event logs exported: hide the timeline instead of explaining why
    const total = s.windows ? EVENT_TYPES.reduce((a, k) => a + (s.windows[Object.keys(s.windows).pop()][k] || 0), 0) : 0;
    if (b && s.windows && total > 0) {
      noT.hidden = true; $('#chTimeline').hidden = false;
      $('#lgTimeline').innerHTML = EVENT_TYPES.map((k) => `<span><i style="background:${EVENT_COLORS[k]}"></i>${EVENT_NAMES[k]}</span>`).join('');
      timeline($('#chTimeline'), s.windows);
    } else {
      $('#chTimeline').hidden = true; $('#lgTimeline').innerHTML = ''; noT.hidden = false;
      noT.textContent = s.windows ? 'No file, process or registry writes were observed in this log.'
        : 'Event timeline unavailable: the exported data was generated without the final dataset archive. Feature-based results above still apply.';
    }
    loadEvents(s);
  }

  function loadEvents(s) {
    const box = $('#saEventsBox');
    box.hidden = !s.events;
    if (!s.events) return;
    const req = ++eventsReq;
    $('#saEventsSummary').textContent = 'Event details (loading…)';
    $('#tblEventDetails').innerHTML = '';
    $('#saEventsMore').textContent = '';
    fetch(`data/events/${s.sha256}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((doc) => {
      if (req !== eventsReq) return;
      $('#saEventsSummary').textContent = `Event details (${fmt(doc.total)} events; first ${Math.min(doc.total, doc.events.length)} shown)`;
      table('#tblEventDetails', [{ label: 'Time (s)', num: true }, { label: 'Type' }, { label: 'Source' }, { label: 'Details' }],
        doc.events.map((e) => [e.t.toFixed(3), esc(e.type), esc(e.source), esc(e.details)]));
      $('#saEventsMore').textContent = doc.total > doc.events.length ? `${fmt(doc.total - doc.events.length)} further events not displayed.` : '';
    }).catch(() => { if (req === eventsReq) $('#saEventsSummary').textContent = 'Event details unavailable'; });
  }

  /* ---------- Boot ---------- */
  document.querySelectorAll('#saFilter button').forEach((btn) => btn.addEventListener('click', () => {
    filter = btn.dataset.v;
    document.querySelectorAll('#saFilter button').forEach((b) => b.setAttribute('aria-checked', b === btn));
    if (data) renderList();
  }));
  $('#saSelect').addEventListener('change', (e) => select(e.target.value));
  let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => current && render(current), 150); });

  // data/samples.js sets window.DC_SAMPLES, so the page also works when opened
  // straight from disk (file://), where browsers block fetch().
  (window.DC_SAMPLES ? Promise.resolve(window.DC_SAMPLES)
    : fetch('data/samples.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })).then((d) => {
    data = d;
    $('#saCount').textContent = `${fmt(d.static_records)} static records • ${fmt(d.behavioral_records)} completed behavioral records`;
    $('#saContent').hidden = false;
    const fromHash = location.hash.slice(1).toLowerCase();
    current = d.samples.find((s) => s.sha256 === fromHash) || null;
    renderList();
    if (current) select(current.sha256);
  }).catch(() => {
    $('#saCount').textContent = 'No samples available';
    $('#saSelect').innerHTML = '<option>No samples available</option>';
  });
})();
