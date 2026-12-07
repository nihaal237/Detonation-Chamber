/* Detonation Chamber — site interactions and hand-built SVG charts.
   All figures come from the project's README (final held-out experiments). */
(() => {
  const C = { s1: '#d6861a', s2: '#1fa7e0', s3: '#e5506c', s4: '#8f74f0', muted: '#3a3f4d', grid: '#262a35' };
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  /* ---------------- Data ---------------- */
  const audit = [
    ['CSV rows (incl. superseded)', 256],
    ['Active unique CSV samples', 253],
    ['Static-feature records', 242],
    ['Completed behavioral logs', 232],
    ['Rich logs (>10 events)', 133],
    ['Thin logs (≤10 events)', 99],
    ['Static + dynamic pairs', 224],
  ];
  const families = [
    { label: 'LockBit', value: 35 },
    { label: 'RemcosRAT', value: 23 },
    { label: 'CoinMiner', value: 20 },
    { label: 'AgentTesla', value: 19 },
    { label: 'Smoke Loader', value: 4, excluded: true },
  ];
  const binary = [
    { group: 'Static', rf: 0.855, gb: 0.873, rfFpr: 22.2, gbFpr: 22.2 },
    { group: 'Dynamic', rf: 0.877, gb: 0.859, rfFpr: 16.7, gbFpr: 16.7 },
    { group: 'Combined', rf: 0.873, gb: 0.893, rfFpr: 22.2, gbFpr: 22.2 },
  ];
  const policies = [
    { label: 'Static-only', f1: 0.895, fpr: 15.4, selected: true },
    { label: 'Rich-dynamic / static fallback', f1: 0.856, fpr: 25.0 },
    { label: 'Dynamic-only', f1: 0.772, fpr: 34.6 },
  ];
  const lofo = [
    { label: 'AgentTesla', hit: 22, n: 25 },
    { label: 'CoinMiner', hit: 14, n: 24 },
    { label: 'LockBit', hit: 39, n: 39 },
    { label: 'RemcosRAT', hit: 43, n: 44 },
  ];
  const early = [
    { t: 10, rf: 0.855, gb: 0.823 },
    { t: 30, rf: 0.855, gb: 0.841 },
    { t: 60, rf: 0.859, gb: 0.841 },
    { t: 180, rf: 0.877, gb: 0.859 },
  ];

  /* ---------------- Helpers ---------------- */
  function svg(w, h) {
    const s = document.createElementNS(NS, 'svg');
    s.setAttribute('viewBox', `0 0 ${w} ${h}`);
    s.setAttribute('role', 'img');
    return s;
  }
  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, cls, anchor = 'start', extra = {}) {
    const t = el('text', { x, y, class: cls, 'text-anchor': anchor, 'dominant-baseline': 'middle', ...extra }, parent);
    t.textContent = str;
    return t;
  }
  // Bar with 4px rounded data-end, square at the baseline.
  function barH(x, y, w, h, r = 4) {
    r = Math.min(r, w, h / 2);
    return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
  }
  function barV(x, y, w, h, r = 4) {
    r = Math.min(r, h, w / 2);
    const b = y + h;
    return `M${x},${b}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${b}Z`;
  }

  const tip = $('#tip');
  function bindTip(node, html, chartEl) {
    const show = (e) => {
      tip.innerHTML = html;
      tip.classList.add('on');
      move(e);
      if (chartEl) { chartEl.classList.add('dim'); node.classList.add('hot'); }
    };
    const move = (e) => {
      const pad = 14, r = tip.getBoundingClientRect();
      let x = e.clientX + pad, y = e.clientY + pad;
      if (x + r.width > innerWidth - 8) x = e.clientX - r.width - pad;
      if (y + r.height > innerHeight - 8) y = e.clientY - r.height - pad;
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    };
    const hide = () => {
      tip.classList.remove('on');
      if (chartEl) { chartEl.classList.remove('dim'); node.classList.remove('hot'); }
    };
    node.addEventListener('pointerenter', show);
    node.addEventListener('pointermove', move);
    node.addEventListener('pointerleave', hide);
  }
  const row = (k, v, color) =>
    `<div class="row"><span>${color ? `<i class="sw" style="background:${color}"></i>` : ''}${k}</span><span>${v}</span></div>`;

  /* ---------------- Tables ---------------- */
  function table(id, head, rows) {
    const t = document.getElementById(id);
    t.innerHTML = `<thead><tr>${head.map((h) => `<th class="${h.num ? 'num' : ''}">${h.label}</th>`).join('')}</tr></thead>
      <tbody>${rows.map((r) => `<tr class="${r.cls || ''}">${r.cells.map((c, i) => `<td class="${head[i].num ? 'num' : ''}">${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
  }

  const maxAudit = 256;
  table('tblAudit', [{ label: 'Measure' }, { label: 'Count', num: true }],
    audit.map(([k, v]) => ({
      cls: k.startsWith('Static + dynamic') ? 'best' : '',
      cells: [k, `<span class="bar-cell">${v}<span class="track"><span class="fill" style="width:${(v / maxAudit) * 100}%;${k.startsWith('Static + dynamic') ? 'background:var(--accent)' : ''}"></span></span></span>`],
    })));

  table('tblBinary',
    [{ label: 'Algorithm' }, { label: 'Features' }, { label: 'Macro-F1', num: true }, { label: 'FPR', num: true }],
    [['rf', C.s1, 'Random Forest'], ['gb', C.s2, 'Gradient Boosting']].flatMap(([k, c, name]) => binary.map((b) => {
      const best = k === 'gb' && b.group === 'Combined';
      return { cls: best ? 'best' : '', cells: [`<i class="sw" style="background:${c}"></i>${name}`, b.group, `${best ? '<b>' : ''}${b[k].toFixed(3)}${best ? '</b>' : ''}`, b[k + 'Fpr'] + '%'] };
    })));

  table('tblPolicy', [{ label: 'Policy' }, { label: 'Macro-F1', num: true }, { label: 'FPR', num: true }],
    policies.map((p) => ({ cls: p.selected ? 'best' : '', cells: [p.label + (p.selected ? '<span class="pill">selected</span>' : ''), p.f1.toFixed(3), p.fpr.toFixed(1) + '%'] })));

  table('tblFam', [{ label: 'Family' }, { label: 'Rich paired', num: true }, { label: 'Unseen detected', num: true }, { label: 'Recall', num: true }],
    ['AgentTesla', 'CoinMiner', 'LockBit', 'RemcosRAT'].map((f) => {
      const c = families.find((x) => x.label === f), l = lofo.find((x) => x.label === f);
      return { cells: [f, c.value, `${l.hit} / ${l.n}`, `${((l.hit / l.n) * 100).toFixed(1)}%`] };
    }));

  table('tblLofo', [{ label: 'Withheld family' }, { label: 'Detected', num: true }, { label: 'Recall', num: true }],
    lofo.map((l) => ({ cells: [l.label, `${l.hit} / ${l.n}`, `${((l.hit / l.n) * 100).toFixed(1)}%`] })));

  table('tblEarly', [{ label: 'Cumulative window' }, { label: 'Random Forest', num: true }, { label: 'Gradient Boosting', num: true }],
    early.map((e) => ({ cls: e.t === 180 ? 'best' : '', cells: [`${e.t} seconds`, e.rf.toFixed(3), e.gb.toFixed(3)] })));

  /* ---------------- Charts ---------------- */

  // Donut: rich vs thin behavioral logs
  (function donut() {
    const host = $('#chDonut'), W = 240, H = 200, cx = W / 2, cy = H / 2, R = 88, r = 64;
    const s = svg(W, H); s.setAttribute('aria-label', '133 rich and 99 thin behavioral logs');
    const parts = [{ k: 'Rich (>10 events)', v: 133, c: C.s1 }, { k: 'Thin (≤10 events)', v: 99, c: C.muted }];
    const tot = parts.reduce((a, p) => a + p.v, 0), gap = 0.025;
    let a0 = -Math.PI / 2;
    parts.forEach((p) => {
      const a1 = a0 + (p.v / tot) * Math.PI * 2;
      const s0 = a0 + gap / 2, s1 = a1 - gap / 2, large = s1 - s0 > Math.PI ? 1 : 0;
      const P = (rad, a) => [cx + rad * Math.cos(a), cy + rad * Math.sin(a)];
      const [x0, y0] = P(R, s0), [x1, y1] = P(R, s1), [x2, y2] = P(r, s1), [x3, y3] = P(r, s0);
      const path = el('path', { d: `M${x0},${y0}A${R},${R} 0 ${large} 1 ${x1},${y1}L${x2},${y2}A${r},${r} 0 ${large} 0 ${x3},${y3}Z`, fill: p.c, class: 'mark arc' }, s);
      bindTip(path, `<b>${p.k}</b>${row('Logs', p.v)}${row('Share', ((p.v / tot) * 100).toFixed(1) + '%')}`, host);
      a0 = a1;
    });
    text(s, cx, cy - 8, '57%', 'val-label', 'middle', { style: 'font-size:30px;font-weight:700' });
    text(s, cx, cy + 18, 'rich logs', 'axis-label', 'middle');
    host.appendChild(s);
  })();

  // Horizontal bar: rich paired malware by family
  (function famCount() {
    const host = $('#chFamCount'), W = 360, rowH = 34, L = 92, Rt = 36, H = families.length * rowH + 4;
    const s = svg(W, H), max = 40, sx = (v) => (v / max) * (W - L - Rt);
    families.forEach((f, i) => {
      const y = i * rowH + 6, h = 18;
      text(s, 0, y + h / 2, f.label, 'cat-label', 'start', f.excluded ? { style: 'fill:var(--text-muted)' } : {});
      el('rect', { x: L, y, width: W - L - Rt, height: h, rx: 4, fill: '#1c1f27' }, s);
      const p = el('path', { d: barH(L, y, sx(f.value), h), fill: f.excluded ? C.muted : C.s1, class: 'mark bar h' }, s);
      text(s, L + sx(f.value) + 8, y + h / 2, f.value, 'val-label');
      bindTip(p, `<b>${f.label}</b>${row('Rich paired samples', f.value)}${f.excluded ? row('Benchmark', 'excluded') : ''}`, host);
    });
    host.appendChild(s);
  })();

  // Dumbbell / dot plot: binary macro-F1
  (function binaryDots() {
    const host = $('#chBinary'), W = 520, L = 84, R = 24, T = 6, rowH = 58, B = 30, H = T + binary.length * rowH + B;
    const s = svg(W, H), lo = 0.80, hi = 0.92, sx = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
    for (let v = lo; v <= hi + 1e-9; v += 0.02) {
      const x = sx(v);
      el('line', { x1: x, x2: x, y1: T, y2: H - B + 4, class: 'grid-line' }, s);
      text(s, x, H - 12, v.toFixed(2), 'axis-label', 'middle');
    }
    binary.forEach((b, i) => {
      const y = T + i * rowH + rowH / 2;
      text(s, 0, y, b.group, 'cat-label');
      el('line', { x1: sx(Math.min(b.rf, b.gb)), x2: sx(Math.max(b.rf, b.gb)), y1: y, y2: y, stroke: '#4a5060', 'stroke-width': 2 }, s);
      [['rf', C.s1, 'Random Forest'], ['gb', C.s2, 'Gradient Boosting']].forEach(([k, c, name]) => {
        const g = el('g', { class: 'mark' }, s);
        el('circle', { cx: sx(b[k]), cy: y, r: 16, fill: 'transparent' }, g);
        el('circle', { cx: sx(b[k]), cy: y, r: 7, fill: c, stroke: '#14161c', 'stroke-width': 2, class: 'dot' }, g);
        const best = b.group === 'Combined' && k === 'gb';
        const above = k === 'rf' ? b.rf < b.gb : b.gb < b.rf;
        text(g, sx(b[k]), y + (above ? -18 : 19), b[k].toFixed(3), 'val-label', 'middle', best ? { style: 'fill:var(--accent)' } : { style: 'font-weight:500;fill:var(--text-secondary)' });
        bindTip(g, `<b>${name} · ${b.group}</b>${row('Held-out macro-F1', b[k].toFixed(3), c)}${row('Benign FPR', b[k + 'Fpr'] + '%')}`, host);
      });
    });
    host.appendChild(s);
  })();

  // Grouped horizontal bars: FPR
  (function fprBars() {
    const host = $('#chFpr'), W = 380, L = 76, Rt = 46, gH = 62, H = binary.length * gH + 26;
    const s = svg(W, H), max = 30, sx = (v) => (v / max) * (W - L - Rt);
    [0, 10, 20, 30].forEach((v) => {
      const x = L + sx(v);
      el('line', { x1: x, x2: x, y1: 0, y2: H - 22, class: 'grid-line' }, s);
      text(s, x, H - 8, v + '%', 'axis-label', 'middle');
    });
    binary.forEach((b, i) => {
      const y0 = i * gH + 8;
      text(s, 0, y0 + 20, b.group, 'cat-label');
      [['rf', C.s1, 'Random Forest'], ['gb', C.s2, 'Gradient Boosting']].forEach(([k, c, name], j) => {
        const y = y0 + j * 20, v = b[k + 'Fpr'];
        const p = el('path', { d: barH(L, y, sx(v), 18), fill: c, class: 'mark bar h' }, s);
        text(s, L + sx(v) + 7, y + 9, v + '%', 'val-label', 'start', { style: 'font-size:11px' });
        bindTip(p, `<b>${name} · ${b.group}</b>${row('Benign FPR', v + '%', c)}${row('False alarms', Math.round((v / 100) * 18) + ' of 18')}`, host);
      });
    });
    host.appendChild(s);
    const lg = document.createElement('div');
    lg.className = 'legend'; lg.style.marginTop = '8px';
    lg.innerHTML = `<span><i style="background:${C.s1}"></i>Random Forest</span><span><i style="background:${C.s2}"></i>Gradient Boosting</span>`;
    host.appendChild(lg);
  })();

  // Single-series horizontal bars (policy charts)
  function policyBars(id, key, fmt, max, ticks) {
    const host = document.getElementById(id), W = 460, L = 0, Rt = 60, rowH = 64, H = policies.length * rowH + 22;
    const s = svg(W, H), sx = (v) => (v / max) * (W - L - Rt);
    ticks.forEach((v) => {
      const x = L + sx(v);
      el('line', { x1: x, x2: x, y1: 0, y2: H - 20, class: 'grid-line' }, s);
      text(s, x, H - 6, fmt(v, true), 'axis-label', 'middle');
    });
    policies.forEach((p, i) => {
      const y = i * rowH + 6;
      text(s, L, y + 8, p.label, 'cat-label', 'start', p.selected ? { style: 'fill:var(--text-primary);font-weight:600' } : {});
      if (p.selected) text(s, W, y + 8, 'SELECTED', 'axis-label', 'end', { style: 'fill:var(--accent);font-family:JetBrains Mono,monospace;font-size:10px;letter-spacing:.1em' });
      const bar = el('path', { d: barH(L, y + 22, sx(p[key]), 22), fill: p.selected ? C.s1 : '#5b6272', class: 'mark bar h' }, s);
      text(s, L + sx(p[key]) + 8, y + 33, fmt(p[key]), 'val-label');
      bindTip(bar, `<b>${p.label}</b>${row('Macro-F1', p.f1.toFixed(3))}${row('Benign FPR', p.fpr + '%')}`, host);
    });
    host.appendChild(s);
  }
  policyBars('chPolF1', 'f1', (v, t) => (t ? v.toFixed(1) : v.toFixed(3)), 1, [0, 0.2, 0.4, 0.6, 0.8, 1]);
  policyBars('chPolFpr', 'fpr', (v) => v + '%', 40, [0, 10, 20, 30, 40]);

  // Thin share bar (part-to-whole)
  (function thinBar() {
    const host = $('#chThinBar'), W = 300, H = 46, s = svg(W, H), thin = 96, tot = 224;
    const wT = (thin / tot) * W;
    const a = el('rect', { x: 0, y: 0, width: wT - 1, height: 14, rx: 4, fill: C.s3, class: 'mark' }, s);
    const b = el('rect', { x: wT + 1, y: 0, width: W - wT - 1, height: 14, rx: 4, fill: C.muted, class: 'mark' }, s);
    text(s, 0, 32, `Thin · ${thin}`, 'axis-label');
    text(s, W, 32, `Rich · ${tot - thin}`, 'axis-label', 'end');
    bindTip(a, `<b>Thin paired records</b>${row('Count', thin + ' of ' + tot)}`, host);
    bindTip(b, `<b>Rich paired records</b>${row('Count', tot - thin + ' of ' + tot)}`, host);
    host.appendChild(s);
  })();

  // Vertical bars: leave-one-family-out recall
  (function lofoBars() {
    const host = $('#chLofo'), W = 620, H = 260, L = 40, R = 10, T = 26, B = 34;
    const s = svg(W, H), sy = (v) => T + (1 - v / 100) * (H - T - B), band = (W - L - R) / lofo.length, bw = Math.min(56, band * 0.38);
    [0, 25, 50, 75, 100].forEach((v) => {
      el('line', { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: 'grid-line' }, s);
      text(s, L - 8, sy(v), v + '%', 'axis-label', 'end');
    });
    lofo.forEach((l, i) => {
      const pct = (l.hit / l.n) * 100, x = L + band * i + (band - bw) / 2, y = sy(pct);
      el('rect', { x, y: T, width: bw, height: H - T - B, rx: 4, fill: '#1c1f27' }, s);
      const low = pct < 70;
      const p = el('path', { d: barV(x, y, bw, sy(0) - y), fill: low ? C.s3 : C.s1, class: 'mark bar v' }, s);
      text(s, x + bw / 2, y - 12, pct.toFixed(1) + '%', 'val-label', 'middle', low ? { style: 'fill:var(--series-3)' } : {});
      text(s, x + bw / 2, H - 20, l.label, 'cat-label', 'middle');
      text(s, x + bw / 2, H - 5, `${l.hit} / ${l.n}`, 'axis-label', 'middle');
      bindTip(p, `<b>${l.label} withheld</b>${row('Detected as malware', `${l.hit} of ${l.n}`)}${row('Recall', pct.toFixed(1) + '%')}${row('Missed', l.n - l.hit)}`, host);
    });
    host.appendChild(s);
  })();

  // Line chart: early windows, log-scaled time axis, crosshair tooltip
  (function earlyLine() {
    const host = $('#chEarly'), W = 700, H = 300, L = 46, R = 24, T = 18, B = 34;
    const s = svg(W, H), lo = 0.80, hi = 0.90;
    const lx = (t) => L + ((Math.log(t) - Math.log(10)) / (Math.log(180) - Math.log(10))) * (W - L - R);
    const sy = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
    for (let v = lo; v <= hi + 1e-9; v += 0.02) {
      el('line', { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: 'grid-line' }, s);
      text(s, L - 8, sy(v), v.toFixed(2), 'axis-label', 'end');
    }
    early.forEach((e) => text(s, lx(e.t), H - 12, e.t + ' s', 'axis-label', 'middle'));
    const cross = el('line', { y1: T, y2: H - B, stroke: '#4a5060', 'stroke-dasharray': '3 4', opacity: 0 }, s);
    [['rf', C.s1, 'Random Forest'], ['gb', C.s2, 'Gradient Boosting']].forEach(([k, c, name]) => {
      const d = early.map((e, i) => `${i ? 'L' : 'M'}${lx(e.t)},${sy(e[k])}`).join('');
      const area = d + `L${lx(180)},${sy(lo)}L${lx(10)},${sy(lo)}Z`;
      el('path', { d: area, fill: c, opacity: 0.07 }, s);
      const line = el('path', { d, fill: 'none', stroke: c, 'stroke-width': 2.5, 'stroke-linejoin': 'round', class: 'line-draw' }, s);
      line.style.setProperty('--len', 900);
      early.forEach((e) => el('circle', { cx: lx(e.t), cy: sy(e[k]), r: 5, fill: c, stroke: '#14161c', 'stroke-width': 2 }, s));
      const last = early[early.length - 1];
      text(s, lx(last.t) - 10, sy(last[k]) - 14, `${name.split(' ')[0] === 'Random' ? 'RF' : 'GB'} ${last[k].toFixed(3)}`, 'val-label', 'end');
    });
    // hover hit-zones per window
    early.forEach((e, i) => {
      const x0 = i === 0 ? L : (lx(early[i - 1].t) + lx(e.t)) / 2;
      const x1 = i === early.length - 1 ? W - R : (lx(e.t) + lx(early[i + 1].t)) / 2;
      const hit = el('rect', { x: x0, y: T, width: x1 - x0, height: H - T - B, fill: 'transparent' }, s);
      bindTip(hit, `<b>Cumulative ${e.t} seconds</b>${row('Random Forest', e.rf.toFixed(3), C.s1)}${row('Gradient Boosting', e.gb.toFixed(3), C.s2)}`);
      hit.addEventListener('pointerenter', () => { cross.setAttribute('x1', lx(e.t)); cross.setAttribute('x2', lx(e.t)); cross.setAttribute('opacity', 1); });
      hit.addEventListener('pointerleave', () => cross.setAttribute('opacity', 0));
    });
    host.appendChild(s);
  })();

  /* ---------------- Chart / table switches ---------------- */
  $$('.seg').forEach((seg) => seg.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    $$('button', seg).forEach((x) => x.classList.toggle('on', x === b));
    seg.closest('[data-view]').dataset.view = b.dataset.v;
  }));

  /* ---------------- Navigation ---------------- */
  const main = $('#main'), slides = $$('.slide'), rail = $('.rail'), tabs = $$('.tabs a');
  $('#tot').textContent = String(slides.length).padStart(2, '0');
  slides.forEach((sl) => {
    const a = document.createElement('a');
    a.href = '#' + sl.id;
    a.innerHTML = `<span>${sl.dataset.title}</span><i></i>`;
    rail.appendChild(a);
  });
  const railLinks = $$('a', rail);
  let current = 0;

  function setActive(i) {
    current = i;
    railLinks.forEach((a, j) => a.classList.toggle('active', j === i));
    $('#cur').textContent = String(i + 1).padStart(2, '0');
    const ids = slides.map((s) => s.id);
    let best = null;
    tabs.forEach((t) => { if (ids.indexOf(t.hash.slice(1)) <= i) best = t; });
    tabs.forEach((t) => t.classList.toggle('active', t === best));
  }

  const io = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (en.isIntersecting) {
        en.target.classList.add('in');
        if (en.intersectionRatio >= 0.5) setActive(slides.indexOf(en.target));
        if (en.target.id === 'hero') runCounters();
      }
    });
  }, { root: innerWidth > 1000 ? main : null, threshold: [0.15, 0.5, 0.8] });
  slides.forEach((s) => io.observe(s));

  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href^="#"]'); if (!a) return;
    const target = document.getElementById(a.hash.slice(1)); if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: 'smooth' });
  });

  addEventListener('keydown', (e) => {
    if (innerWidth <= 1000 || e.target.closest('input,textarea,select')) return;
    const next = ['ArrowDown', 'PageDown', ' '].includes(e.key), prev = ['ArrowUp', 'PageUp'].includes(e.key);
    if (!next && !prev && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    let i = current + (next ? 1 : prev ? -1 : 0);
    if (e.key === 'Home') i = 0;
    if (e.key === 'End') i = slides.length - 1;
    slides[Math.max(0, Math.min(slides.length - 1, i))].scrollIntoView({ behavior: 'smooth' });
  });

  // Honour deep links (e.g. /#detection) inside the snap container.
  if (location.hash && document.getElementById(location.hash.slice(1))) {
    main.style.scrollBehavior = 'auto';
    document.getElementById(location.hash.slice(1)).scrollIntoView();
    main.style.scrollBehavior = '';
  }

  /* ---------------- KPI counters ---------------- */
  let counted = false;
  function runCounters() {
    if (counted) return; counted = true;
    $$('[data-count]').forEach((n) => {
      const end = parseFloat(n.dataset.count), dec = +(n.dataset.dec || 0), t0 = performance.now(), dur = 1400;
      const tick = (t) => {
        const p = Math.min(1, (t - t0) / dur), eased = 1 - Math.pow(1 - p, 3);
        n.textContent = (end * eased).toFixed(dec);
        if (p < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
  }
})();
