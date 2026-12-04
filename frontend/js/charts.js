// Small dependency-free SVG charts.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  // horizontal bars; diverging=true draws positive/negative values around a centre line
  function hbars(el, items, { diverging = false, format = v => v.toFixed(2), caption = "" } = {}) {
    if (!items.length) { el.innerHTML = '<p class="muted">No data.</p>'; return; }
    const rowH = 28, left = 215, right = 56, w = 600, top = 8;
    const h = items.length * rowH + top + (caption ? 26 : 10);
    const max = Math.max(...items.map(i => Math.abs(i.value)), 1e-9);
    const inner = w - left - right;
    const mid = diverging ? left + inner / 2 : left;
    const scale = (diverging ? inner / 2 : inner) / max;
    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(caption || "bar chart")}">`;
    items.forEach((it, i) => {
      const y = top + i * rowH, bw = Math.abs(it.value) * scale;
      const x = it.value >= 0 ? mid : mid - bw;
      const cls = diverging ? (it.value >= 0 ? "bar-pos" : "bar-neg") : "bar-neutral";
      const tx = it.value >= 0 ? x + bw + 6 : x - 6;
      svg += `<text x="${left - 8}" y="${y + 17}" text-anchor="end" class="lbl">${esc(clip(it.label, 32))}</text>`;
      svg += `<rect x="${x}" y="${y + 4}" width="${Math.max(bw, 1)}" height="${rowH - 10}" rx="3" class="${cls}"/>`;
      svg += `<text x="${tx}" y="${y + 17}" text-anchor="${it.value >= 0 ? "start" : "end"}" class="val">${esc(format(it.value))}</text>`;
    });
    svg += `<line x1="${mid}" x2="${mid}" y1="${top}" y2="${top + items.length * rowH}" class="axis"/>`;
    if (caption) svg += `<text x="${mid}" y="${h - 4}" text-anchor="middle" class="cap">${esc(caption)}</text>`;
    el.innerHTML = svg + "</svg>";
  }

  // probability curve with a threshold line and a marker for the current patient
  function curve(el, points, { threshold, xLabel, current }) {
    const w = 560, h = 280, m = { l: 48, r: 16, t: 14, b: 44 };
    const xs = points.map(p => p.x), ys = points.map(p => p.probability);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y1 = Math.min(1, Math.max(threshold * 1.15, Math.max(...ys) * 1.1, 0.1));
    const X = v => m.l + ((v - x0) / (x1 - x0)) * (w - m.l - m.r);
    const Y = v => h - m.b - (v / y1) * (h - m.t - m.b);
    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Score as ${esc(xLabel)} changes">`;
    for (let i = 0; i <= 4; i++) {
      const v = (y1 * i) / 4;
      svg += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/>`;
      svg += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="tick">${Math.round(v * 100)}%</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const v = x0 + ((x1 - x0) * i) / 4;
      svg += `<text x="${X(v)}" y="${h - m.b + 16}" text-anchor="middle" class="tick">${Math.round(v * 10) / 10}</text>`;
    }
    svg += `<text x="${(m.l + w - m.r) / 2}" y="${h - 6}" text-anchor="middle" class="cap">${esc(xLabel)}</text>`;
    svg += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(threshold)}" y2="${Y(threshold)}" class="thr"/>`;
    svg += `<text x="${w - m.r}" y="${Y(threshold) - 5}" text-anchor="end" class="thr-lbl">threshold ${Math.round(threshold * 100)}%</text>`;
    svg += `<path d="${points.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)},${Y(p.probability).toFixed(1)}`).join(" ")}" class="line"/>`;
    if (current !== undefined && current >= x0 && current <= x1) {
      const near = points.reduce((a, b) => (Math.abs(b.x - current) < Math.abs(a.x - current) ? b : a));
      svg += `<line x1="${X(current)}" x2="${X(current)}" y1="${m.t}" y2="${h - m.b}" class="cur"/>`;
      svg += `<circle cx="${X(current)}" cy="${Y(near.probability)}" r="5" class="dot"/>`;
    }
    el.innerHTML = svg + "</svg>";
  }

  return { hbars, curve, esc };
})();
