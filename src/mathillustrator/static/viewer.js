// MathIllustrator viewer: draws intermediate forms (raster, lines, points) on a canvas,
// handles pan / zoom / click / draggable handles, and asks Python to re-render the
// visible window. Handles and atlas targets write directly into parameter models.

const M = { l: 52, r: 12, t: 10, b: 34 };

function niceStep(span, n) {
  const raw = span / n;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}
function ticks(lo, hi, n) {
  const s = niceStep(hi - lo, n), out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9 * s; v += s) out.push(Math.abs(v) < 1e-9 * s ? 0 : v);
  return { values: out, step: s };
}
function fmt(v, step) {
  if (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-4 && v !== 0)) return v.toExponential(1);
  const d = Math.max(0, Math.min(8, -Math.floor(Math.log10(step) + 1e-9)));
  return v.toFixed(d);
}
function view(dv) { return new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength); }
function copyBytes(dv) { return view(dv).slice().buffer; }

async function decode(spec, blobs) {
  const out = [];
  for (const L of spec.layers || []) {
    const b = blobs[L.blob];
    if (!b) continue;
    if (L.type === "raster") {
      const bmp = await createImageBitmap(new Blob([view(b)], { type: L.mime }));
      out.push({ ...L, bmp });
    } else {
      const xy = new Float32Array(copyBytes(b));
      const colors = L.colors !== undefined && blobs[L.colors] ? view(blobs[L.colors]).slice() : null;
      const fill = L.fill !== undefined && blobs[L.fill] ? view(blobs[L.fill]).slice() : null;
      out.push({ ...L, xy, colors, fill });
    }
  }
  return out;
}

// 3D scenes: orthographic camera, same rule as _layers.camera in Python
function project3(xyz, sp, cam) {
  const n = xyz.length / 3, out = new Float32Array(2 * n);
  const ca = Math.cos(cam.az), sa = Math.sin(cam.az), ce = Math.cos(cam.el), se = Math.sin(cam.el);
  const [cx, cy, cz] = sp.center;
  for (let i = 0; i < n; i++) {
    const x = xyz[3 * i] - cx, y = xyz[3 * i + 1] - cy, z = xyz[3 * i + 2] - cz;
    out[2 * i] = ca * x - sa * y;
    out[2 * i + 1] = ce * z - se * (sa * x + ca * y);
  }
  return out;
}

function rgba(c, i, a) { return `rgba(${c[4 * i]},${c[4 * i + 1]},${c[4 * i + 2]},${(c[4 * i + 3] / 255) * a})`; }

export default {
  async render({ model, el, host }) {
    const root = document.createElement("div");
    root.className = "mi-viewer";
    const canvas = document.createElement("canvas");
    const status = document.createElement("div");
    status.className = "mi-status";
    root.append(canvas, status);
    el.appendChild(root);
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;

    const st = {
      spec: null, layers: [], view: null, home: null, marker: null, error: null,
      req: 0, lastSent: 0, inflight: false, pending: null, timer: null, finalTimer: null,
      handles: [], drag: null, cursor: null,
      anim: null, frames: [], fi: 0, playing: true, playTimer: null,
      sheet: null, cells: [], following: false, cam: null,
    };
    (window.__miViewers ||= []).push(st);  // inspection hook for tests
    st.el = root;
    st.updates = 0;
    let W = 0, H = 0;
    const MG = () => (st.sheet ? { l: 0, r: 0, t: 0, b: 0 } : M);
    const R = () => { const m = MG(); return { x: m.l, y: m.t, w: W - m.l - m.r, h: H - m.t - m.b }; };
    // the frame used by X / Y: the main plot, or one cell of a contact sheet
    let F = null;
    const mainFrame = () => ({ r: R(), v: st.view, ydown: !!(st.spec && st.spec.ydown) });

    function resize() {
      const m = MG();
      W = model.get("width") + m.l + m.r;
      H = model.get("height") + m.t + m.b;
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      draw();
    }
    const fr = () => F || mainFrame();
    const X = (x) => { const { r, v } = fr(); return r.x + ((x - v[0]) / (v[1] - v[0])) * r.w; };
    const Y = (y) => { const { r, v, ydown } = fr(); return r.y + ((ydown ? y - v[2] : v[3] - y) / (v[3] - v[2])) * r.h; };
    const IX = (px) => { const { r, v } = fr(); return v[0] + ((px - r.x) / r.w) * (v[1] - v[0]); };
    const IY = (py) => { const { r, v, ydown } = fr(); const f = (py - r.y) / r.h; return ydown ? v[2] + f * (v[3] - v[2]) : v[3] - f * (v[3] - v[2]); };

    // -- drawing ---------------------------------------------------------------------
    function drawPolygons(L) {
      const xy = L.xy, f = L.fill;
      let poly = 0, open = false;
      ctx.lineWidth = L.width; ctx.lineJoin = "round"; ctx.strokeStyle = L.color; ctx.globalAlpha = L.alpha;
      ctx.beginPath();
      const flush = () => { if (!open) return; ctx.closePath(); ctx.fillStyle = rgba(f, poly, 1); ctx.fill(); if (L.width > 0) ctx.stroke(); poly++; ctx.beginPath(); open = false; };
      for (let i = 0; i < xy.length; i += 2) {
        const x = xy[i], y = xy[i + 1];
        if (Number.isNaN(x) || Number.isNaN(y)) { flush(); continue; }
        const px = X(x), py = Y(y);
        if (open) ctx.lineTo(px, py); else { ctx.moveTo(px, py); open = true; }
      }
      flush();
      ctx.globalAlpha = 1;
    }
    function drawLines(L) {
      if (L.fill) return drawPolygons(L);
      const xy = L.xy, c = L.colors;
      ctx.lineWidth = L.width;
      ctx.lineJoin = "round";
      ctx.globalAlpha = 1;
      let poly = 0, open = false;
      const style = () => (ctx.strokeStyle = c ? rgba(c, poly, L.alpha) : L.color);
      if (!c) ctx.globalAlpha = L.alpha;
      style();
      ctx.beginPath();
      for (let i = 0; i < xy.length; i += 2) {
        const x = xy[i], y = xy[i + 1];
        if (Number.isNaN(x) || Number.isNaN(y)) {
          if (c) { ctx.stroke(); poly++; style(); ctx.beginPath(); }
          open = false;
          continue;
        }
        const px = X(x), py = Y(y);
        if (open) ctx.lineTo(px, py); else { ctx.moveTo(px, py); open = true; }
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    function drawPoints(L) {
      const xy = L.xy, c = L.colors, s = L.size;
      ctx.globalAlpha = c ? 1 : L.alpha;
      ctx.fillStyle = L.color;
      for (let i = 0, k = 0; i < xy.length; i += 2, k++) {
        const x = xy[i], y = xy[i + 1];
        if (Number.isNaN(x) || Number.isNaN(y)) continue;
        if (c) ctx.fillStyle = rgba(c, k, L.alpha);
        ctx.fillRect(X(x) - s / 2, Y(y) - s / 2, s, s);
      }
      ctx.globalAlpha = 1;
    }
    function drawTexts(L) {
      ctx.font = `${L.size}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const r = R(), h = L.size + 3;
      L.text.forEach((t, k) => {
        const px = X(L.xy[2 * k]), py = Y(L.xy[2 * k + 1]);
        if (!(px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h)) return;
        const w = ctx.measureText(t).width + 4;
        ctx.fillStyle = "rgba(255,255,255,0.92)"; ctx.fillRect(px - w / 2, py - h / 2, w, h);
        ctx.fillStyle = L.color; ctx.fillText(t, px, py);
      });
    }
    function drawTitle() {
      const s = st.spec || {}, r = R();
      const title = st.anim && st.layers && st.layers.title !== undefined ? st.layers.title : s.title;
      if (!title) return;
      ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
      const w = Math.min(ctx.measureText(title).width, r.w - 12);
      ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(r.x + 4, r.y + 4, w + 8, 16);
      ctx.fillStyle = "#333"; ctx.fillText(title, r.x + 8, r.y + 6, r.w - 16);
    }
    function drawAxes() {
      const r = R(), v = st.view, s = st.spec || {};
      ctx.strokeStyle = "#b8b8b8";
      ctx.lineWidth = 1;
      ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
      if (s.space) return;  // a 3D scene has no axes in screen coordinates
      ctx.fillStyle = "#555";
      ctx.font = "11px system-ui, sans-serif";
      const tx = ticks(v[0], v[1], Math.max(2, Math.round(r.w / 90)));
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (const t of tx.values) {
        const px = X(t);
        ctx.beginPath(); ctx.moveTo(px, r.y + r.h); ctx.lineTo(px, r.y + r.h + 4); ctx.stroke();
        ctx.fillText(fmt(t, tx.step), px, r.y + r.h + 6);
      }
      const ty = ticks(v[2], v[3], Math.max(2, Math.round(r.h / 60)));
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const t of ty.values) {
        const py = Y(t);
        ctx.beginPath(); ctx.moveTo(r.x - 4, py); ctx.lineTo(r.x, py); ctx.stroke();
        ctx.fillText(fmt(t, ty.step), r.x - 6, py);
      }
      ctx.fillStyle = "#333";
      ctx.font = "italic 12px Georgia, serif";
      ctx.textAlign = "right"; ctx.textBaseline = "bottom";
      if (s.xlabel) ctx.fillText(s.xlabel, r.x + r.w, H - 2);
      if (s.ylabel) {
        ctx.save(); ctx.translate(12, r.y); ctx.rotate(-Math.PI / 2);
        ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(s.ylabel, 0, 0); ctx.restore();
      }
    }
    function drawMarker() {
      const m = st.marker, r = R();
      if (!m) return;
      ctx.strokeStyle = "rgba(230,40,40,0.9)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      const px = X(m[0]);
      ctx.moveTo(px, r.y); ctx.lineTo(px, r.y + r.h);
      if (m.length > 1) { const py = Y(m[1]); ctx.moveTo(r.x, py); ctx.lineTo(r.x + r.w, py); }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    function drawHandles() {
      for (const h of st.handles) {
        h.pts.forEach((p, i) => {
          const px = X(p[0]), py = Y(p[1]);
          if (h.small || h.kind === "pointset") {
            ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 2 * Math.PI);
            ctx.fillStyle = "rgba(255,255,255,0.9)"; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#111"; ctx.stroke();
            return;
          }
          ctx.beginPath(); ctx.arc(px, py, 6, 0, 2 * Math.PI);
          ctx.fillStyle = "rgba(255,255,255,0.92)"; ctx.fill();
          ctx.lineWidth = 2; ctx.strokeStyle = "#111"; ctx.stroke();
          ctx.beginPath(); ctx.arc(px, py, 2, 0, 2 * Math.PI); ctx.fillStyle = "#111"; ctx.fill();
          ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
          ctx.fillStyle = "#111";
          if (h.label) ctx.fillText(h.pts.length > 1 && h.kind !== "pointset" ? `${h.label}${i}` : h.label, px + 8, py - 4);
        });
      }
    }
    function drawLayer(L) {
      if (L.dim === 3 && st.spec && st.spec.space && st.cam) L = { ...L, xy: project3(L.xy, st.spec.space, st.cam) };
      if (L.type === "raster") {
        const e = L.extent;
        ctx.imageSmoothingEnabled = L.smooth !== false;
        const top = Math.min(Y(e[2]), Y(e[3])), bottom = Math.max(Y(e[2]), Y(e[3]));
        ctx.drawImage(L.bmp, X(e[0]), top, X(e[1]) - X(e[0]), bottom - top);
      } else if (L.type === "lines") drawLines(L);
      else if (L.type === "points") drawPoints(L);
      else if (L.type === "texts") drawTexts(L);
    }
    function fitAspect(v, r, aspect) {
      // letterbox an extent to the aspect of a rectangle (equal scales on both axes)
      if (aspect !== "equal") return v.slice();
      const sx = (v[1] - v[0]) / r.w, sy = (v[3] - v[2]) / r.h, s = Math.max(sx, sy);
      const cx = (v[0] + v[1]) / 2, cy = (v[2] + v[3]) / 2;
      return [cx - s * r.w / 2, cx + s * r.w / 2, cy - s * r.h / 2, cy + s * r.h / 2];
    }
    const LABEL_H = 14, GAP = 6;
    function cellRect(i) {
      const sh = st.sheet, c = i % sh.cols, row = Math.floor(i / sh.cols);
      return { x: c * (sh.tw + GAP), y: row * (sh.th + LABEL_H + GAP), w: sh.tw, h: sh.th };
    }
    function drawSheet() {
      const sh = st.sheet;
      ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "center"; ctx.textBaseline = "top";
      for (let i = 0; i < sh.n; i++) {
        const r = cellRect(i), cell = st.cells[i];
        ctx.fillStyle = "#f4f4f4"; ctx.fillRect(r.x, r.y, r.w, r.h);
        if (cell) {
          F = { r, v: fitAspect(cell.spec.extent, r, cell.spec.aspect), ydown: !!cell.spec.ydown };
          ctx.save(); ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
          for (const L of cell.layers) drawLayer(L);
          ctx.restore();
          F = null;
        }
        ctx.strokeStyle = i === st.selected ? "#e63946" : "#d0d0d0"; ctx.lineWidth = i === st.selected ? 2 : 1;
        ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
        ctx.fillStyle = "#444"; ctx.fillText(sh.labels[i] || "", r.x + r.w / 2, r.y + r.h + 1);
      }
    }
    function draw() {
      if (!W) return;
      if (st.sheet) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        drawSheet();
        return;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const r = R();
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(r.x, r.y, r.w, r.h);
      if (st.view) {
        ctx.save();
        ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
        for (const L of st.layers) {
          drawLayer(L);
        }
        drawMarker();
        drawHandles();
        drawTitle();
        ctx.restore();
        drawAxes();
      }
      if (st.error) {
        ctx.fillStyle = "rgba(255,240,240,0.95)";
        ctx.fillRect(r.x + 8, r.y + 8, r.w - 16, 64);
        ctx.fillStyle = "#a00"; ctx.font = "12px ui-monospace, monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "top";
        st.error.split("\n").slice(-3).forEach((line, i) => ctx.fillText(line.slice(0, 80), r.x + 14, r.y + 14 + 16 * i));
      }
    }
    function updateStatus() {
      const parts = [];
      if (st.cursor && st.view && !(st.spec && st.spec.space)) {
        const s = ticks(st.view[0], st.view[1], 400).step;
        parts.push(`${fmt(IX(st.cursor[0]), s)}, ${fmt(IY(st.cursor[1]), s)}`);
      }
      if (st.sheet) { status.textContent = `${st.cells.filter(Boolean).length}/${st.sheet.n} computed · click a thumbnail to open it`; return; }
      if (st.anim) parts.push(`frame ${st.fi + 1}/${st.anim.n} · ${st.frames.filter(Boolean).length} computed`);
      else if (st.spec && st.spec.space) parts.push("drag: rotate · scroll: zoom · double-click: reset");
      else parts.push("scroll: zoom · drag: pan · double-click: reset" +
        (st.handles.some((h) => h.kind === "pointset") ? " · click: add point · right-click: remove" : ""));
      status.textContent = parts.join("   ");
    }

    // -- data from Python ------------------------------------------------------------
    let decodeSeq = 0;
    async function onSpec() {
      const spec = model.get("spec");
      st.updates++;
      if (!spec || !spec.extent) return;
      const my = ++decodeSeq;
      const layers = spec.req === -1 && st.spec ? st.layers : await decode(spec, model.get("blobs"));
      if (my !== decodeSeq) return;
      const fromRequest = spec.req !== null && spec.req !== undefined && spec.req !== -1;
      if (fromRequest && spec.req === st.lastSent) {
        st.inflight = false;
        clearTimeout(st.timer);
        if (!st.pending) st.view = spec.extent.slice();
      } else if (!fromRequest && spec.req !== -1) {
        st.view = spec.extent.slice();
      } else if (!st.view) st.view = spec.extent.slice();
      if (spec.home) st.home = spec.home.slice();
      if (spec.space && (!st.cam || !st.spec || !st.spec.space)) st.cam = { az: spec.space.az, el: spec.space.el };
      st.spec = spec;
      st.layers = layers;
      st.marker = spec.marker || null;
      st.error = spec.error || null;
      if (spec.anim && (!st.anim || st.anim.n !== spec.anim.n || st.anim.fps !== spec.anim.fps)) startAnim(spec.anim);
      if (!spec.anim && st.anim) stopAnim();
      if (spec.sheet) {
        const fresh = !st.sheet || st.sheet.key !== spec.sheet.key;
        st.sheet = spec.sheet;
        st.selected = spec.sheet.selected;
        if (fresh) { st.cells = new Array(spec.sheet.n).fill(null); resize(); model.send({ kind: "ready" }); }
      } else if (st.sheet) { st.sheet = null; st.cells = []; resize(); }
      draw();
      st.drawnAt = performance.now();
      updateStatus();
      if (spec.gen !== undefined) model.send({ kind: "ack", gen: spec.gen });
      pump();
    }
    function request(final, home = false) {
      if (st.anim || st.sheet || (st.spec && st.spec.space)) return;
      st.pending = { extent: st.view.slice(), final, home };
      pump();
      if (!st.following) broadcast(final);
    }
    async function broadcast(final) {
      for (const ref of model.get("links") || []) {
        try {
          const m = await host.getModel(ref);
          m.set("follow", { view: st.view.slice(), final, t: performance.now() });
        } catch (err) { console.warn("[mathillustrator] link", err); }
      }
    }
    model.on("change:follow", () => {
      const f = model.get("follow");
      if (!f || !f.view || !st.view || st.anim || st.sheet) return;
      st.view = f.view.slice();
      draw();
      st.following = true;
      request(f.final);
      st.following = false;
    });
    function pump() {
      if (st.inflight || !st.pending) return;
      const p = st.pending;
      st.pending = null;
      st.inflight = true;
      st.lastSent = ++st.req;
      model.send({ kind: "view", req: st.lastSent, ...p });
      st.timer = setTimeout(() => { st.inflight = false; pump(); }, 5000);
    }

    // -- handles (parameters drawn on the picture) -------------------------------------
    const listeners = [];
    async function loadHandles() {
      for (const [m, f] of listeners.splice(0)) m.off("change:value", f);
      const hs = [];
      for (const h of model.get("handles") || []) {
        try {
          const m = await host.getModel(h.ref);
          const read = () => { const v = m.get("value"); return h.kind === "complex" ? [v.slice()] : v.map((p) => p.slice()); };
          const item = { ...h, model: m, pts: read() };
          const f = () => { if (!(st.drag && st.drag.h === item)) { item.pts = read(); draw(); } };
          m.on("change:value", f);
          listeners.push([m, f]);
          hs.push(item);
        } catch (err) { console.warn("[mathillustrator] handle", err); }
      }
      st.handles = hs;
      draw();
    }
    let writeQueued = null;
    function writeHandle(item) {
      writeQueued = item;
      requestAnimationFrame(() => {
        if (!writeQueued) return;
        const it = writeQueued; writeQueued = null;
        it.model.set("value", it.kind === "complex" ? it.pts[0].slice() : it.pts.map((p) => p.slice()));
        it.model.save_changes();
        st.wroteAt = performance.now();
      });
    }
    function hit(px, py) {
      for (const h of st.handles) for (let i = 0; i < h.pts.length; i++) {
        const dx = X(h.pts[i][0]) - px, dy = Y(h.pts[i][1]) - py;
        if (dx * dx + dy * dy < 100) return { h, i };
      }
      return null;
    }
    async function writeCellTargets(i) {
      for (const t of model.get("targets") || []) {
        if (!t.values) continue;
        try {
          const m = await host.getModel(t.ref);
          m.set("value", t.values[i]);
          m.save_changes();
        } catch (err) { console.warn("[mathillustrator] target", err); }
      }
    }
    async function writeTargets(x, y) {
      for (const t of model.get("targets") || []) {
        if (t.values) continue;
        try {
          const m = await host.getModel(t.ref);
          let v = t.map === "complex" ? [x, y] : t.map === "x" ? x : y;
          if (t.kind === "integer") v = Math.round(v);
          m.set("value", v);
          m.save_changes();
        } catch (err) { console.warn("[mathillustrator] target", err); }
      }
    }

    // -- pointer interaction ------------------------------------------------------------
    const local = (e) => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    const inPlot = (p) => { const r = R(); return p[0] >= r.x && p[0] <= r.x + r.w && p[1] >= r.y && p[1] <= r.y + r.h; };
    canvas.addEventListener("contextmenu", (e) => { if (st.handles.some((h) => h.kind === "pointset")) e.preventDefault(); });
    canvas.addEventListener("pointerdown", (e) => {
      if (st.sheet) {
        const p = local(e);
        for (let i = 0; i < st.sheet.n; i++) {
          const r = cellRect(i);
          if (p[0] >= r.x && p[0] <= r.x + r.w && p[1] >= r.y && p[1] <= r.y + r.h + LABEL_H) {
            st.selected = i; draw();
            model.send({ kind: "cell", i });
            writeCellTargets(i);
            break;
          }
        }
        return;
      }
      if (!st.view) return;
      const p = local(e);
      const hh = hit(p[0], p[1]);
      if (hh && hh.h.kind === "pointset" && (e.button === 2 || e.altKey)) {
        hh.h.pts.splice(hh.i, 1);
        writeHandle(hh.h);
        draw();
        e.preventDefault();
        return;
      }
      if (hh) st.drag = { type: "handle", ...hh };
      else if (inPlot(p) && st.spec && st.spec.space) st.drag = { type: "rotate", start: p, cam0: { ...st.cam }, moved: false };
      else if (inPlot(p)) st.drag = { type: "pan", start: p, v0: st.view.slice(), moved: false };
      else return;
      canvas.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    canvas.addEventListener("pointermove", (e) => {
      const p = local(e);
      st.cursor = inPlot(p) ? p : null;
      const d = st.drag;
      if (d && d.type === "handle") {
        d.h.pts[d.i] = [IX(p[0]), IY(p[1])];
        writeHandle(d.h);
        draw();
      } else if (d && d.type === "rotate") {
        const dx = p[0] - d.start[0], dy = p[1] - d.start[1];
        if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
        st.cam = { az: d.cam0.az - dx * 0.01, el: Math.max(-1.55, Math.min(1.55, d.cam0.el + dy * 0.01)) };
        draw();
      } else if (d && d.type === "pan" && !st.anim) {
        const dx = p[0] - d.start[0], dy = p[1] - d.start[1];
        if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
        if (d.moved) {
          const r = R(), v = d.v0;
          const sx = (v[1] - v[0]) / r.w, sy = (v[3] - v[2]) / r.h;
          const yshift = (st.spec && st.spec.zoom === "x") ? 0 : (st.spec && st.spec.ydown ? -dy : dy) * sy;
          st.view = [v[0] - dx * sx, v[1] - dx * sx, v[2] + yshift, v[3] + yshift];
          draw();
          request(false);
        }
      }
      updateStatus();
    });
    const end = (e) => {
      const d = st.drag;
      st.drag = null;
      if (!d) return;
      if (d.type === "handle") { writeHandle(d.h); return; }
      if (d.type === "rotate") return;
      if (d.moved) { request(true); return; }
      const p = local(e);
      const x = IX(p[0]), y = IY(p[1]);
      const set = st.handles.find((h) => h.kind === "pointset");
      if (set && e.button === 0 && !e.altKey) {  // a point set on this view: a click adds a point
        set.pts.push([x, y]);
        writeHandle(set);
        draw();
        return;
      }
      model.send({ kind: "click", x, y });
      writeTargets(x, y);
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", () => (st.drag = null));
    canvas.addEventListener("pointerleave", () => { st.cursor = null; updateStatus(); });
    canvas.addEventListener("wheel", (e) => {
      if (!st.view || st.anim || st.sheet) return;
      const p = local(e);
      if (!inPlot(p)) return;
      e.preventDefault();
      const f = Math.exp(Math.max(-1, Math.min(1, e.deltaY * 0.002)));
      const cx = IX(p[0]), cy = IY(p[1]), v = st.view;
      const xOnly = st.spec && st.spec.zoom === "x";
      st.view = [cx - (cx - v[0]) * f, cx + (v[1] - cx) * f,
        xOnly ? v[2] : cy - (cy - v[2]) * f, xOnly ? v[3] : cy + (v[3] - cy) * f];
      draw();
      request(false);
      clearTimeout(st.finalTimer);
      st.finalTimer = setTimeout(() => request(true), 250);
    }, { passive: false });
    canvas.addEventListener("dblclick", () => {
      if (!st.home || st.anim || st.sheet) return;
      if (st.spec && st.spec.space) st.cam = { az: st.spec.space.az, el: st.spec.space.el };
      st.view = st.home.slice();
      draw();
      request(true, true);
    });

    // -- animation ----------------------------------------------------------------------
    const bar = document.createElement("div");
    bar.className = "mi-anim";
    const play = document.createElement("button");
    const scrub = document.createElement("input");
    scrub.type = "range"; scrub.min = 0; scrub.step = 1;
    const save = document.createElement("button");
    save.className = "mi-save"; save.textContent = "video";
    save.title = "export the animation as an mp4 video";
    save.addEventListener("click", () => { save.disabled = true; save.textContent = "…"; model.send({ kind: "export" }); });
    bar.append(play, scrub, save);
    function showFrame(i) {
      const f = st.frames[i];
      if (!f) return;
      st.fi = i;
      st.layers = f;
      scrub.value = i;
      draw();
      updateStatus();
    }
    function startAnim(a) {
      st.anim = a;
      save.style.display = a.export ? "" : "none";
      st.frames = new Array(a.n).fill(null);
      scrub.max = a.n - 1;
      play.textContent = "❚❚";
      st.playing = true;
      root.appendChild(bar);
      clearInterval(st.playTimer);
      st.playTimer = setInterval(() => {
        if (!st.playing) return;
        const n = st.frames.length;
        for (let k = 1; k <= n; k++) { const j = (st.fi + k) % n; if (st.frames[j]) { showFrame(j); break; } }
      }, 1000 / a.fps);
      model.send({ kind: "ready" });
    }
    function stopAnim() { clearInterval(st.playTimer); st.anim = null; bar.remove(); }
    play.addEventListener("click", () => { st.playing = !st.playing; play.textContent = st.playing ? "❚❚" : "▶"; });
    scrub.addEventListener("input", () => { st.playing = false; play.textContent = "▶"; showFrame(+scrub.value); });
    model.on("msg:custom", async (msg, buffers) => {
      if (msg.kind === "cell" && st.sheet && msg.key === st.sheet.key) {
        st.cells[msg.i] = { spec: msg.spec, layers: await decode(msg.spec, buffers) };
        draw();
        updateStatus();
        return;
      }
      if (msg.kind === "export") {
        if (msg.error) { save.disabled = false; save.textContent = "video"; st.error = msg.error; draw(); return; }
        save.textContent = `${Math.round((100 * msg.done) / msg.n)}%`;
        return;
      }
      if (msg.kind === "video") {
        const url = URL.createObjectURL(new Blob([view(buffers[0])], { type: msg.mime }));
        const a = document.createElement("a");
        a.href = url; a.download = msg.name; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        st.exported = buffers[0].byteLength;
        save.disabled = false; save.textContent = "video";
        return;
      }
      if (msg.kind === "frame" && st.anim) {
        const layers = await decode(msg.spec, buffers);
        layers.title = msg.spec.title || "";
        st.frames[msg.i] = layers;
        updateStatus();
      }
    });

    // spec and blobs may arrive in separate messages: redraw on either, once per tick
    let scheduled = false;
    const schedule = () => { if (scheduled) return; scheduled = true; setTimeout(() => { scheduled = false; onSpec(); }, 0); };
    model.on("change:spec", schedule);
    model.on("change:blobs", schedule);
    model.on("change:width", resize);
    model.on("change:height", resize);
    model.on("change:handles", loadHandles);
    resize();
    await onSpec();
    await loadHandles();
    return () => {
      clearInterval(st.playTimer);
      const all = window.__miViewers, i = all.indexOf(st);
      if (i >= 0) all.splice(i, 1);  // a viewer that is gone must not keep its pictures
      for (const [m, f] of listeners) m.off("change:value", f);
    };
  },
};
