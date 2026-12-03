// MathIllustrator parameter control: one widget for every parameter kind.

function fmtNum(x, step) {
  if (!Number.isFinite(x)) return String(x);
  const d = step > 0 ? Math.max(0, Math.min(6, Math.ceil(-Math.log10(step)))) : 3;
  return x.toFixed(d);
}
function fmtComplex(re, im) {
  const s = im < 0 ? "−" : "+";
  return `${re.toFixed(3)} ${s} ${Math.abs(im).toFixed(3)}i`;
}

function slider(model, root, integer) {
  const input = document.createElement("input");
  input.type = "range";
  input.min = model.get("lo"); input.max = model.get("hi");
  input.step = integer ? 1 : (model.get("step") || (model.get("hi") - model.get("lo")) / 1000);
  const out = document.createElement("input");
  out.type = "number"; out.className = "mi-num"; out.step = input.step;
  const sync = () => { const v = model.get("value"); input.value = v; out.value = integer ? v : fmtNum(v, +input.step); };
  const set = (v) => { v = integer ? Math.round(v) : v; model.set("value", v); model.save_changes(); };
  input.addEventListener("input", () => { set(parseFloat(input.value)); out.value = integer ? input.value : fmtNum(+input.value, +input.step); });
  out.addEventListener("change", () => { const v = parseFloat(out.value); if (Number.isFinite(v)) set(v); });
  model.on("change:value", sync);
  sync();
  root.append(input, out);
}

function pad(model, root, mode) {
  // mode: "one" (complex), "many" (fixed number of points), "set" (points can be added / removed)
  const many = mode !== "one";
  const S = 150;
  const [x0, x1, y0, y1] = model.get("extent");
  const h = Math.round(S * (y1 - y0) / (x1 - x0));
  const c = document.createElement("canvas");
  const dpr = window.devicePixelRatio || 1;
  c.width = S * dpr; c.height = h * dpr; c.style.width = S + "px"; c.style.height = h + "px";
  c.className = "mi-pad";
  const out = document.createElement("div");
  out.className = "mi-readout";
  const ctx = c.getContext("2d");
  const toPx = ([x, y]) => [((x - x0) / (x1 - x0)) * S, ((y1 - y) / (y1 - y0)) * h];
  const toW = (px, py) => [x0 + (px / S) * (x1 - x0), y1 - (py / h) * (y1 - y0)];
  const pts = () => (many ? model.get("value") : [model.get("value")]);
  function draw() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, S, h);
    ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, S, h);
    ctx.strokeStyle = "#ccc"; ctx.lineWidth = 1;
    const [ox, oy] = toPx([0, 0]);
    ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.moveTo(0, oy); ctx.lineTo(S, oy); ctx.stroke();
    ctx.strokeStyle = "#e3e3e3";
    ctx.beginPath(); ctx.arc(ox, oy, (S / (x1 - x0)), 0, 2 * Math.PI); ctx.stroke();  // unit circle
    pts().forEach(([x, y]) => {
      const [px, py] = toPx([x, y]);
      ctx.beginPath(); ctx.arc(px, py, mode === "set" ? 4 : 5, 0, 2 * Math.PI); ctx.fillStyle = "#e63946"; ctx.fill();
    });
    const v = pts();
    out.textContent = mode === "set" && v.length > 4
      ? `${v.length} points · click: add · right-click: remove`
      : v.map(([a, b]) => fmtComplex(a, b)).join("\n") + (mode === "set" ? "\nclick: add · right-click: remove" : "");
  }
  let drag = -1;
  const local = (e) => { const b = c.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  const save = (v) => { model.set("value", v); model.save_changes(); draw(); };
  function write(i, p) {
    const w = toW(p[0], p[1]);
    if (many) { const v = model.get("value").map((q) => q.slice()); v[i] = w; save(v); }
    else save(w);
  }
  function nearest(p) {
    let best = -1, bd = Infinity;
    pts().forEach((q, i) => { const [px, py] = toPx(q); const d = (px - p[0]) ** 2 + (py - p[1]) ** 2; if (d < bd) { bd = d; best = i; } });
    return bd < 100 ? best : -1;
  }
  c.addEventListener("contextmenu", (e) => e.preventDefault());
  c.addEventListener("pointerdown", (e) => {
    const p = local(e);
    if (mode === "set") {
      const i = nearest(p);
      if (e.button === 2 || e.altKey) { if (i >= 0) save(model.get("value").filter((_, j) => j !== i)); return; }
      if (i < 0) { save([...model.get("value").map((q) => q.slice()), toW(p[0], p[1])]); drag = model.get("value").length - 1; }
      else drag = i;
    } else drag = many ? nearest(p) : 0;
    if (drag < 0) return;
    c.setPointerCapture(e.pointerId);
    if (mode !== "set") write(drag, p);
  });
  c.addEventListener("pointermove", (e) => { if (drag >= 0) write(drag, local(e)); });
  c.addEventListener("pointerup", () => (drag = -1));
  model.on("change:value", draw);
  draw();
  root.append(c, out);
}

function cells(model, root) {
  // A real vector, matrix or stack of matrices. Drag a cell sideways to change it; double-click to type.
  const box = document.createElement("div");
  box.className = "mi-cells";
  const lo = model.get("lo"), hi = model.get("hi");
  const step = model.get("step") || (hi - lo) / 400;
  const digits = Math.max(1, Math.min(5, Math.ceil(-Math.log10(step)) ));
  const shapeOf = (v) => (Array.isArray(v) ? [v.length, ...shapeOf(v[0])] : []);
  const value = () => model.get("value");
  const shape = shapeOf(value());
  const get = (v, idx) => idx.reduce((a, i) => a[i], v);
  const blocks = shape.length === 3 ? shape[0] : 1;
  const rows = shape.length === 1 ? 1 : shape[shape.length - 2];
  const cols = shape[shape.length - 1];
  const spans = [];
  for (let b = 0; b < blocks; b++) {
    const grid = document.createElement("div");
    grid.className = "mi-matrix";
    grid.style.gridTemplateColumns = `repeat(${cols}, auto)`;
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
      const idx = shape.length === 1 ? [k] : shape.length === 2 ? [r, k] : [b, r, k];
      const cell = document.createElement("span");
      cell.className = "mi-cell";
      cell.tabIndex = 0;
      spans.push([cell, idx]);
      let start = null;
      cell.addEventListener("pointerdown", (e) => { start = { x: e.clientX, v: get(value(), idx), moved: false }; cell.setPointerCapture(e.pointerId); });
      cell.addEventListener("pointermove", (e) => {
        if (!start) return;
        const dx = e.clientX - start.x;
        if (Math.abs(dx) > 2) start.moved = true;
        if (start.moved) set(idx, start.v + dx * step * (e.shiftKey ? 0.05 : 0.5));
      });
      cell.addEventListener("pointerup", () => (start = null));
      cell.addEventListener("dblclick", () => {
        const t = prompt("value", String(get(value(), idx)));
        const x = t === null ? NaN : parseFloat(t);
        if (Number.isFinite(x)) set(idx, x);
      });
      grid.appendChild(cell);
    }
    box.appendChild(grid);
  }
  function set(idx, x) {
    x = Math.round(Math.min(hi, Math.max(lo, x)) / step) * step;
    const v = structuredClone(value());
    let a = v;
    for (let i = 0; i < idx.length - 1; i++) a = a[idx[i]];
    a[idx[idx.length - 1]] = x;
    model.set("value", v);
    model.save_changes();
    sync();
  }
  function sync() { for (const [cell, idx] of spans) cell.textContent = get(value(), idx).toFixed(digits); }
  model.on("change:value", sync);
  sync();
  root.append(box);
}

function text(model, root) {
  const input = document.createElement("input");
  input.type = "text"; input.className = "mi-text"; input.value = model.get("value");
  input.size = Math.max(16, Math.min(48, String(model.get("value")).length + 4));
  let t = null;
  const commit = () => { clearTimeout(t); if (input.value !== model.get("value")) { model.set("value", input.value); model.save_changes(); } };
  input.addEventListener("change", commit);
  input.addEventListener("input", () => { clearTimeout(t); t = setTimeout(commit, 500); });
  model.on("change:value", () => { if (document.activeElement !== input) input.value = model.get("value"); });
  root.append(input);
}

function choice(model, root) {
  const sel = document.createElement("select");
  const opts = model.get("choices");
  opts.forEach((o, i) => { const op = document.createElement("option"); op.value = i; op.textContent = String(o); sel.appendChild(op); });
  const sync = () => { sel.value = opts.findIndex((o) => JSON.stringify(o) === JSON.stringify(model.get("value"))); };
  sel.addEventListener("change", () => { model.set("value", opts[+sel.value]); model.save_changes(); });
  model.on("change:value", sync);
  sync();
  root.append(sel);
}

export default {
  render({ model, el }) {
    const root = document.createElement("div");
    root.className = "mi-param";
    const label = document.createElement("span");
    label.className = "mi-label";
    const setLabel = () => (label.textContent = model.get("label"));
    model.on("change:label", setLabel);
    setLabel();
    root.appendChild(label);
    const kind = model.get("kind");
    if (kind === "real") slider(model, root, false);
    else if (kind === "integer") slider(model, root, true);
    else if (kind === "complex") pad(model, root, "one");
    else if (kind === "points") pad(model, root, "many");
    else if (kind === "pointset") pad(model, root, "set");
    else if (kind === "array") cells(model, root);
    else if (kind === "string") text(model, root);
    else if (kind === "choice") choice(model, root);
    el.appendChild(root);
  },
};
