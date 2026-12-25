// Editor gambar AXIRO. Seluruh gambar dan ekspor dibuat mesin Rust `axiro-plot`;
// berkas ini hanya menampilkan SVG-nya dan mengirim suntingan pengguna.
(function () {
"use strict";
const call = (c, a) => window.__TAURI__ && window.__TAURI__.core ? window.__TAURI__.core.invoke(c, a) : Promise.reject(new Error("Gambar hanya tersedia di aplikasi AXIRO Studio."));
const LOOK = { paper: ["#000000", "#d9d9d9", false, "box"], classic: ["#262626", "#dfdfdf", true, "box"], soft: ["#262626", "#ffffff", true, "none"], dark: ["#e2e8f0", "#24314a", true, "axes"], gray: ["#000000", "#d9d9d9", false, "axes"] };
let OPT = { sizes: [], maps: ["viridis"] };
const ready = call("fig_options").then((o) => { OPT = o; }).catch(() => {});
let uid = 0;
/** Letak data <-> kertas, dari batas sumbu yang dikirim mesin gambar. */
const lg = (A, v) => A.log ? Math.log10(v) : v;
const fwd = (A, a, b) => (v) => a + ((lg(A, v) - lg(A, A.lo)) / (lg(A, A.hi) - lg(A, A.lo))) * (b - a);
const bwd = (A, a, b) => (p) => { const t = lg(A, A.lo) + ((p - a) / (b - a)) * (lg(A, A.hi) - lg(A, A.lo)); return A.log ? 10 ** t : t; };

// ---------------------------------------------------------------- editor
const el = (t, p = {}, ...k) => { const e = document.createElement(t); for (const [a, v] of Object.entries(p)) if (a.startsWith("on")) e.addEventListener(a.slice(2), v); else if (a in e && a !== "list") e[a] = v; else e.setAttribute(a, v); e.append(...k); return e; };
const getP = (o, p) => p.split(".").reduce((a, k) => a?.[k], o);
const setP = (o, p, v) => { const k = p.split("."), l = k.pop(); k.reduce((a, q) => (a[q] ??= {}), o)[l] = v; };
class Editor {
  constructor(host, fig, opt = {}) {
    this.host = host; this.f = fig; this.opt = opt; this.edits = fig._edits || {}; this.seq = 0; this.undo = []; this.redo = []; this.sel = { tab: "Figure", pi: 0, si: 0 };
    host.replaceChildren(); host.classList.add("fig-ed");
    this.view = el("div", { className: "fig-view" }); this.tip = el("div", { className: "fig-tip", hidden: true }); this.stage = el("div", { className: "fig-stage" }, this.view, this.tip);
    this.side = el("div", { className: "fig-side" }); this.msg = el("span", { className: "fig-msg" }); this.dpi = el("select", { title: "Resolusi PNG" }, ...[150, 300, 600, 1200].map((d) => el("option", { value: d, textContent: `${d} dpi`, selected: d === 600 })));
    const b = (t, h, f) => el("button", { className: "fig-btn", textContent: t, title: h, onclick: f });
    host.append(el("div", { className: "fig-bar" }, b("Undo", "Ctrl+Z", () => this.step(this.undo, this.redo)), b("Redo", "Ctrl+Y", () => this.step(this.redo, this.undo)), b("Reset view", "Kembalikan batas sumbu", () => this.resetView()), ...(opt.undock ? [b("Undock", "Buka di jendela sendiri", () => opt.undock(this.f))] : []), el("span", { className: "fig-sp" }), this.msg, b("SVG", "Vektor", () => this.save("svg")), b("PDF", "Vektor, siap untuk \\includegraphics di LaTeX", () => this.save("pdf")), this.dpi, b("PNG", "Raster dengan informasi DPI", () => this.save("png"))), el("div", { className: "fig-main" }, this.stage, this.side));
    this.stage.addEventListener("wheel", (e) => this.wheel(e), { passive: false }); this.stage.addEventListener("pointerdown", (e) => this.down(e)); this.stage.addEventListener("pointermove", (e) => this.hover(e)); this.stage.addEventListener("pointerleave", () => (this.tip.hidden = true)); this.stage.addEventListener("dblclick", () => this.resetView());
    host.tabIndex = -1; host.addEventListener("keydown", (e) => { if (!(e.ctrlKey || e.metaKey) || /INPUT|SELECT/.test(e.target.tagName)) return; if (e.key === "z") { e.preventDefault(); this.step(this.undo, this.redo); } if (e.key === "y") { e.preventDefault(); this.step(this.redo, this.undo); } });
    this.ro = new ResizeObserver(() => this.draw()); this.ro.observe(this.stage); this.panel(); this.draw();
  }
  destroy() { this.dead = true; this.ro.disconnect(); this.host.replaceChildren(); }
  say(t, bad) { this.msg.textContent = t; this.msg.classList.toggle("bad", !!bad); }
  set(path, v, group) { const old = getP(this.f, path); if (JSON.stringify(old) === JSON.stringify(v)) return; const last = this.undo[this.undo.length - 1]; if (!(group && last && last.group === group)) { this.undo.push({ group, ch: [] }); this.redo = []; } this.undo[this.undo.length - 1].ch.push([path, old, v]); setP(this.f, path, v); this.edits[path] = v; this.f._edits = this.edits; this.draw(); this.opt.change?.(this.f); }
  step(a, b) { const s = a.pop(); if (!s) return; const r = s.ch.slice().reverse().map(([p, o, v]) => [p, v, o]); for (const [p, , v] of r) { setP(this.f, p, v); this.edits[p] = v; } b.push({ ch: r }); this.panel(); this.draw(); this.opt.change?.(this.f); }
  /** Satu permintaan gambar berjalan pada satu waktu; hanya keadaan terakhir yang digambar ulang. */
  async draw() {
    const w = this.stage.clientWidth - 32, h = this.stage.clientHeight - 32; if (w < 50 || h < 50) return;
    if (this.busy) { this.again = true; return; }
    this.busy = true;
    try {
      const k = Math.min(w / (this.f.w * 72 / 25.4), h / (this.f.h * 72 / 25.4));
      const r = await call("fig_render", { id: this.f._id, edits: this.edits, width: (this.f.w * 72 / 25.4) * k, uid: `e${++uid}` });
      if (this.dead) return;
      this.k = k; this.view.innerHTML = r.svg; if (this.bad) { this.say(""); this.bad = false; }
      this.hot = r.hot.map((q) => { const p = this.f.panels[q.pi]; if (q.kind !== "2d") return Object.assign(q, { none: q.kind !== "3d", d3: q.kind === "3d" });
        const ser = p.series.map((s, i) => [s, i]).filter(([s]) => s.show !== false); const y1 = q.y + q.h;
        return Object.assign(q, { ser, mx: fwd(q.xa, q.x, q.x + q.w), my: fwd(q.ya, y1, q.y), my2: q.y2 && fwd(q.y2, y1, q.y), ix: bwd(q.xa, q.x, q.x + q.w), iy: bwd(q.ya, y1, q.y) }); });
    } catch (e) { this.say(e.message || String(e), 1); this.bad = true; }
    finally { this.busy = false; if (this.again && !this.dead) { this.again = false; this.draw(); } }
  }
  pt(h, s, i) { const c = s.cats && h.cats ? h.cats.indexOf(s.cats[i]) : s.x[i]; return [h.mx(c), (s.right && h.my2 ? h.my2 : h.my)(s.y[i])]; }
  at(e) { const r = this.view.getBoundingClientRect(); return [(e.clientX - r.left) / this.k, (e.clientY - r.top) / this.k]; }
  hit([x, y]) { return (this.hot || []).find((h) => !h.none && x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h); }
  wheel(e) { const p = this.at(e), h = this.hit(p); if (!h || h.d3) return; e.preventDefault(); const z = Math.exp(Math.sign(e.deltaY) * 0.15); const g = `w${h.pi}`; const go = (A, i, a, b, ax) => { if (A.cat) return; const lo = i(a), hi = i(b); this.set(`panels.${h.pi}.${ax}.min`, lo, g); this.set(`panels.${h.pi}.${ax}.max`, hi, g); }; go(h.xa, h.ix, p[0] + (h.x - p[0]) * z, p[0] + (h.x + h.w - p[0]) * z, "x"); go(h.ya, h.iy, p[1] + (h.y + h.h - p[1]) * z, p[1] + (h.y - p[1]) * z, "y"); this.panel(); }
  resetView() { this.f.panels.forEach((p, i) => { for (const a of ["x", "y"]) for (const q of ["min", "max"]) if (p[a][q] != null) this.set(`panels.${i}.${a}.${q}`, null, "reset"); }); this.undo.length && (this.undo[this.undo.length - 1].group = null); this.panel(); }
  down(e) {
    const p0 = this.at(e), id = e.target.closest?.("[data-id]")?.dataset.id, h = this.hit(p0);
    if (id) { const s = /^s(\d+)\.(\d+)$/.exec(id); if (s) { this.sel = { tab: "Series", pi: +s[1], si: +s[2] }; this.panel(); } else if (id.startsWith("panels.") || id === "title") { this.sel.tab = id === "title" ? "Figure" : "Axes"; this.sel.pi = +(id.split(".")[1] || 0); this.panel(); this.side.querySelector(`[data-path="${id}"]`)?.focus(); return; } }
    else if (h && h.ser) { const s = this.near(h, p0); if (s !== null) { this.sel = { tab: "Series", pi: h.pi, si: s }; this.panel(); } }
    if (!h) return; const g = `d${Math.random()}`, pi = h.pi, box = id === `legend${pi}` && h.leg; if (box) { this.sel = { tab: "Legend", pi, si: 0 }; this.panel(); } const q = this.f.panels[pi], az = q.az, el0 = q.el;
    const mv = (ev) => { const p = this.at(ev), dx = p[0] - p0[0], dy = p[1] - p0[1]; if (Math.hypot(dx, dy) < 1.5) return; if (box) this.set(`panels.${pi}.legend.pos`, [(box[0] + dx - h.x) / h.w, (box[1] + dy - h.y) / h.h], g); else if (h.d3) { this.set(`panels.${pi}.az`, Math.round(az + dx), g); this.set(`panels.${pi}.el`, Math.round(Math.max(-5, Math.min(90, el0 + dy))), g); } else { if (!h.xa.cat) { this.set(`panels.${pi}.x.min`, h.ix(h.x - dx), g); this.set(`panels.${pi}.x.max`, h.ix(h.x + h.w - dx), g); } this.set(`panels.${pi}.y.min`, h.iy(h.y + h.h - dy), g); this.set(`panels.${pi}.y.max`, h.iy(h.y - dy), g); } };
    const up = () => { removeEventListener("pointermove", mv); removeEventListener("pointerup", up); this.panel(); }; addEventListener("pointermove", mv); addEventListener("pointerup", up);
  }
  /** Kurva terdekat dari penunjuk, agar garis tipis mudah dipilih. */
  near(h, [x, y]) { let b = null, bd = 6 / this.k; for (const [s, si] of h.ser) { if (!s.x || !s.y || s.z || s.k === "note") continue; const st = Math.max(1, Math.floor(s.x.length / 4000)); let pr = null; for (let i = 0; i < s.x.length; i += st) { const p = this.pt(h, s, i), q = ["line", "steps", "band"].includes(s.k) && pr ? pr : p, dx = p[0] - q[0], dy = p[1] - q[1], t = Math.max(0, Math.min(1, ((x - q[0]) * dx + (y - q[1]) * dy) / (dx * dx + dy * dy || 1))), d = Math.hypot(q[0] + t * dx - x, q[1] + t * dy - y); if (d < bd) { bd = d; b = si; } pr = p; } } return b; }
  hover(e) {
    const p = this.at(e), h = this.hit(p); let b = null, bd = 8 / this.k;
    if (h && h.ser) for (const [s] of h.ser) if (s.x && s.y && !s.z && s.k !== "note") for (let i = 0; i < s.x.length; i++) { const q = this.pt(h, s, i), d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; b = [s, i]; } }
    if (!b) { this.tip.hidden = true; return; }
    const [s, i] = b, F = (v) => typeof v === "number" ? String(+v.toPrecision(6)) : v;
    this.tip.textContent = `${s.label ? s.label + "  " : ""}x = ${F(s.cats ? s.cats[i] : s.x[i])}, y = ${F(s.y[i])}${s.k === "errors" && s.e ? " \u00b1 " + F(s.e[i]) : ""}`; this.tip.hidden = false;
    const r = this.stage.getBoundingClientRect(); this.tip.style.left = Math.min(e.clientX - r.left + 12, r.width - this.tip.offsetWidth - 6) + "px"; this.tip.style.top = e.clientY - r.top + 14 + "px";
  }
  row(label, path, kind, o = {}) {
    const v = getP(this.f, path), id = `fg${++uid}`; let i; const put = (x) => { this.set(path, x, `p${path}`); if (o.redraw) this.panel(); };
    if (kind === "text") i = el("input", { value: v ?? "", oninput: () => put(i.value) });
    else if (kind === "num") i = el("input", { type: "number", step: o.step ?? "any", min: o.min ?? "", max: o.max ?? "", value: typeof v === "number" ? +v.toPrecision(7) : "", placeholder: o.ph ?? "auto", oninput: () => { const x = i.value === "" ? null : +i.value; if (x === null ? o.req : !isFinite(x) || (o.min != null && x < o.min) || (o.max != null && x > o.max)) return; put(x); } });
    else if (kind === "check") i = el("input", { type: "checkbox", checked: v ?? o.def ?? false, onchange: () => put(i.checked) });
    else if (kind === "color") i = el("input", { type: "color", value: v || o.def || "#000000", oninput: () => put(i.value) });
    else i = el("select", { onchange: () => put(o.num ? +i.value : i.value) }, ...o.opts.map((q) => { const [a, b] = Array.isArray(q) ? q : [q, q]; return el("option", { value: a, textContent: b, selected: String(v ?? o.def ?? "") === String(a) }); }));
    i.id = id; i.dataset.path = path; return el("div", { className: "fig-row" }, el("label", { htmlFor: id, textContent: label }), i);
  }
  panel() {
    const f = this.f, S = this.side, s = this.sel, keep = document.activeElement?.dataset?.path; s.pi = Math.min(s.pi, f.panels.length - 1); const p = f.panels[s.pi], P = `panels.${s.pi}`, [fg, gr, gOn, frm] = LOOK[f.look] || LOOK.paper, L = { fg, grid: gr, gridOn: gOn, frame: frm }, K = (t) => el("h4", { textContent: t });
    S.replaceChildren(el("div", { className: "fig-tabs", role: "tablist" }, ...["Figure", "Axes", "Series", "Legend"].map((t) => el("button", { role: "tab", ariaSelected: String(t === s.tab), className: t === s.tab ? "on" : "", textContent: t, onclick: () => { s.tab = t; this.panel(); } }))));
    if (s.tab !== "Figure" && f.panels.length > 1) S.append(el("div", { className: "fig-row" }, el("label", { textContent: "Panel" }), el("select", { ariaLabel: "Panel", onchange: (e) => { s.pi = +e.target.value; s.si = 0; this.panel(); } }, ...f.panels.map((q, i) => el("option", { value: i, textContent: `${i + 1}${q.title ? " - " + q.title : ""}`, selected: i === s.pi })))));
    if (s.tab === "Figure") {
      const z = el("select", { ariaLabel: "Ukuran jurnal", onchange: () => { const q = OPT.sizes.find((v) => v[0] === z.value); if (q) { const g = `sz${Math.random()}`; this.set("w", q[2], g); this.set("h", q[3], g); this.panel(); } } }, el("option", { textContent: "Choose...", value: "" }), ...OPT.sizes.map((q) => el("option", { value: q[0], textContent: q[1] })));
      S.append(this.row("Title", "title", "text"), this.row("Show title", "showTitle", "check"), this.row("Style", "look", "sel", { opts: [["paper", "Paper"], ["classic", "Classic"], ["soft", "Soft"], ["dark", "Dark"], ["gray", "Grayscale"]], redraw: 1 }), K("Size"), el("div", { className: "fig-row" }, el("label", { textContent: "Preset" }), z), this.row("Width (mm)", "w", "num", { min: 20, max: 1000, req: 1 }), this.row("Height (mm)", "h", "num", { min: 20, max: 1000, req: 1 }), K("Text"), this.row("Font", "font", "sel", { opts: [...new Set([f.font, "Arial", "Helvetica", "Times New Roman", "Cambria", "Calibri", "Georgia"].map((v) => v === "Helvetica" ? "Arial" : v))] }), this.row("Size (pt)", "fs", "num", { min: 3, max: 60, step: 0.5, req: 1 }), K("Panels"), this.row("Letters", "tags", "sel", { opts: [["", "None"], ["(a)", "(a) (b) (c)"], ["a)", "a) b) c)"], ["a", "a b c"], ["A", "A B C"]] }), this.row("Shared axes", "share", "sel", { opts: [["", "None"], ["x", "X"], ["y", "Y"], ["xy", "X and Y"]] }), K("Export"), this.row("SVG as text", "liveText", "check"), el("p", { className: "fig-hint", textContent: "Label: x^2, x_{ij}, \\alpha, \\bar{x}, $x$ for italics. By default text is exported as shapes, so no fonts are needed." }));
    } else if (s.tab === "Axes") {
      S.append(this.row("Title", `${P}.title`, "text"));
      for (const a of p.series.some((q) => q.k === "surface") ? ["x", "y", "z"] : p.series.some((q) => q.right) ? ["x", "y", "y2"] : ["x", "y"]) S.append(K(a === "y2" ? "Right Y axis" : `${a.toUpperCase()} axis`), this.row("Label", `${P}.${a}.label`, "text"), this.row("Min", `${P}.${a}.min`, "num"), this.row("Max", `${P}.${a}.max`, "num"), ...(a === "z" ? [] : [this.row("Log scale", `${P}.${a}.log`, "check"), this.row("Tick size (pt)", `${P}.${a}.size`, "num", { min: 3, max: 60 })]));
      S.append(K("Grid"), this.row("Show", `${P}.grid.on`, "check", { def: L.gridOn }), this.row("Minor", `${P}.grid.minor`, "check"), this.row("Color", `${P}.grid.color`, "color", { def: L.grid }), this.row("Line", `${P}.grid.dash`, "sel", { opts: [["-", "Solid"], ["--", "Dashed"], [":", "Dotted"], ["-.", "Dash-dot"]] }), this.row("Width (pt)", `${P}.grid.width`, "num", { min: 0.1, max: 10, step: 0.1, ph: "0.5" }), K("Frame"), this.row("Type", `${P}.frame.style`, "sel", { opts: [["box", "Box"], ["axes", "Left + bottom"], ["none", "None"]], def: L.frame }), this.row("Color", `${P}.frame.color`, "color", { def: L.fg }), this.row("Width (pt)", `${P}.frame.width`, "num", { min: 0.1, max: 10, step: 0.1, ph: "0.7" }));
      if (p.series.some((q) => q.k === "surface")) S.append(K("View"), this.row("Azimuth", `${P}.az`, "num", { req: 1 }), this.row("Elevation", `${P}.el`, "num", { min: -5, max: 90, req: 1 }));
    } else if (s.tab === "Series") {
      s.si = Math.min(s.si, p.series.length - 1); const q = p.series[s.si]; if (!q) { S.append(el("p", { className: "fig-hint", textContent: "This panel has no data yet." })); return; } const Q = `${P}.series.${s.si}`;
      S.append(el("div", { className: "fig-row" }, el("label", { textContent: "Series" }), el("select", { ariaLabel: "Series", onchange: (e) => { s.si = +e.target.value; this.panel(); } }, ...p.series.map((r, i) => el("option", { value: i, textContent: `${i + 1}. ${r.label || r.text || r.k}`, selected: i === s.si })))), this.row("Show", `${Q}.show`, "check"));
      if (q.k === "note") S.append(this.row("Text", `${Q}.text`, "text")); else S.append(this.row("Label", `${Q}.label`, "text"));
      if (["line", "points", "steps", "stems", "errors"].includes(q.k)) S.append(this.row("Type", `${Q}.k`, "sel", { opts: q.e ? [["errors", "Error bars"], ["line", "Line"], ["points", "Points"]] : [["line", "Line"], ["points", "Points"], ["steps", "Steps"], ["stems", "Stems"], ["bars", "Bars"]] }));
      if (!["heat", "pie"].includes(q.k)) S.append(this.row("Color", `${Q}.color`, "color", { def: this.hot?.[s.pi]?.colors?.[s.si] || "#000000" }), this.row("Line width (pt)", `${Q}.width`, "num", { min: 0, max: 20, step: 0.1 }));
      if (["line", "steps", "band", "hline", "vline", "contour"].includes(q.k)) S.append(this.row("Line style", `${Q}.dash`, "sel", { opts: [["-", "Solid"], ["--", "Dashed"], [":", "Dotted"], ["-.", "Dash-dot"]] }));
      if (["line", "points", "bars", "steps", "band", "area", "errors"].includes(q.k)) S.append(this.row("Right axis", `${Q}.right`, "check", { redraw: 1 }));
      if (q.k === "bars") S.append(this.row("Stacked", `${Q}.stacked`, "check"), this.row("Hatch", `${Q}.hatch`, "sel", { opts: [["", "None"], ["/", "/"], ["//", "//"], ["\\", "\\"], ["x", "x"], ["xx", "xx"], ["-", "-"], ["|", "|"], [".", "Dots"]] }));
      if (["line", "points", "steps", "stems", "errors", "band"].includes(q.k)) S.append(this.row("Marker", `${Q}.marker`, "sel", { opts: [["", "None"], ["o", "Circle"], ["s", "Square"], ["d", "Diamond"], ["^", "Triangle up"], ["v", "Triangle down"], ["x", "Cross"], ["+", "Plus"]] }), this.row("Marker size (pt)", `${Q}.msize`, "num", { min: 0.2, max: 40, step: 0.1 }));
      if (q.k === "note") S.append(this.row("Size (pt)", `${Q}.msize`, "num", { min: 3, max: 60 })); if (q.z) S.append(this.row("Colormap", `${Q}.map`, "sel", { opts: OPT.maps })); if (q.k === "contour") S.append(this.row("Filled", `${Q}.fill`, "check"), this.row("Levels", `${Q}.nlev`, "num", { min: 1, max: 60, ph: "8" })); if (["heat", "contour"].includes(q.k)) S.append(this.row("Color bar", `${Q}.bar`, "check"));
      if (!["contour", "heat", "hline", "vline", "note", "pie"].includes(q.k)) S.append(this.row("Opacity", `${Q}.alpha`, "num", { min: 0, max: 1, step: 0.05 }));
    } else S.append(this.row("Show", `${P}.legend.show`, "check"), this.row("Position", `${P}.legend.pos`, "sel", { opts: [["best", "Best"], "top right", "top left", "bottom right", "bottom left", "top", "bottom", "left", "right"].concat(Array.isArray(p.legend.pos) ? [[p.legend.pos, "Custom (dragged)"]] : []) }), this.row("Frame", `${P}.legend.frame`, "check"), this.row("Text size (pt)", `${P}.legend.size`, "num", { min: 3, max: 60 }), this.row("Columns", `${P}.legend.cols`, "num", { min: 1, max: 8, step: 1, req: 1 }), el("p", { className: "fig-hint", textContent: "You can also drag the legend in the figure." }));
    if (keep) S.querySelector(`[data-path="${CSS.escape(keep)}"]`)?.focus();
  }
  async save(ext) {
    this.say("Menyimpan...");
    try { const p = await call("fig_export", { id: this.f._id, edits: this.edits, ext, dpi: +this.dpi.value }); this.say(p ? `Saved: ${p}` : ""); } catch (e) { this.say(e.message || String(e), 1); }
  }
}
function wrap({ id, model }) { return Object.assign(model, { _id: id, _edits: {} }); }
function reapply(f, edits) { for (const [p, v] of Object.entries(edits || {})) { const m = /^panels\.(\d+)(?:\.series\.(\d+))?/.exec(p); if (m && (!f.panels[m[1]] || (m[2] && !f.panels[m[1]].series[m[2]]))) continue; setP(f, p, v); f._edits[p] = v; } return f; }
window.AxFigure = {
  Editor, reapply, wrap, ready,
  build: async (raw) => wrap(await call("fig_build", { raw })),
  fromSeries: async (series, mode) => wrap(await call("fig_from_series", { series, mode })),
  thumb: async (f, width) => (await call("fig_render", { id: f._id, edits: f._edits, width, uid: `t${++uid}` })).svg,
};
})();
