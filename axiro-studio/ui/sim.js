// Simulasi 3D: gambar datang dari mesin AXIRO (Rust); berkas ini hanya menampilkan dan mengendalikannya.
const Sim = (() => {
  const $ = id => document.getElementById(id);
  const C = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#b58900", "#56b4e9", "#8b5cf6", "#64748b"];
  const CD = ["#4cb4f0", "#ff8a3d", "#2dd4a0", "#e59cc5", "#f0c040", "#8ad0ff", "#a78bfa", "#94a3b8"];
  let on = false, looping = false, running = false, info = null, series = [], gen = 0, id = 0, floor = 0, have = "";
  let turn = [0, 0, 1], pan = [0, 0], at = null, scale = 1, play = null, camKey = "", cards = "", knobKey = null, slow = 0, wish = null, saving = false;
  let simFolderDir = null, simFolderVisible = false;

  const dark = () => document.body.dataset.theme !== "light";
  const send = (action, value = null, name = null) => invokeTauri("sim_control", { action, value, name }).catch(say);
  const say = t => { $("simMsg").textContent = t ? String(t) : ""; };
  const fmtT = v => v === null || v === undefined ? "-" : v.toFixed(2);

  function open() { on = true; $("workspace").classList.add("sim-on"); $("simPane").classList.remove("hidden"); have = ""; if (!info && !running) { simFolderVisible = true; loadSimFolder(simFolderDir); } loop(); }
  function close() { on = false; $("workspace").classList.remove("sim-on"); $("simPane").classList.add("hidden"); }

  async function loadSimFolder(dir = null) {
    const listEl = $("simFolderList"), pathEl = $("simFolderPath");
    if (!listEl) return;
    listEl.replaceChildren(el("div", "metric-sub", "Loading 3D simulations folder..."));
    try {
      const res = await invokeTauri("list_sim_folder", { dir: dir || null });
      simFolderDir = dir || (res.dir && !res.dir.includes("(built-in)") ? res.dir : null);
      pathEl.textContent = res.dir || "simulations_3d/";
      if (!res.files || !res.files.length) {
        listEl.replaceChildren(el("div", "metric-sub", "No .axr simulation scripts found in this folder. Click 'New Script' or 'Open Folder...' to choose another folder."));
        return;
      }
      listEl.replaceChildren(...res.files.map(f => {
        const card = el("div", "sim-folder-card");
        card.append(el("b", "", f.title || f.name), el("code", "", f.name));
        const row = el("div", "card-btn-row");
        const bOpen = el("button", "small-btn", "Open Script");
        bOpen.onclick = () => { openTab({ name: f.name, path: f.path || null, content: f.content }); close(); };
        const bRun = el("button", "small-btn go", "Run 3D");
        bRun.onclick = () => { simFolderVisible = false; $("simEmpty").classList.add("hidden"); openTab({ name: f.name, path: f.path || null, content: f.content }); dispatchAction("run-code"); };
        row.append(bOpen, bRun);
        card.append(row);
        return card;
      }));
    } catch (err) {
      listEl.replaceChildren(el("div", "metric-sub", String(err)));
    }
  }

  function size() {
    const r = $("simStage").getBoundingClientRect(), k = Math.min(window.devicePixelRatio || 1, 2) * scale;
    // paling banyak 2,4 juta piksel agar tetap lancar
    const m = Math.min(1, Math.sqrt(2.4e6 / Math.max(1, r.width * r.height * k * k)));
    return [Math.max(64, Math.round(r.width * k * m)), Math.max(64, Math.round(r.height * k * m))];
  }
  function view() { const [w, h] = size(); return { w, h, turn, pan, dark: dark(), at }; }

  async function loop() {
    if (looping) return;
    looping = true;
    while (on || running) {
      try { await frame(); } catch (e) { say(e); await new Promise(r => setTimeout(r, 400)); }
      const idle = !info || (info.done && !play) || (info.pause && !info.done) || !on;
      await new Promise(r => idle ? setTimeout(r, on ? 60 : 120) : requestAnimationFrame(r));
    }
    looping = false;
  }

  async function frame() {
    if (play && info) {
      at = play.t + (performance.now() - play.wall) / 1000 * (+$("simSpeed").value);
      if (at >= info.end) { at = null; play = null; }
    }
    const v = view(), key = JSON.stringify([v.w, v.h, turn, pan, v.dark]);
    if (key !== camKey) { camKey = key; have = ""; }
    const t0 = performance.now();
    const buf = await invokeTauri("sim_frame", { view: { ...v, since: series.map(s => s.d.length), gen, have } });
    if (!buf || !buf.byteLength) { $("simEmpty").classList.toggle("hidden", running); $("simBusy").classList.toggle("hidden", !running); return; }
    const n = new DataView(buf).getUint32(0, true);
    const j = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    if (j.id <= floor) return; // previous simulation frame
    if (j.id !== id) { reset(j); simFolderVisible = false; if (!on) open(); return; }
    if (gen !== j.gen) { gen = j.gen; series = []; }
    j.series.forEach((s, i) => { const q = series[i] || (series[i] = { chart: s.chart, name: s.name, d: [] }); if (s.from <= q.d.length) { q.d.length = s.from; for (const p of s.d) q.d.push(p); } });
    info = j;
    $("simEmpty").classList.toggle("hidden", !simFolderVisible); $("simBusy").classList.add("hidden");
    if (buf.byteLength > 4 + n && key === camKey) {
      const cv = $("simCanvas");
      if (cv.width !== j.w || cv.height !== j.h) { cv.width = j.w; cv.height = j.h; }
      cv.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(buf, 4 + n, j.w * j.h * 4), j.w, j.h), 0, 0);
      have = j.key;
      // Komputer lambat: turunkan ketajaman selama bergerak, kembalikan saat diam
      const ms = performance.now() - t0; slow = slow * 0.85 + ms * 0.15;
      if (!j.done || play) { if (slow > 50 && scale > 0.6) { scale = Math.max(0.6, scale * 0.85); slow = 30; } else if (slow < 16 && scale < 1) { scale = Math.min(1, scale * 1.1); slow = 24; } }
    }
    if ((j.done || j.pause) && !play && scale < 1) scale = 1;
    paint();
  }

  // Simulasi baru dimulai
  function reset(j) {
    id = j.id; series = []; gen = j.gen; at = null; play = null; have = ""; cards = ""; knobKey = null; say("");
    if (wish && wish.title === j.title) { if (wish.run !== undefined) send("run", wish.run); if (wish.speed !== undefined) send("speed", wish.speed); }
    else { wish = { title: j.title }; turn = [0, 0, 1]; pan = [0, 0]; $("simRun").value = j.run === null ? "" : j.run; pickSpeed(j.speed); }
    $("simOut").classList.add("hidden");
  }
  function pickSpeed(v) {
    const s = $("simSpeed");
    if (![...s.options].some(o => +o.value === v)) { const o = new Option(`${v}x`, v); o.dataset.own = 1; s.add(o); }
    s.value = String(v);
  }

  function paint() {
    const j = info, live = !j.done;
    $("simTitle").textContent = j.title || "3D Simulation";
    $("simTime").textContent = `t = ${fmtT(j.t)} s`;
    const st = live ? (j.pause ? "Paused" : at !== null ? "Viewing the past" : j.rate && j.rate < j.speed * 0.8 ? `Running at ${j.rate.toPrecision(2)}x` : "Running") : play ? "Replay" : j.busy ? "Finishing" : "Finished";
    $("simState").textContent = st; $("simState").className = "sim-state" + (live && !j.pause ? " go" : "");
    $("simPause").textContent = live ? (j.pause ? "Resume" : "Pause") : play ? "Pause" : "Replay";
    $("simStop").disabled = !j.busy && !running; $("simAgain").disabled = j.busy || running;
    const sl = $("simSeek");
    if (document.activeElement !== sl || at === null) { sl.max = Math.max(j.end, 1e-6); sl.step = Math.max(j.end / 2000, 1e-4); sl.value = at === null ? j.end : at; }
    sl.setAttribute("aria-valuetext", `${fmtT(j.t)} s`);
    $("simEnd").textContent = live && j.run === null ? "until Stop" : `${fmtT(live ? j.run : j.end)} s`;
    labels(j); knobs(j); charts(j);
  }

  function labels(j) {
    const key = JSON.stringify([j.w, j.h, j.cells, j.shows.map(s => [s[0], s[1], s[3]]), j.views]);
    const box = $("simLabels"), glob = $("simNums");
    if (key !== cards) {
      cards = key; box.replaceChildren(); glob.replaceChildren();
      const one = j.views.length === 1;
      const cell = j.cells.map((c, i) => {
        const d = el("div", "sim-cell"); d.style.cssText = `left:${100 * c[0] / j.w}%;top:${100 * c[1] / j.h}%;width:${100 * c[2] / j.w}%;height:${100 * c[3] / j.h}%`;
        if (j.views[i]) d.append(el("b", "", j.views[i]));
        const n = el("dl", "sim-card"); d.append(n); box.append(d); return n;
      });
      j.shows.forEach(s => { const to = s[0] === null ? (one ? cell[0] : glob) : cell[s[0]]; const r = el("div"); r.append(el("dt", "", s[1]), el("dd")); to.append(r); s.box = r; });
      glob.classList.toggle("hidden", !glob.childElementCount);
      cell.forEach(n => n.classList.toggle("hidden", !n.childElementCount));
      labels.dd = j.shows.map(s => s.box.lastChild);
    }
    j.shows.forEach((s, i) => { const t = s[2] + (s[3] ? ` ${s[3]}` : ""); if (labels.dd[i].textContent !== t) labels.dd[i].textContent = t; });
  }

  function knobs(j) {
    const key = j.knobs.map(k => k[0]).join("|");
    if (key === knobKey) return;
    knobKey = key;
    $("simKnobs").classList.toggle("hidden", !j.knobs.length);
    $("simKnobs").replaceChildren(el("div", "metric-title", "Parameters"), ...j.knobs.map(([n, v, lo, hi], i) => {
      const r = el("div", "sim-knob"), a = document.createElement("input"), out = el("output", "", num(v)), l = el("label", "", n);
      a.type = "range"; a.min = lo; a.max = hi; a.step = (hi - lo) / 200; a.value = v; a.id = `simKnob${i}`; l.htmlFor = a.id;
      a.oninput = () => { out.textContent = num(+a.value); send("knob", +a.value, n); };
      r.append(l, out, a); return r;
    }));
  }

  // Grafik respons: digambar ulang tiap bingkai, paling banyak dua titik per piksel
  function charts(j) {
    const box = $("simCharts");
    while (box.childElementCount < j.charts.length) { const c = document.createElement("canvas"); c.setAttribute("role", "img"); box.append(c); }
    while (box.childElementCount > j.charts.length) box.lastChild.remove();
    j.charts.forEach((c, i) => { box.children[i].setAttribute("aria-label", `Chart ${c.name}`); chart(box.children[i], c, series.filter(s => s && s.chart === i), j); });
  }
  const tick = (a, b, n) => { const r = (b - a) / n, p = 10 ** Math.floor(Math.log10(r)), m = r / p, s = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; const o = []; for (let v = Math.ceil(a / s - 1e-9) * s; v <= b + s * 1e-6; v += s) o.push(Math.abs(v) < s * 1e-6 ? 0 : v); return [o, s]; };
  const text = (v, s) => Math.abs(v) >= 1e5 || (v && Math.abs(v) < 1e-3) ? v.toExponential(1) : v.toFixed(Math.max(0, Math.min(4, -Math.floor(Math.log10(s) + 1e-9))));
  const first = (d, t) => { let a = 0, b = d.length; while (a < b) { const m = (a + b) >> 1; if (d[m][0] < t) a = m + 1; else b = m; } return a; };
  function chart(cv, c, ss, j) {
    const r = cv.getBoundingClientRect(), k = window.devicePixelRatio || 1, W = r.width, H = r.height;
    if (W < 40 || H < 40) return;
    if (cv.width !== Math.round(W * k) || cv.height !== Math.round(H * k)) { cv.width = Math.round(W * k); cv.height = Math.round(H * k); }
    const g = cv.getContext("2d"), dk = dark(), fg = dk ? "#e2e8f0" : "#0f172a", dim = dk ? "#9fb0c6" : "#475569", grid = dk ? "rgba(148,163,184,.16)" : "rgba(71,85,105,.16)", pal = dk ? CD : C;
    g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
    const now = j.t, win = c.window;
    let x0 = 0, x1 = win ? Math.max(now, win) : j.run !== null && !j.done ? j.run : Math.max(j.end, 1e-6);
    if (win) x0 = x1 - win;
    const L = 46, R = 10, B = 32; g.font = "11px 'Segoe UI', system-ui, sans-serif";
    // Judul lalu keterangan garis, pindah baris bila tidak muat
    g.textAlign = "left"; g.textBaseline = "alphabetic"; g.fillStyle = fg; g.font = "600 12px 'Segoe UI', system-ui, sans-serif";
    g.fillText(c.unit ? `${c.name} (${c.unit})` : c.name, 4, 14); g.font = "11px 'Segoe UI', system-ui, sans-serif";
    let T = 24;
    if (ss.length > 1 || (ss[0] && ss[0].name !== c.name)) {
      let x = 4, y = 30;
      ss.forEach((s, i) => { const w = g.measureText(s.name).width + 28; if (x + w > W && x > 4) { x = 4; y += 15; } g.strokeStyle = pal[i % 8]; g.lineWidth = 2.4; g.setLineDash(i > 3 ? [4, 3] : []); g.beginPath(); g.moveTo(x, y - 4); g.lineTo(x + 14, y - 4); g.stroke(); g.setLineDash([]); g.fillStyle = fg; g.fillText(s.name, x + 18, y); x += w + 4; });
      T = y + 9;
    }
    const pw = W - L - R, ph = H - T - B; if (pw < 20 || ph < 20) return;
    const lines = ss.map(s => { const a = Math.max(0, first(s.d, x0) - 1), b = first(s.d, now + 1e-9); return [s.d, a, b, Math.max(1, Math.floor((b - a) / pw))]; });
    let lo = Infinity, hi = -Infinity;
    for (const [d, a, b] of lines) for (let i = a; i < b; i++) { const v = d[i][1]; if (v !== null) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    if (!(lo <= hi)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9 * (1 + Math.abs(hi))) { lo -= 0.5; hi += 0.5; }
    const pad = (hi - lo) * 0.07; lo = c.min ?? lo - pad; hi = c.max ?? hi + pad; if (!(hi > lo)) hi = lo + 1;
    const X = t => L + (t - x0) / (x1 - x0) * pw, Y = v => T + (hi - v) / (hi - lo) * ph;
    g.lineWidth = 1; g.strokeStyle = grid; g.fillStyle = dim;
    const [ty, sy] = tick(lo, hi, Math.max(2, Math.floor(ph / 32))), [tx, sx] = tick(x0, x1, Math.max(2, Math.floor(pw / 58)));
    g.textAlign = "right"; g.textBaseline = "middle"; for (const v of ty) { const y = Math.round(Y(v)) + .5; g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke(); g.fillText(text(v, sy), L - 5, y); }
    g.textAlign = "center"; g.textBaseline = "top"; for (const v of tx) { const x = Math.round(X(v)) + .5; g.beginPath(); g.moveTo(x, T); g.lineTo(x, T + ph); g.stroke(); g.fillText(text(v, sx), Math.min(x, W - 12), T + ph + 4); }
    g.fillText("t (s)", L + pw / 2, T + ph + 18);
    g.save(); g.beginPath(); g.rect(L, T - 1, pw + 1, ph + 2); g.clip(); g.lineJoin = "round"; g.lineWidth = 1.7;
    lines.forEach(([d, a, b, q], i) => {
      g.strokeStyle = pal[i % 8]; g.setLineDash(i > 3 ? [5, 3] : []); g.beginPath(); let pen = false;
      for (let m = a; m < b; m += q) {
        let u = d[m], v = d[m]; for (let e = m + 1; e < Math.min(b, m + q); e++) { if (d[e][1] === null) continue; if (u[1] === null || d[e][1] < u[1]) u = d[e]; if (v[1] === null || d[e][1] > v[1]) v = d[e]; }
        for (const p of u === v ? [u] : u[0] < v[0] ? [u, v] : [v, u]) { if (p[1] === null) { pen = false; continue; } if (pen) g.lineTo(X(p[0]), Y(p[1])); else g.moveTo(X(p[0]), Y(p[1])); pen = true; }
      }
      if (b > a) { const p = d[b - 1]; if (p[1] !== null && pen) g.lineTo(X(p[0]), Y(p[1])); }
      g.stroke();
      if (b > a && d[b - 1][1] !== null) { g.fillStyle = pal[i % 8]; g.beginPath(); g.arc(X(d[b - 1][0]), Y(d[b - 1][1]), 3, 0, 7); g.fill(); }
    });
    g.restore(); g.setLineDash([]); g.strokeStyle = dk ? "#475569" : "#94a3b8"; g.lineWidth = 1; g.strokeRect(L + .5, T + .5, pw, ph);
  }

  function pause() {
    if (!info) return;
    if (!info.done) { send("pause", info.pause ? 0 : 1); if (info.pause) at = null; return; }
    if (play) { play = null; return; }
    play = { t: at !== null && at < info.end - 1e-6 ? at : 0, wall: performance.now() };
  }
  function stop() { play = null; at = null; send("stop"); }

  async function save(kind) {
    if (!info || saving) return;
    saving = true; $("simSave").disabled = true; say(kind === "gif" ? "Preparing GIF..." : "");
    const tm = kind === "gif" ? setInterval(async () => { const p = await invokeTauri("sim_progress"); if (saving && p > 0) say(`Making GIF ${Math.round(100 * p)}%`); }, 300) : 0;
    try { const r = await invokeTauri("sim_export", { kind, view: view(), speed: +$("simSpeed").value }); say(r ? `Saved: ${r}` : ""); } catch (e) { say(e); }
    clearInterval(tm); saving = false; $("simSave").disabled = false;
  }

  // Dipanggil app.js saat program mulai dan selesai
  function started() { running = true; floor = Math.max(floor, id); id = -1; info = null; at = null; play = null; document.body.classList.add("busy"); loop(); }
  function ended(output, error) {
    running = false; document.body.classList.remove("busy"); have = "";
    if (!on) return;
    const o = $("simOut"), t = [output, error && `[Error] ${error}`].filter(Boolean).join("\n");
    o.textContent = t; o.classList.toggle("hidden", !t); o.classList.toggle("bad", !!error);
    if (!info && id === -1) { close(); return; }
    loop();
  }

  function init() {
    const st = $("simStage"); let drag = null;
    st.addEventListener("contextmenu", e => e.preventDefault());
    st.addEventListener("pointerdown", e => { if (e.target.closest("button")) return; drag = { x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey }; st.setPointerCapture(e.pointerId); });
    st.addEventListener("pointermove", e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) { const k = 0.8 / st.clientHeight * turn[2] * (info && info.cells ? info.h / info.cells[0][3] : 1); pan = [pan[0] - dx * k, pan[1] + dy * k]; }
      else turn = [turn[0] - dx * 0.4, Math.max(-140, Math.min(140, turn[1] + dy * 0.3)), turn[2]];
    });
    for (const n of ["pointerup", "pointercancel"]) st.addEventListener(n, () => { drag = null; });
    st.addEventListener("wheel", e => { e.preventDefault(); turn = [turn[0], turn[1], Math.max(0.1, Math.min(8, turn[2] * Math.exp(Math.sign(e.deltaY) * 0.1)))]; }, { passive: false });
    st.addEventListener("dblclick", home);
    st.addEventListener("keydown", e => {
      const m = { ArrowLeft: [-6, 0, 1], ArrowRight: [6, 0, 1], ArrowUp: [0, 4, 1], ArrowDown: [0, -4, 1], "+": [0, 0, 0.9], "=": [0, 0, 0.9], "-": [0, 0, 1.1] }[e.key];
      if (m) { turn = [turn[0] + m[0], turn[1] + m[1], turn[2] * m[2]]; e.preventDefault(); } else if (e.key === " ") { pause(); e.preventDefault(); }
    });
    $("simPause").onclick = pause; $("simStop").onclick = stop; $("simAgain").onclick = () => dispatchAction("run-code");
    $("simHome").onclick = home; $("simClose").onclick = close;
    $("simSpeed").onchange = e => { const v = +e.target.value; if (wish) wish.speed = v; if (play) play = { t: at || 0, wall: performance.now() }; send("speed", v); };
    $("simRun").onchange = e => {
      const s = e.target.value.trim().replace(",", "."), v = s === "" ? null : +s;
      if (v !== null && !(v > 0)) { say("Run time must be a positive number, or empty to run until Stop."); return; }
      say(info && info.done ? "Used on the next run." : ""); if (wish) wish.run = v; send("run", v);
    };
    $("simSeek").oninput = e => { play = null; const v = +e.target.value; at = info && v >= info.end - (info.end / 400) ? null : v; };
    $("simSave").onchange = e => { const k = e.target.value; e.target.value = ""; if (k) save(k); };
    $("simFolderBtn").onclick = () => { simFolderVisible = !simFolderVisible || !info; $("simEmpty").classList.toggle("hidden", !simFolderVisible); if (simFolderVisible) loadSimFolder(simFolderDir); };
    $("simPickFolder").onclick = async () => { try { const picked = await invokeTauri("open_folder_dialog"); if (picked) loadSimFolder(picked); } catch (e) { say(e); } };
    $("simRefreshFolder").onclick = () => loadSimFolder(simFolderDir);
    $("simNew").onclick = () => { close(); dispatchAction("new-sim-file"); };
  }
  function home() { turn = [0, 0, 1]; pan = [0, 0]; }
  return { init, open, close, stop, started, ended, get running() { return running; }, get state() { return info; } };
})();
