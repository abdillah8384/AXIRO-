const SERIES_COLORS = ["#22d3ee", "#10b981", "#f59e0b", "#a78bfa", "#f472b6", "#38bdf8", "#fb7185"];

const BLANK_TEMPLATE = `// New AXIRO Script
// Press F5 or click Run to execute.
print("Hello from AXIRO!")

x = 3.14159265
print("sin(x/2) = " + sin(x / 2.0))
`;

const PLOT_TEMPLATE = `// Custom Figure Script
t = spread(0, 10, 201)
y1 = evalf("1 - exp(-0.6*t)*cos(2*t)", "t", t)
y2 = evalf("1 - exp(-0.3*t)*cos(1.6*t)", "t", t)

figure "Step response"
    size "ieee1"                  // ieee1 | ieee2 | elsevier1 | springer1 | nature1 | width, height in mm
    line t, y1, label="Proposed"
    line t, y2, label="Baseline", dash="--"
    xaxis "Time, $t$ (s)", min=0, max=10
    yaxis "Voltage, $V_{bus}$ (pu)"
    legend "bottom right"
end
`;

const SIM_TEMPLATE = `// 3D Simulation: Bouncing Ball
scene "Bouncing Ball"
    ball "ball", r=0.12, at=[0, 0, 2], color="orange"
    ground size=4
    chart "Height", series=["z"], y="m"
    run 10                      // seconds; run inf = until Stop is clicked
end

t = 0
dt = 0.002
z = 2
v = 0
while running(t)
    v = v - 9.81 * dt
    z = z + v * dt
    if z < 0.12
        z = 0.12
        v = -0.85 * v
    end
    t = t + dt
    move("ball", [0, 0, z])
    show("height", z, "m")
    show("velocity", v, "m/s")
    trace("Height/z", z)
end
`;

// Multi-tab state: { id, name, path, content, dirty }
let tabs = [];
let activeTabId = null;
let tabCounter = 1;
let untitledCounter = 1;

let monacoEditor = null;
let editorFontSize = 13.5;
let minimapEnabled = true;
let isSyncingEditor = false;

let currentPlotData = {};
let currentChartMode = "line"; // "line" | "scatter" | "bar"
let expandedBounds = null;

const textareaEditor = document.getElementById("codeEditor");
const lineNumbers = document.getElementById("lineNumbers");
const monacoContainer = document.getElementById("monacoContainer");
const consoleOutput = document.getElementById("consoleOutput");
const disasmOutput = document.getElementById("disasmOutput");
const tabsContainer = document.getElementById("tabsContainer");

function invokeTauri(cmd, payload = {}) {
  if (window.__TAURI__ && window.__TAURI__.core) {
    return window.__TAURI__.core.invoke(cmd, payload);
  }
  return Promise.reject("Run inside AXIRO Studio desktop app (cargo tauri dev / Windows installer).");
}

function getActiveTab() {
  return tabs.find(t => t.id === activeTabId) || null;
}

function getCode() {
  return monacoEditor ? monacoEditor.getValue() : textareaEditor.value;
}

// Lokasi berkas tab aktif; null bila tab belum pernah disimpan.
function getScriptPath() {
  const tab = getActiveTab();
  return tab && tab.path ? tab.path : null;
}

// Tab tanpa lokasi tidak punya folder untuk mencari modul dan CSV.
function withSaveHint(err) {
  const msg = String(err);
  if (getScriptPath() || !/Gagal import modul|Gagal membaca CSV|Gagal menyimpan CSV/.test(msg)) return msg;
  return `${msg}\n[Petunjuk] Simpan skrip ini (Ctrl+S) di folder yang sama dengan modul dan datanya, lalu jalankan lagi.`;
}

// Setiap tab punya model Monaco sendiri, jadi riwayat Undo, kursor, dan gulir tidak hilang saat berpindah tab.
function showTab(tab) {
  if (!monacoEditor) { setCodeSilently(tab.content); return; }
  isSyncingEditor = true;
  if (!tab.model) tab.model = monaco.editor.createModel(tab.content, "axiro");
  monacoEditor.setModel(tab.model);
  if (tab.view) monacoEditor.restoreViewState(tab.view);
  isSyncingEditor = false;
}

function setCodeSilently(val) {
  isSyncingEditor = true;
  if (monacoEditor) {
    monacoEditor.setValue(val);
  } else {
    textareaEditor.value = val;
    updateLineNumbers();
  }
  isSyncingEditor = false;
}

function updateLineNumbers() {
  const lines = textareaEditor.value.split("\n").length;
  lineNumbers.textContent = Array.from({ length: lines }, (_, i) => i + 1).join("\n");
}

function renderTabs() {
  tabsContainer.innerHTML = "";
  tabs.forEach(tab => {
    const el = document.createElement("div");
    el.className = "editor-tab" + (tab.id === activeTabId ? " active" : "");
    const label = document.createElement("span");
    label.textContent = (tab.dirty ? "* " : "") + tab.name;
    el.appendChild(label);

    const closeBtn = document.createElement("button");
    closeBtn.className = "tab-close";
    closeBtn.textContent = "x";
    closeBtn.title = "Close Tab";
    closeBtn.addEventListener("click", e => {
      e.stopPropagation();
      closeTab(tab.id);
    });
    el.appendChild(closeBtn);

    el.addEventListener("click", () => switchTab(tab.id));
    tabsContainer.appendChild(el);
  });

  markActiveFile();
  const on = tabsContainer.querySelector(".active");
  if (on) on.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function openTab({ name, path = null, content = "", dirty = false }) {
  // Reuse existing tab if same path or same example name
  const key = p => p && p.replace(/\\/g, "/").toLowerCase();
  const existing = tabs.find(t => (path && key(t.path) === key(path)) || (!path && !t.path && t.name === name));
  if (existing) {
    switchTab(existing.id);
    return;
  }
  const id = tabCounter++;
  tabs.push({ id, name, path, content, dirty });
  switchTab(id);
}

function switchTab(id) {
  Sim.close();
  const cur = getActiveTab();
  if (cur) { cur.content = getCode(); if (monacoEditor && cur.model) cur.view = monacoEditor.saveViewState(); }
  activeTabId = id;
  const next = getActiveTab();
  if (next) {
    showTab(next);
  }
  renderTabs();
}

function closeTab(id) {
  const idx = tabs.findIndex(t => t.id === id);
  if (idx === -1) return;
  const tab = tabs[idx];
  if (activeTabId === id) tab.content = getCode();
  if (tab.dirty && tab.content.trim() && tab.content !== BLANK_TEMPLATE && !window.confirm(`Close ${tab.name} without saving?`)) return;
  tabs.splice(idx, 1);
  if (tab.model) { const m = tab.model; setTimeout(() => m.dispose(), 0); }
  if (tabs.length === 0) {
    openTab({ name: `untitled_${untitledCounter++}.axr`, content: BLANK_TEMPLATE, dirty: true });
    return;
  }
  if (activeTabId === id) {
    const next = tabs[Math.max(0, idx - 1)];
    activeTabId = next.id;
    showTab(next);
  }
  renderTabs();
}

function markDirty() {
  if (isSyncingEditor) return;
  const tab = getActiveTab();
  if (tab) {
    tab.content = getCode();
    if (!tab.dirty) {
      tab.dirty = true;
      renderTabs();
    }
  }
}

// ---------------------------------------------------------------------------
// File Operations (New, Open, Save, Save As, Export PNG)
// ---------------------------------------------------------------------------
function actionNewFile() {
  openTab({ name: `untitled_${untitledCounter++}.axr`, content: BLANK_TEMPLATE, dirty: true });
}

function actionNewPlotFile() {
  openTab({ name: `custom_plot_${untitledCounter++}.axr`, content: PLOT_TEMPLATE, dirty: true });
}

// Beberapa berkas sekaligus: Ctrl+A, Ctrl+klik, atau Shift+klik di dialog Windows.
async function actionOpenFile() {
  try {
    const tab = getActiveTab();
    const dir = tab && tab.path ? tab.path.replace(/[\\/][^\\/]*$/, "") : workspacePath;
    const res = await invokeTauri("open_files_dialog", { dir });
    res.files.forEach(f => openTab({ name: f.name, path: f.path, content: f.content }));
    const msg = [];
    if (res.files.length) msg.push(`[Opened] ${res.files.length === 1 ? res.files[0].path : res.files.length + " files"}`);
    res.errors.forEach(e => msg.push(`[Skipped] ${e}`));
    if (msg.length) consoleOutput.textContent = msg.join("\n");
  } catch (err) {
    consoleOutput.textContent = `[Open Error] ${err}`;
  }
}

async function openPath(path) {
  const key = p => p && p.replace(/\\/g, "/").toLowerCase();
  const open = tabs.find(t => key(t.path) === key(path));
  if (open) { switchTab(open.id); return; }
  try {
    const f = await invokeTauri("read_text_file", { path });
    openTab({ name: f.name, path: f.path, content: f.content });
  } catch (err) {
    consoleOutput.textContent = `[Open Error] ${err}`;
  }
}

async function actionSaveFile() {
  const tab = getActiveTab();
  if (!tab) return;
  tab.content = getCode();
  if (tab.path) {
    try {
      const res = await invokeTauri("save_file_direct", { path: tab.path, content: tab.content });
      tab.dirty = false;
      tab.name = res.name;
      renderTabs();
      consoleOutput.textContent = `[Saved] ${res.path}`;
    } catch (err) {
      consoleOutput.textContent = `[Save Error] ${err}`;
    }
  } else {
    await actionSaveAsFile();
  }
}

async function actionSaveAsFile() {
  const tab = getActiveTab();
  if (!tab) return;
  tab.content = getCode();
  try {
    const res = await invokeTauri("save_file_as_dialog", { suggestedName: tab.name, content: tab.content });
    if (res) {
      tab.path = res.path;
      tab.name = res.name;
      tab.dirty = false;
      renderTabs();
      consoleOutput.textContent = `[Saved As] ${res.path}`;
    }
  } catch (err) {
    consoleOutput.textContent = `[Save As Error] ${err}`;
  }
}

// ---------------------------------------------------------------------------
// Explorer: contoh per kategori dan folder kerja
// ---------------------------------------------------------------------------
const store = {
  get(k, d) { try { const v = localStorage.getItem(`axiro.${k}`); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(`axiro.${k}`, JSON.stringify(v)); } catch { /* penyimpanan penuh atau dimatikan */ } }
};
let examples = [];
let exampleCategory = store.get("category", "all");
let openDirs = new Set(store.get("openDirs", ["ex:03_scientific_plots"]));
let workspacePath = null;
let workspaceTree = null;
let fileFilter = "";

function saveOpenDirs() { store.set("openDirs", [...openDirs].slice(-400)); }

function dirNode(key, label, count, kids) {
  const wrap = document.createElement("div");
  const btn = document.createElement("button");
  // Saat menyaring, folder yang memuat hasil selalu terbuka
  const open = !!fileFilter || openDirs.has(key);
  btn.className = "dir";
  btn.setAttribute("aria-expanded", String(open));
  const name = document.createElement("span");
  name.textContent = label;
  btn.append(name);
  btn.title = label;
  if (count !== null) { const n = document.createElement("span"); n.className = "n"; n.textContent = count; btn.append(n); }
  const box = document.createElement("div");
  box.className = "kids";
  const fill = () => { if (!box.childElementCount) box.append(...kids()); };
  box.hidden = !open;
  if (open) fill();
  btn.onclick = () => {
    const now = box.hidden;
    box.hidden = !now;
    if (now) { fill(); openDirs.add(key); markActiveFile(); } else openDirs.delete(key);
    btn.setAttribute("aria-expanded", String(now));
    saveOpenDirs();
  };
  wrap.append(btn, box);
  return wrap;
}

function fileNode(name, id, onOpen) {
  const btn = document.createElement("button");
  const s = document.createElement("span");
  s.textContent = name;
  btn.append(s);
  btn.title = id.replace(/^ex:/, "");
  btn.dataset.file = id;
  if (!/\.axr?$/i.test(name)) btn.classList.add("other");
  btn.onclick = onOpen;
  return btn;
}

function markActiveFile() {
  const t = getActiveTab();
  const id = t ? (t.path || `ex:${t.name}`) : "";
  document.querySelectorAll(".tree [data-file]").forEach(b => b.classList.toggle("active", b.dataset.file === id));
}

function none(text) {
  const d = document.createElement("div");
  d.className = "none";
  d.textContent = text;
  return d;
}

function renderExamples() {
  const pills = document.getElementById("examplePills");
  const cats = [["all", "All"], ...examples.map(e => [e.dir, e.label])];
  if (!cats.some(c => c[0] === exampleCategory)) exampleCategory = "all";
  pills.replaceChildren(...cats.map(([id, label]) => {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = label;
    b.setAttribute("aria-pressed", String(id === exampleCategory));
    b.onclick = () => {
      exampleCategory = id;
      store.set("category", id);
      if (id !== "all") { openDirs.add(`ex:${id}`); saveOpenDirs(); }
      const x = pills.scrollLeft;
      renderExamples();
      pills.scrollLeft = x;
      pills.querySelector('[aria-pressed="true"]').scrollIntoView({ block: "nearest", inline: "nearest" });
    };
    return b;
  }));
  const tree = document.getElementById("exampleTree");
  const list = examples.filter(e => exampleCategory === "all" || e.dir === exampleCategory)
    .map(e => [e, e.files.filter(f => f.name.toLowerCase().includes(fileFilter))]).filter(([, f]) => f.length);
  tree.replaceChildren(...list.map(([e, files]) => dirNode(`ex:${e.dir}`, e.dir, files.length,
    () => files.map(f => fileNode(f.name, `ex:${f.name}`, () => openTab({ name: f.name, content: f.content }))))));
  if (!list.length) tree.append(none(examples.length ? "No matching examples" : "Examples are available in the desktop app"));
  markActiveFile();
}

function renderWorkspace() {
  const sec = document.getElementById("workspaceSection");
  sec.classList.toggle("hidden", !workspaceTree);
  if (!workspaceTree) return;
  const title = document.getElementById("workspaceTitle");
  title.textContent = workspaceTree.root.name.toUpperCase();
  title.title = workspacePath;
  const hit = n => n.dir ? (n.children || []).some(hit) : n.name.toLowerCase().includes(fileFilter);
  const build = n => n.dir
    ? dirNode(n.path, n.name, null, () => { const k = (n.children || []).filter(c => !fileFilter || hit(c)).map(build); return k.length ? k : [none(n.more ? "Open this folder directly to go deeper" : "Empty")]; })
    : fileNode(n.name, n.path, () => openPath(n.path));
  const kids = (workspaceTree.root.children || []).filter(c => !fileFilter || hit(c)).map(build);
  const box = document.getElementById("workspaceTree");
  box.replaceChildren(...(kids.length ? kids : [none(fileFilter ? "No matching files" : "This folder is empty")]));
  if (workspaceTree.truncated) box.append(none("Only the first 5,000 items are shown."));
  markActiveFile();
}

async function loadWorkspace(path, quiet) {
  try {
    const t = await invokeTauri("read_tree", { path });
    const same = workspaceTree && workspacePath === path && workspaceTree.stamp === t.stamp;
    workspacePath = path;
    workspaceTree = t;
    if (!same) renderWorkspace();
    store.set("workspace", path);
  } catch (err) {
    if (!quiet) consoleOutput.textContent = `[Folder] ${err}`;
    if (workspacePath === path) actionCloseFolder();
  }
}

async function actionOpenFolder() {
  try {
    const path = await invokeTauri("open_folder_dialog");
    if (path) { await loadWorkspace(path); if (workspacePath === path) consoleOutput.textContent = `[Folder] ${path}`; }
  } catch (err) {
    consoleOutput.textContent = `[Folder] ${err}`;
  }
}

function actionCloseFolder() {
  workspacePath = null;
  workspaceTree = null;
  store.set("workspace", null);
  renderWorkspace();
}

// Perubahan dari luar (berkas baru, dihapus, diganti nama) terlihat dalam beberapa detik.
setInterval(() => { if (workspacePath && !document.hidden) loadWorkspace(workspacePath, true); }, 3000);

// ---------------------------------------------------------------------------
// Interactive Multi-Series Chart Renderer (Line / Scatter / Bar)
// ---------------------------------------------------------------------------
function renderMultiSeriesPlot(canvasId, legendId, plotMap, mode, recordBounds = false) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Dark scientific background
  ctx.fillStyle = "#070d19";
  ctx.fillRect(0, 0, w, h);

  const padL = 46, padR = 16, padT = 18, padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const seriesNames = Object.keys(plotMap || {});
  const legendEl = document.getElementById(legendId);
  if (legendEl) legendEl.innerHTML = "";

  if (seriesNames.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px 'Segoe UI', sans-serif";
    ctx.fillText("No live plot yet", padL, h / 2);
    if (recordBounds) expandedBounds = null;
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  seriesNames.forEach(name => {
    (plotMap[name] || []).forEach(([x, y]) => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    });
  });

  if (!isFinite(minX)) return;
  if (mode === "bar") minY = Math.min(minY, 0);
  const spanX = (maxX - minX) || 1;
  const spanY = (maxY - minY) || 1;
  const yPad = spanY * 0.08;
  const yLow = minY - yPad;
  const yHigh = maxY + yPad;
  const yRange = (yHigh - yLow) || 1;

  if (recordBounds) {
    expandedBounds = { padL, padR, padT, padB, plotW, plotH, minX, maxX, yLow, yHigh, spanX, yRange };
  }

  // Grid & Axis Ticks
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px monospace";

  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const py = padT + plotH - frac * plotH;
    const val = yLow + frac * yRange;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(w - padR, py); ctx.stroke();
    ctx.fillText(val.toPrecision(3), 4, py + 3);
  }

  const xTicks = 4;
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const px = padL + frac * plotW;
    const val = minX + frac * spanX;
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
    ctx.fillText(val.toPrecision(3), px - 12, h - 8);
  }

  // Zero reference line if visible
  if (yLow < 0 && yHigh > 0) {
    const y0 = padT + plotH - ((0 - yLow) / yRange) * plotH;
    ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
    ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(w - padR, y0); ctx.stroke();
  }

  // Draw each series
  seriesNames.forEach((name, sIdx) => {
    const color = SERIES_COLORS[sIdx % SERIES_COLORS.length];
    const pts = plotMap[name] || [];

    if (legendEl) {
      const item = document.createElement("span");
      item.className = "legend-item";
      item.innerHTML = `<span class="legend-swatch" style="background:${color}"></span><span>${name} (${pts.length})</span>`;
      legendEl.appendChild(item);
    }

    if (mode === "bar") {
      const barW = Math.max(2, Math.min(14, (plotW / Math.max(pts.length, 1)) * 0.7));
      const yZero = padT + plotH - ((0 - yLow) / yRange) * plotH;
      ctx.fillStyle = color;
      pts.forEach(([x, y]) => {
        const px = padL + ((x - minX) / spanX) * plotW;
        const py = padT + plotH - ((y - yLow) / yRange) * plotH;
        const top = Math.min(py, yZero);
        const bh = Math.max(1, Math.abs(yZero - py));
        ctx.fillRect(px - barW / 2, top, barW, bh);
      });
    } else if (mode === "scatter") {
      ctx.fillStyle = color;
      pts.forEach(([x, y]) => {
        const px = padL + ((x - minX) / spanX) * plotW;
        const py = padT + plotH - ((y - yLow) / yRange) * plotH;
        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        const px = padL + ((x - minX) / spanX) * plotW;
        const py = padT + plotH - ((y - yLow) / yRange) * plotH;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
  });
}

function refreshAllPlots() {
  const names = Object.keys(currentPlotData);
  document.getElementById("primaryChartTitle").textContent =
    names.length > 0 ? `Live Plot (${names.length} series)` : "Interactive Plot";
  document.getElementById("primaryChartSub").textContent =
    names.length > 0 ? `Series: ${names.join(", ")}` : "Call plot(\"series\", x, y) in any script";

  renderMultiSeriesPlot("primaryChart", "primaryLegend", currentPlotData, currentChartMode, false);
}

// ---------------------------------------------------------------------------
// Figures: blok `figure ... end` dan editor propertinya (figure.js)
// ---------------------------------------------------------------------------
let figures = [];
let figureEditor = null;
let liveFigure = null;
let figureRun = 0;

async function loadFigures(raw) {
  const run = ++figureRun;
  // Suntingan dari proses sebelumnya dipertahankan untuk gambar dengan judul dan urutan sama
  const old = new Map(figures.filter(f => !f._error).map(f => [`${f._no}|${f._src}`, f._edits]));
  const next = [];
  for (const [i, t] of raw.entries()) {
    const title = JSON.parse(t).title;
    try {
      const f = await AxFigure.build(t);
      f._src = title;
      f._no = i;
      next.push(AxFigure.reapply(f, old.get(`${i}|${title}`)));
    } catch (err) {
      next.push({ title, _no: i, _error: String(err) });
    }
  }
  if (run !== figureRun) return;
  figures = next;
  renderFigureList();
  if (figures.length) showSide("plots");
}

async function renderFigureList() {
  const box = document.getElementById("figureList");
  document.getElementById("figureCard").classList.toggle("hidden", figures.length === 0);
  document.getElementById("figureCount").textContent = `Figures (${figures.length})`;
  const nodes = [];
  const jobs = [];
  figures.forEach((f, i) => {
    if (f._error) {
      const e = document.createElement("div");
      e.className = "fig-err";
      e.textContent = `Fig ${i + 1}. ${f.title}: ${f._error}`;
      nodes.push(e);
      return;
    }
    const pic = document.createElement("button");
    pic.className = "fig-thumb";
    pic.title = "Edit figure";
    pic.setAttribute("aria-label", `Edit figure ${i + 1}: ${f.title}`);
    pic.onclick = () => openFigure(f);
    jobs.push([pic, f]);
    const row = document.createElement("div");
    row.className = "card-btn-row";
    for (const [t, fn] of [["Edit figure", () => openFigure(f)], ["Undock", () => undockFigure(f)]]) {
      const b = document.createElement("button");
      b.className = "small-btn";
      b.textContent = t;
      b.onclick = fn;
      row.append(b);
    }
    nodes.push(pic, row);
  });
  box.replaceChildren(...nodes);
  for (const [pic, f] of jobs) {
    try { pic.innerHTML = await AxFigure.thumb(f, 284); } catch (err) { pic.textContent = String(err); }
  }
}

// Tab Fig 1, Fig 2, ... di atas editor gambar
function renderFigureTabs(current) {
  const bar = document.getElementById("figureTabs");
  const list = figures.filter(f => !f._error);
  if (liveFigure && !list.includes(liveFigure) && Object.keys(currentPlotData).length) list.push(liveFigure);
  bar.replaceChildren(...list.map(f => {
    const b = document.createElement("button");
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(f === current));
    b.className = f === current ? "on" : "";
    b.textContent = f === liveFigure ? "Live plot" : `Fig ${f._no + 1}${f.title ? ". " + f.title : ""}`;
    b.title = b.textContent;
    b.onclick = () => { if (f !== current) openFigure(f); };
    return b;
  }));
}

async function openFigure(f) {
  await AxFigure.ready;
  const host = document.getElementById("figureHost");
  if (figureEditor) figureEditor.destroy();
  document.getElementById("modalPlot").classList.remove("hidden");
  renderFigureTabs(f);
  figureEditor = new AxFigure.Editor(host, f, { undock: undockFigure });
}

async function openPlotStudio() {
  if (Object.keys(currentPlotData).length > 0) {
    try {
      liveFigure = AxFigure.reapply(await AxFigure.fromSeries(currentPlotData, currentChartMode), liveFigure && liveFigure._edits);
      liveFigure._live = true;
    } catch (err) { consoleOutput.textContent = `[Plot] ${err}`; }
  } else liveFigure = null;
  const first = figures.find(f => !f._error) || liveFigure;
  if (first) openFigure(first);
  else consoleOutput.textContent = "[Plot] No figure yet. Run a script with a figure block or plot(\"name\", x, y).";
}

async function undockFigure(f) {
  try {
    await invokeTauri("detach_figure", { label: `fig-${Date.now()}`, title: `${f.title || "Figure"} - Axiro`, id: f._id, edits: f._edits });
    if (!document.getElementById("modalPlot").classList.contains("hidden")) closeModal("modalPlot");
  } catch (err) {
    consoleOutput.textContent = `[Undock] ${err}`;
  }
}

async function exportAllFigures() {
  const list = figures.filter(f => !f._error);
  const msg = document.getElementById("expMsg");
  if (!list.length) { msg.textContent = "No figures yet. Run a script with a figure block first."; return; }
  const btn = document.getElementById("btnExport");
  btn.disabled = true;
  msg.textContent = `Exporting ${list.length} figures...`;
  try {
    const r = await invokeTauri("fig_export_all", { items: list.map(f => ({ id: f._id, edits: f._edits })), ext: document.getElementById("expExt").value, dpi: +document.getElementById("expDpi").value });
    msg.textContent = r ? `Saved: ${r}` : "";
  } catch (err) { msg.textContent = String(err); }
  btn.disabled = false;
}

// ---------------------------------------------------------------------------
// Solver Pipeline, Check & Repair, dan model bahasa pilihan pengguna
// ---------------------------------------------------------------------------
let lastError = null;      // { text, code, tab }
let proposal = null;       // { fixed, code, tab }
let lastAdvice = [];

function showSide(which) {
  document.querySelectorAll("[data-side]").forEach(b => { const on = b.dataset.side === which; b.classList.toggle("on", on); b.setAttribute("aria-selected", String(on)); });
  document.getElementById("sideAi").classList.toggle("hidden", which !== "ai");
  document.getElementById("sideChat").classList.toggle("hidden", which !== "chat");
  document.getElementById("sidePlots").classList.toggle("hidden", which !== "plots");
  if (which === "ai") document.getElementById("aiDot").classList.add("hidden");
  if (which === "chat") { const ci = document.getElementById("chatInput"); if (ci) ci.focus(); }
}

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

// Jalur solver: semua keterangan berasal dari mesin; tidak ada langkah yang ditebak di sini
const num = v => v === null || v === undefined ? "-" : Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(2) : String(+v.toFixed(4));
function verify(s) {
  if (s.viol === null) return { ok: false, text: "No solution to verify." };
  const bad = [];
  if (s.viol > 1e-4) bad.push(`constraints violated by ${num(s.viol)}`);
  if (s.lower_gap !== null && s.lower_gap > 1e-4 * (1 + Math.abs(s.obj || 0))) bad.push(`lower level not optimal (gap ${num(s.lower_gap)})`);
  if (s.status !== "optimal") bad.push(`status is ${s.status.replace("_", " ")}, not proven optimal`);
  return bad.length ? { ok: false, text: `Check: ${bad.join("; ")}.` } : { ok: true, text: `Passed. Largest constraint violation ${num(s.viol)}${s.gap !== null ? `, gap ${num(s.gap)}` : ""}.` };
}
function pipeState(map) { document.querySelectorAll("#pipeSteps li").forEach(li => { li.className = map[li.dataset.step] || ""; }); }

function renderAdvice(list, solves = [], error = null) {
  lastAdvice = list;
  const box = document.getElementById("adviceList");
  if (!list.length) { pipeState({}); box.replaceChildren(el("div", "metric-sub", error ? "The script stopped before a model block. See Check & Repair." : "The last run has no model block.")); return; }
  const used = new Set();
  const cards = list.map(a => {
    const k = solves.findIndex((s, i) => s.name === a.name && !used.has(i));
    const s = k >= 0 ? solves[k] : null;
    if (s) used.add(k);
    const d = el("div", "advice"), top = el("div", "advice-top");
    top.append(el("b", "", a.name), el("span", "tag", a.class), el("span", "tag eng", s ? s.engine : a.engine));
    const row = (h, t, c) => { const p = el("p", c || ""); p.append(el("strong", "", h), ` ${t}`); d.append(p); };
    d.append(top);
    row("Profiler", `${a.vars} variables (${a.integers} integer), ${a.cons} constraints, ${(100 * a.sparsity).toFixed(1)}% zeros`);
    a.warnings.forEach(w => d.append(el("p", "warn", w)));
    row("Router", a.reason);
    if (!s) { row("Solver", error ? "Not finished, the script stopped." : "Not solved: the script has no solve() for this model.", "warn"); return { d, ok: false, s }; }
    row("Solver", `${s.status.replace("_", " ")}${s.obj !== null ? `, objective ${num(s.obj)}` : ""}${s.nodes > 1 ? `, ${s.nodes} nodes` : ""}, ${num(s.time_ms)} ms`);
    const v = verify(s);
    row("QA Gate", v.text, v.ok ? "good" : "warn");
    if (s.conflict.length) {
      row("Report", "These constraints conflict. Relax at least one:", "warn");
      const ul = el("ul", "iis"); s.conflict.forEach(c => ul.append(el("li", "", c))); d.append(ul);
    } else row("Report", v.ok ? "Solved and verified." : s.status === "unbounded" ? "The objective has no limit. Add a bound or a constraint." : s.status === "infeasible" ? "No feasible solution. The conflicting constraints could not be isolated." : "Review the result before using it.");
    return { d, ok: v.ok, s };
  });
  box.replaceChildren(...cards.map(c => c.d));
  const solved = cards.every(c => c.s), ok = cards.every(c => c.ok);
  pipeState({ profile: list.some(a => a.warnings.length) ? "warn" : "ok", route: "ok", solve: solved ? "ok" : "warn", qa: ok ? "ok" : "warn", report: ok ? "ok" : "warn" });
  if (!ok || list.some(a => a.warnings.length)) document.getElementById("aiDot").classList.remove("hidden");
}

function setError(text, code) {
  const t = getActiveTab();
  lastError = text ? { text, code, tab: t && t.id } : null;
  document.getElementById("btnFix").classList.toggle("hidden", !text);
  document.getElementById("btnAskFix").disabled = document.getElementById("btnRepair").disabled = !text;
  document.getElementById("doctorText").textContent = text || "No errors in the last run.";
  if (text) document.getElementById("aiDot").classList.remove("hidden");
}

const LLM_DEFAULTS = {
  ollama: { url: "http://localhost:11434", models: ["qwen2.5-coder", "llama3.3", "deepseek-r1"], keyPlaceholder: "Optional for local Ollama" },
  local:  { url: "http://localhost:1234/v1", models: ["qwen2.5-coder", "deepseek-r1", "llama3.3"], keyPlaceholder: "Optional for local server" },
  gemini: { url: "https://generativelanguage.googleapis.com/v1beta", models: ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"], keyPlaceholder: "Google Gemini API key (AIza...)" },
  openai: { url: "https://api.openai.com/v1", models: ["gpt-5.2", "gpt-5", "gpt-5-mini", "gpt-4.1", "o3", "o4-mini"], keyPlaceholder: "OpenAI API key (sk-...)" },
  claude: { url: "https://api.anthropic.com/v1", models: ["claude-opus-4-6", "claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5"], keyPlaceholder: "Anthropic API key (sk-ant-...)" },
  grok:   { url: "https://api.x.ai/v1", models: ["grok-4", "grok-4-fast", "grok-3", "grok-3-mini"], keyPlaceholder: "xAI Grok API key (xai-...)" },
};

let chatHistory = [];
let chatBusy = false;

function llmConfig() {
  return { kind: document.getElementById("llmKind").value, url: document.getElementById("llmUrl").value.trim(), model: document.getElementById("llmModel").value.trim(), key: document.getElementById("llmKey").value };
}

function saveLlm() { const { kind, url, model } = llmConfig(); store.set("llm", { kind, url, model }); }

function populateModelDatalist(list) {
  document.getElementById("llmModels").replaceChildren(...list.map(v => { const o = document.createElement("option"); o.value = v; return o; }));
}

function setupLlm() {
  const c = store.get("llm", { kind: "ollama", url: "http://localhost:11434", model: "qwen2.5-coder" });
  const kind = document.getElementById("llmKind"), url = document.getElementById("llmUrl"), model = document.getElementById("llmModel"), key = document.getElementById("llmKey");
  const applyProvider = (k, resetFields) => {
    const def = LLM_DEFAULTS[k] || LLM_DEFAULTS.ollama;
    if (resetFields) { url.value = def.url; model.value = def.models[0] || ""; }
    key.placeholder = def.keyPlaceholder;
    populateModelDatalist(def.models);
  };
  kind.value = LLM_DEFAULTS[c.kind] ? c.kind : "ollama";
  url.value = c.url || LLM_DEFAULTS[kind.value].url;
  model.value = c.model || LLM_DEFAULTS[kind.value].models[0];
  applyProvider(kind.value, false);

  kind.onchange = () => { applyProvider(kind.value, true); saveLlm(); };
  url.onchange = model.onchange = saveLlm;
  document.getElementById("btnLlmTest").onclick = async () => {
    const s = document.getElementById("llmStatus");
    s.textContent = "Connecting...";
    try {
      const m = await invokeTauri("agent_models", { config: llmConfig() });
      const def = LLM_DEFAULTS[kind.value]?.models || [];
      const merged = [...new Set([...m, ...def])];
      populateModelDatalist(merged);
      if (!model.value && merged.length) { model.value = merged[0]; saveLlm(); }
      s.textContent = m.length ? `Connected. ${m.length} models available.` : "Connected, no local models installed. For Ollama run: ollama pull qwen2.5-coder";
    } catch (err) {
      s.textContent = `${err}${kind.value === "ollama" ? ". Make sure Ollama is running." : ""}`;
    }
  };

  const chatInput = document.getElementById("chatInput");
  chatInput.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      actionChatSend();
    }
  });
  document.getElementById("btnChatSend").addEventListener("click", actionChatSend);
  document.getElementById("btnChatClear").addEventListener("click", () => {
    chatHistory = [];
    const box = document.getElementById("chatMessages");
    box.replaceChildren();
    appendChatMessage("assistant", "Chat cleared. Ask anything about AXIRO scripts, solvers, or 3D engineering simulations.");
  });
}

function appendChatMessage(role, text) {
  const box = document.getElementById("chatMessages");
  const wrap = el("div", `chat-msg ${role}`);
  wrap.append(el("div", "chat-role", role === "user" ? "You" : "AXIRO AI"));
  const parts = String(text).split(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g);
  for (let i = 0; i < parts.length; i += 3) {
    const plain = parts[i];
    if (plain && plain.trim()) wrap.append(el("div", "chat-body", plain.trim()));
    if (i + 2 < parts.length) {
      const codeText = parts[i + 2].replace(/\n$/, "");
      const cw = el("div", "chat-code-wrap");
      const bar = el("div", "chat-code-bar");
      const bCopy = el("button", "mini-pill-btn", "Copy");
      bCopy.onclick = () => { navigator.clipboard?.writeText(codeText); bCopy.textContent = "Copied"; setTimeout(() => { bCopy.textContent = "Copy"; }, 1200); };
      const bIns = el("button", "mini-pill-btn", "Open in Editor");
      bIns.onclick = () => openTab({ name: `ai_script_${untitledCounter++}.axr`, content: codeText + "\n", dirty: true });
      bar.append(bCopy, bIns);
      cw.append(bar, el("pre", "", codeText));
      wrap.append(cw);
    }
  }
  box.append(wrap);
  box.scrollTop = box.scrollHeight;
  return wrap;
}

async function actionChatSend() {
  if (chatBusy) return;
  const input = document.getElementById("chatInput");
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  chatBusy = true;
  document.getElementById("btnChatSend").disabled = true;
  appendChatMessage("user", q);
  chatHistory.push({ role: "user", content: q });
  const thinking = appendChatMessage("assistant", "Thinking...");
  const includeCode = document.getElementById("chatIncludeCode").checked;
  const ctx = includeCode ? [
    ...lastAdvice.map(a => `Model ${a.name}: ${a.class}, ${a.vars} vars (${a.integers} int), ${a.cons} constraints, engine ${a.engine}. ${a.reason}`),
    lastError ? `Last error: ${lastError.text}` : "",
    `Last console output:\n${consoleOutput.textContent.slice(-2000)}`
  ].filter(Boolean).join("\n") : "";
  try {
    const reply = await invokeTauri("agent_chat", {
      messages: chatHistory.slice(-20),
      code: includeCode ? getCode() : "",
      context: ctx,
      config: llmConfig()
    });
    thinking.remove();
    appendChatMessage("assistant", reply);
    chatHistory.push({ role: "assistant", content: reply });
  } catch (err) {
    thinking.remove();
    appendChatMessage("assistant", `[Error] ${err}\nCheck your provider, endpoint, model, and API key above.`);
    chatHistory.pop();
  }
  chatBusy = false;
  document.getElementById("btnChatSend").disabled = false;
  input.focus();
}

// Pemeriksaan tanpa menjalankan skrip
async function actionCheck() {
  const code = getCode();
  try {
    await invokeTauri("check_axiro_code", { code, scriptPath: getScriptPath() });
    if (lastError && lastError.code === code) return actionDiagnose(false);
    setError(null);
    document.getElementById("doctorText").textContent = "The script compiles. Errors that depend on data only appear when it runs.";
    showSide("ai");
  } catch (err) {
    setError(String(err), code);
    consoleOutput.textContent = `[Error] ${err}`;
    actionDiagnose(false);
  }
}

async function actionDiagnose(useModel) {
  if (!lastError) return;
  const e = lastError;
  const box = document.getElementById("doctorText");
  showSide("ai");
  box.textContent = useModel ? "Asking the model..." : "Checking...";
  try {
    const p = await invokeTauri("agent_diagnose", { code: e.code, error: e.text, config: useModel ? llmConfig() : null });
    box.textContent = `${p.diagnosis}\n\n${p.explanation}`;
    if (p.fixed) showDiff(p, e);
  } catch (err) {
    box.textContent = `${e.text}\n\n${err}`;
  }
}

function showDiff(p, e) {
  proposal = { fixed: p.fixed, code: e.code, tab: e.tab };
  document.getElementById("diffHead").textContent = p.diagnosis;
  document.getElementById("diffWhy").textContent = p.explanation;
  const ok = document.getElementById("diffOk");
  ok.classList.toggle("bad", !p.compiles);
  ok.textContent = p.compiles ? `Compiles. Source: ${p.source === "llm" ? "language model, please review" : "built-in rules"}` : `Still has an error: ${p.remaining}`;
  // Tampilkan perubahan dan tiga baris di sekitarnya
  const near = p.rows.map((_, i) => p.rows.slice(Math.max(0, i - 3), i + 4).some(r => r.kind !== "same"));
  const body = document.querySelector("#diffTable tbody");
  const rows = [];
  let gap = false;
  p.rows.forEach((r, i) => {
    if (!near[i]) { if (!gap) { const tr = el("tr", "gap"); const td = el("td", "", "..."); td.colSpan = 4; tr.append(td); rows.push(tr); gap = true; } return; }
    gap = false;
    const tr = document.createElement("tr");
    const ch = r.kind !== "same";
    tr.append(el("td", "ln", r.a ?? ""), el("td", ch && r.a ? "old" : "", r.old), el("td", "ln", r.b ?? ""), el("td", ch && r.b ? "new" : "", r.new));
    rows.push(tr);
  });
  body.replaceChildren(...rows);
  document.getElementById("modalDiff").classList.remove("hidden");
  document.getElementById("btnApply").focus();
}

function applyFix(run) {
  if (!proposal) return;
  const p = proposal;
  if (tabs.some(t => t.id === p.tab) && activeTabId !== p.tab) switchTab(p.tab);
  if (activeTabId !== p.tab || getCode() !== p.code) {
    const ok = document.getElementById("diffOk");
    ok.classList.add("bad");
    ok.textContent = "The script changed after this fix was made. Close this window and check again.";
    return;
  }
  if (monacoEditor) {
    // Lewat riwayat edit, jadi Ctrl+Z mengembalikannya
    monacoEditor.pushUndoStop();
    monacoEditor.executeEdits("code-doctor", [{ range: monacoEditor.getModel().getFullModelRange(), text: p.fixed }]);
    monacoEditor.pushUndoStop();
  } else { textareaEditor.value = p.fixed; updateLineNumbers(); markDirty(); }
  proposal = null;
  setError(null);
  closeModal("modalDiff");
  consoleOutput.textContent = "[Repair] Fix applied. Undo with Ctrl+Z.";
  if (run) actionRunCode();
}

async function actionAsk() {
  const q = document.getElementById("askInput").value.trim();
  const out = document.getElementById("askOut");
  if (!q) return;
  out.classList.remove("hidden");
  out.textContent = "Thinking...";
  const ctx = [
    ...lastAdvice.map(a => `Model ${a.name}: ${a.class}, ${a.vars} variabel (${a.integers} bulat), ${a.cons} kendala, mesin ${a.engine}. ${a.reason} ${a.warnings.join(" ")}`),
    lastError ? `Galat terakhir: ${lastError.text}` : "",
    `Keluaran terakhir:\n${consoleOutput.textContent.slice(-2000)}`
  ].filter(Boolean).join("\n");
  try { out.textContent = await invokeTauri("agent_ask", { question: q, code: getCode(), context: ctx, config: llmConfig() }); }
  catch (err) { out.textContent = `${err}. Check the address and model above.`; }
}

// ---------------------------------------------------------------------------
// Solvers: mesin bawaan dan program milik pengguna
// ---------------------------------------------------------------------------
const solverBusy = new Map(); // id -> waktu mulai pemasangan
let solverNote = {};          // id -> [teks, kelas]

async function installSolver(s) {
  solverBusy.set(s.id, Date.now());
  delete solverNote[s.id];
  renderSolvers();
  try { solverNote[s.id] = [`Installed. ${await invokeTauri("solver_install", { id: s.id })}`, "ok"]; }
  catch (err) { solverNote[s.id] = [String(err), "bad"]; }
  solverBusy.delete(s.id);
  refreshSolvers();
}
setInterval(() => document.querySelectorAll("[data-since]").forEach(e => { e.textContent = `Installing... ${Math.round((Date.now() - e.dataset.since) / 1000)} s`; }), 1000);

let solverList = [];
async function refreshSolvers() {
  const box = document.getElementById("solverRows");
  if (!solverList.length) box.replaceChildren(el("p", "metric-sub", "Looking for installed solvers..."));
  try { solverList = await invokeTauri("solver_scan"); renderSolvers(); }
  catch (err) { box.replaceChildren(el("p", "metric-sub", String(err))); }
}

function renderSolvers() {
  const q = (document.getElementById("solverSearch")?.value || "").trim().toLowerCase();
  const fLic = document.getElementById("solverFilterLicense")?.value || "all";
  const fLang = document.getElementById("solverFilterLang")?.value || "all";
  const fCap = document.getElementById("solverFilterCap")?.value || "all";

  const filtered = solverList.filter(s => {
    if (fLic === "open" && s.kind !== "open") return false;
    if (fLic === "commercial" && s.kind !== "commercial") return false;
    if (fLic === "installed" && !s.path) return false;
    if (fLang !== "all" && (s.lang || "") !== fLang) return false;
    if (fCap !== "all" && !(s.caps || []).includes(fCap)) return false;
    if (q) {
      const hay = `${s.id} ${s.name} ${s.license} ${s.note} ${s.pypi || ""} ${(s.caps || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const installedCount = solverList.filter(s => s.path).length;
  const countEl = document.getElementById("solverCount");
  if (countEl) countEl.textContent = `Showing ${filtered.length} of ${solverList.length} packages · ${installedCount} installed`;

  const out = [];
  const groups = [
    ["open", "Open-Source Solvers & Packages (user-initiated on-demand install)"],
    ["commercial", "Commercial Solvers (download directly from vendor under your own license)"]
  ];
  for (const [k, title] of groups) {
    const items = filtered.filter(v => v.kind === k);
    if (!items.length) continue;
    out.push(el("h4", "solver-head", `${title} (${items.length})`));
    const grid = el("div", "solver-grid");
    for (const s of items) {
      const card = el("div", "solver-card" + (s.path ? " on" : ""));
      const top = el("div", "solver-top");
      const badge = s.path ? "Installed" : s.install_mb !== null ? "Installable" : s.callable ? "Not installed" : "External";
      top.append(el("b", "", s.name), el("span", "tag" + (s.path ? " have" : ""), badge));
      const capsText = (s.caps && s.caps.length) ? s.caps.join(", ") : "general";
      card.append(top, el("small", "", `${s.license} | ${(s.lang || "").toUpperCase()} ${s.role || "solver"} | ${capsText}`));
      if (s.callable) card.append(el("code", "", `solve(M, "${s.id}")`));
      else if (s.pypi) card.append(el("code", "", `pip: ${s.pypi}`));
      if (s.note) card.append(el("small", "", s.note));
      if (s.path) card.title = s.path;
      const act = el("div", "solver-acts");
      const btn = (t, fn, cls) => { const b = el("button", "small-btn" + (cls ? " " + cls : ""), t); b.onclick = () => fn(b); act.append(b); return b; };
      const say = (t, c) => { solverNote[s.id] = [t, c]; renderSolvers(); };
      if (solverBusy.has(s.id)) {
        const b = btn(`Installing... ${Math.round((Date.now() - solverBusy.get(s.id)) / 1000)} s`, () => {}, "go");
        b.disabled = true;
        b.dataset.since = solverBusy.get(s.id);
      } else if (s.path) {
        btn("Test", async b => { b.disabled = true; b.textContent = "Testing..."; try { say(await invokeTauri("solver_test", { id: s.id }), "ok"); } catch (err) { say(String(err), "bad"); } });
        if (s.managed) btn("Remove", async () => { if (!window.confirm(`Remove ${s.name} from AXIRO?`)) return; try { await invokeTauri("solver_remove", { id: s.id }); delete solverNote[s.id]; } catch (err) { solverNote[s.id] = [String(err), "bad"]; } refreshSolvers(); });
      } else if (s.install_mb !== null) {
        const src = s.install_kind === "pypi" ? "PyPI" : "conda-forge";
        btn(`Install (~${s.install_mb} MB)`, () => installSolver(s), "go").title = `Downloads ${s.name} from ${src} into an isolated AXIRO folder`;
      }
      const site = btn(k === "commercial" && !s.path ? "Get it (official site)" : "Website", async () => { try { await invokeTauri("solver_site", { id: s.id }); } catch (err) { say(String(err), "bad"); } }, k === "commercial" && !s.path ? "go" : "");
      site.title = s.url;
      if (s.callable && !solverBusy.has(s.id)) btn("Locate...", async () => { try { if (await invokeTauri("solver_locate", { id: s.id })) refreshSolvers(); } catch (err) { say(String(err), "bad"); } }).title = "Already installed in another folder? Show AXIRO where";
      card.append(act);
      if (solverNote[s.id]) card.append(el("small", solverNote[s.id][1], solverNote[s.id][0]));
      grid.append(card);
    }
    out.push(grid);
  }
  if (!out.length) out.push(el("p", "metric-sub", "No solvers match your current filter."));
  document.getElementById("solverRows").replaceChildren(...out);
}

// ---------------------------------------------------------------------------
// Execution, Disassembly, Benchmark & Package Manager
// ---------------------------------------------------------------------------
async function actionRunCode() {
  if (Sim.running) { if (Sim.state) Sim.open(); return; }
  Sim.started();
  let shown = ["", null];
  consoleOutput.textContent = "[AXIRO] Compiling & executing...";
  const code = getCode();
  setError(null);
  try {
    const res = await invokeTauri("run_axiro_code", { code, scriptPath: getScriptPath() });
    consoleOutput.textContent =
      `[Bytecode] ${res.instructions} ops | ${res.constants} constants | ${res.locals} locals\n` +
      `--------------------------------------------------\n` +
      `${res.output || "(No stdout output)"}\n` +
      `--------------------------------------------------\n` +
      (res.error ? `[Error] ${withSaveHint(res.error)}` : `[Done] Compile: ${res.compile_ms.toFixed(3)} ms | Execute: ${res.exec_ms.toFixed(3)} ms`);
    shown = [res.output, res.error];
    if (res.error) { setError(res.error, code); consoleOutput.scrollTop = consoleOutput.scrollHeight; }
    renderAdvice(res.advice || [], res.solves || [], res.error);
    disasmOutput.textContent = res.disassembly;
    document.getElementById("statCompile").textContent = `${res.compile_ms.toFixed(2)} ms`;
    document.getElementById("statExec").textContent = `${res.exec_ms.toFixed(2)} ms`;
    document.getElementById("statOps").textContent = `${res.instructions} ops`;

    await loadFigures(res.figures || []);
    if (res.plot_data && Object.keys(res.plot_data).length > 0) {
      currentPlotData = res.plot_data;
      refreshAllPlots();
    }
  } catch (err) {
    consoleOutput.textContent = `[Error] ${withSaveHint(err)}`;
    renderAdvice([], [], String(err));
    setError(String(err), code);
    shown = ["", String(err)];
  }
  Sim.ended(...shown);
}

async function actionDisasm() {
  try {
    const asm = await invokeTauri("disasm_axiro_code", { code: getCode(), scriptPath: getScriptPath() });
    disasmOutput.textContent = asm;
    document.querySelector('.console-tab[data-tab="disassembly"]').click();
  } catch (err) {
    consoleOutput.textContent = `[Compile Error] ${withSaveHint(err)}`;
  }
}

async function actionBench() {
  consoleOutput.textContent = "[Benchmark] Running 4-Mode Benchmark + MLP 10k + PSO/DE 10^6-D...";
  try {
    const b = await invokeTauri("run_axiro_benchmark");
    consoleOutput.textContent =
      `${b.summary_4_modes}\n\n` +
      `Train MLP (10k epochs)           : ${b.mlp_10k_ms.toFixed(2)} ms (Loss: ${b.mlp_loss.toFixed(6)})\n` +
      `Metaheuristic PSO (D=10^6, 16x10): ${b.pso_1m_ms.toFixed(2)} ms (Best: ${b.pso_fitness.toFixed(2)})\n` +
      `Metaheuristic DE  (D=10^6, 12x8) : ${b.de_1m_ms.toFixed(2)} ms (Best: ${b.de_fitness.toFixed(2)})`;
    document.getElementById("psoFitLabel").textContent = `D = 10^6 | Best PSO: ${b.pso_fitness.toFixed(1)}`;
    const histMap = { pso_1M_fitness: b.pso_history.map((v, i) => [i, v]) };
    renderMultiSeriesPlot("psoChart", null, histMap, "line", false);
  } catch (err) {
    consoleOutput.textContent = `[Benchmark Error] ${err}`;
  }
}

async function refreshPackageModal() {
  const pre = document.getElementById("pkgListOutput");
  try {
    pre.textContent = await invokeTauri("list_axiro_packages");
  } catch (err) {
    pre.textContent = `[Package Manager] ${err}`;
  }
}

// ---------------------------------------------------------------------------
// Modal & Menu Dispatch
// ---------------------------------------------------------------------------
function openModal(id) {
  if (id === "modalPlot") { openPlotStudio(); return; }
  document.getElementById(id).classList.remove("hidden");
  if (id === "modalSolvers") refreshSolvers();
  if (id === "modalPackages") refreshPackageModal();
}

function closeModal(id) {
  document.getElementById(id).classList.add("hidden");
  if (id === "modalPlot") {
    if (figureEditor) { figureEditor.destroy(); figureEditor = null; }
    renderFigureList();
  }
}

function closeAllMenus() {
  document.querySelectorAll(".menu-group.open").forEach(g => g.classList.remove("open"));
}

function setChartMode(mode) {
  currentChartMode = mode;
  document.querySelectorAll(".mode-chip").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.chartMode === mode);
  });
  refreshAllPlots();
}

function dispatchAction(action) {
  closeAllMenus();
  switch (action) {
    case "new-file": actionNewFile(); break;
    case "new-plot-file": actionNewPlotFile(); break;
    case "open-file": actionOpenFile(); break;
    case "save-file": actionSaveFile(); break;
    case "save-as-file": actionSaveAsFile(); break;
    case "open-folder": actionOpenFolder(); break;
    case "close-folder": actionCloseFolder(); break;
    case "refresh-tree": if (workspacePath) loadWorkspace(workspacePath); break;
    case "collapse-tree": openDirs.clear(); saveOpenDirs(); renderExamples(); renderWorkspace(); break;
    case "export-figures": document.getElementById("expMsg").textContent = ""; openModal("modalExport"); break;
    case "show-ai": document.getElementById("telemetryPane").classList.remove("hidden"); showSide("ai"); break;
    case "show-chat": document.getElementById("telemetryPane").classList.remove("hidden"); showSide("chat"); break;
    case "run-pipeline": pipeState({ profile: "busy", route: "busy", solve: "busy", qa: "busy", report: "busy" }); actionRunCode().finally(() => { if (document.querySelector("#pipeSteps .busy")) pipeState({}); }); break;
    case "check-code": document.getElementById("telemetryPane").classList.remove("hidden"); actionCheck(); break;
    case "open-solvers": openModal("modalSolvers"); break;

    case "undo": if (monacoEditor) monacoEditor.trigger("menu", "undo", null); break;
    case "redo": if (monacoEditor) monacoEditor.trigger("menu", "redo", null); break;
    case "find": if (monacoEditor) monacoEditor.getAction("actions.find").run(); break;
    case "replace": if (monacoEditor) monacoEditor.getAction("editor.action.startFindReplaceAction").run(); break;
    case "toggle-comment": if (monacoEditor) monacoEditor.getAction("editor.action.commentLine").run(); break;
    case "clear-editor": setCodeSilently(""); markDirty(); break;
    case "font-inc":
      editorFontSize = Math.min(24, editorFontSize + 1.5);
      if (monacoEditor) monacoEditor.updateOptions({ fontSize: editorFontSize });
      textareaEditor.style.fontSize = `${editorFontSize}px`;
      break;
    case "font-dec":
      editorFontSize = Math.max(10, editorFontSize - 1.5);
      if (monacoEditor) monacoEditor.updateOptions({ fontSize: editorFontSize });
      textareaEditor.style.fontSize = `${editorFontSize}px`;
      break;

    case "toggle-sidebar": document.getElementById("sidebarPane").classList.toggle("hidden"); break;
    case "toggle-telemetry": document.getElementById("telemetryPane").classList.toggle("hidden"); break;
    case "toggle-console": document.getElementById("consolePane").classList.toggle("hidden"); break;
    case "toggle-minimap":
      minimapEnabled = !minimapEnabled;
      if (monacoEditor) monacoEditor.updateOptions({ minimap: { enabled: minimapEnabled } });
      break;
    case "toggle-theme": {
      const next = document.body.dataset.theme === "dark" ? "light" : "dark";
      document.body.dataset.theme = next;
      if (window.monaco) monaco.editor.setTheme(next === "dark" ? "axiro-dark" : "vs");
      break;
    }

    case "run-code": actionRunCode(); break;
    case "stop-code": Sim.stop(); break;
    case "open-sim": Sim.open(); break;
    case "new-sim-file": openTab({ name: `simulation_${untitledCounter++}.axr`, content: SIM_TEMPLATE, dirty: true }); break;
    case "disasm-code": actionDisasm(); break;
    case "run-bench": actionBench(); break;
    case "clear-console": consoleOutput.textContent = ""; break;

    case "open-plot-studio": openModal("modalPlot"); break;
    case "plot-mode-line": setChartMode("line"); break;
    case "plot-mode-scatter": setChartMode("scatter"); break;
    case "plot-mode-bar": setChartMode("bar"); break;
    case "clear-plot": currentPlotData = {}; refreshAllPlots(); break;

    case "open-help": openModal("modalHelp"); break;
    case "open-shortcuts": openModal("modalShortcuts"); break;
    case "open-packages": openModal("modalPackages"); break;
    case "open-about": openModal("modalAbout"); break;
  }
}

// ---------------------------------------------------------------------------
// Monaco Editor Setup (with automatic offline fallback)
// ---------------------------------------------------------------------------
function enableOfflineEditor() {
  monacoContainer.classList.add("hidden");
  lineNumbers.classList.remove("hidden");
  textareaEditor.classList.remove("hidden");
  document.getElementById("editorModeTag").textContent = "Offline Editor";
  const tab = getActiveTab();
  if (tab) setCodeSilently(tab.content);
}

function initMonaco() {
  if (typeof window.require === "undefined") {
    enableOfflineEditor();
    return;
  }
  window.require.config({ paths: { vs: "https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.50.0/min/vs" } });
  window.require(["vs/editor/editor.main"], function () {
    monaco.languages.register({ id: "axiro" });
    monaco.languages.setMonarchTokensProvider("axiro", {
      keywords: ["let", "func", "fn", "from", "until", "last", "this", "base", "init", "return", "if", "orif", "else", "break", "continue", "stop", "skip", "true", "false", "pi", "inf", "while", "for", "in", "end", "import", "class", "abstract", "super", "self", "cls", "raise", "pass", "figure", "scene", "model", "upper", "middle", "lower", "var", "min", "max", "binary", "integer", "worst_case", "set", "param", "check", "semi", "soft", "or", "and", "not", "default", "system", "state", "input", "output", "sample", "fuzzy", "diagram", "pade", "rule", "grid", "symmetric", "unit", "start", "table", "free"],
      builtins: [
        "blocks", "transfer", "transfer_formula", "open_loop", "tf_text", "root_locus",
        "bus", "load", "transformer", "shunt", "machine", "exciter", "governor", "stabilizer", "converter", "fault", "trip", "close", "loadstep", "unit_trip", "converter_trip", "converter_step", "pref_step", "vref_step",
        "running", "move", "turn", "link", "paint", "show", "trace", "knob", "view", "ball", "capsule", "seed", "tube", "cone", "ring", "path", "ground", "camera", "chart", "run",
        "tensor", "spread", "solve_ode", "solve_ode_stiff", "join_cols", "join_rows", "identity", "fit_poly", "eval_poly", "assist", "randn", "relu", "sigmoid", "param", "grad", "backward", "zero_tape", "mse", "item",
        "print", "plot", "clock_ms", "train_xor", "save_csv", "load_csv",
        "gpu_info", "gpu_matmul", "gpu_saxpy", "gpu_kernel_1d", "gpu_montecarlo_pi", "gpu_heat2d", "gpu_nbody",
        "cuda_info", "cuda_matmul_fp64", "cuda_kernel_fp64", "jit_info", "jit_basel_pi",
        "cpu_ode_rk4", "cpu_power_eigen", "par_cpu_power_eigen", "cpu_cg_solve", "par_cpu_cg_solve",
        "fft_spectrum", "tensor_at", "cpu_montecarlo_pi", "par_cpu_montecarlo_pi", "hybrid_montecarlo_pi",
        "cpu_heat2d", "par_cpu_heat2d", "cpu_nbody", "par_cpu_nbody", "cpu_matmul", "par_cpu_matmul",
        "hybrid_matmul", "pso_optimize", "de_optimize", "hybrid_pso", "bench_4_modes", "bench_oop_speed",
        "sqrt", "sin", "cos", "abs", "exp", "log",
        "anfis", "armax", "arx", "attraction", "backstepping", "balred", "care", "critical_time", "ctrb", "dare", "dcgain", "dlqr", "dlyap", "ekf", "equilibrium", "feedback", "feedback_linearize", "freqresp", "fuzzy_eval", "gram", "greybox", "hinfnorm", "hinfsyn", "hsv", "impulse_response", "is_controllable", "is_observable", "is_stable", "kalman", "lie", "linearize", "lqg", "lqi", "lqr_finite", "lqr_learn", "lsim", "lyapunov_check", "margins", "minreal", "mixsyn", "mpc", "mpc_step", "mrac", "mu_bound", "narx", "neural", "nmpc", "obsv", "ocp", "parallel", "pid", "place", "poles", "power_flow", "predict", "relative_degree", "rls", "robust_feedback", "schedule", "series", "sigma", "simulate", "simulate_grid", "small_signal", "smc", "ss", "step_response", "subspace", "tf", "tfdata", "tune_pid", "tzeros", "ukf", "voltage_curve", "ybus", "solve_with",
        "solve", "analyze", "solvers", "table", "members", "duals", "slacks", "repair", "pool", "explain", "card", "ord", "first", "prev", "next", "wrap", "pwl", "minimize_with", "minimize_global", "numel", "squeeze", "cat", "save_array", "load_array", "axiro_engine_info", "ridge_head", "sumsq", "sum", "mean", "dot", "norm1", "T",
        "get", "rows", "cols", "transpose", "fill", "randn_seed", "slice_rows", "hcat", "shape", "ndims", "permute", "take", "put", "stack", "sum_axis", "mean_axis", "max_axis", "min_axis",
        "line", "points", "bars", "area", "steps", "stems", "errors", "hist", "box", "violin", "heat", "contour", "surface", "pie", "hline", "vline", "note", "band", "arrows", "stack", "pareto", "converge", "spectrum", "bode", "y2axis", "inset", "tags", "share", "xaxis", "yaxis", "zaxis", "legend", "grid", "frame", "size", "font", "look", "panel", "title",
        "ctrb", "obsv", "is_stable", "dlqr", "dlyap", "place", "kalman", "kalman_step", "tf2ss", "step_response", "step_info", "freq_response", "margins", "sec", "csc", "cot", "asinh", "acosh", "atanh", "deg", "rad", "sinc", "hypot", "unit", "outer", "angle", "project", "norm_inf", "linreg", "logreg", "knn", "accuracy", "confusion", "r2_score", "rmse", "split_data", "acos", "adam_step", "argmax", "argmin", "asin", "atan", "atan2", "besselj", "beta", "bvp", "c2d", "ceil", "chol", "col", "cond", "convolve", "corr", "cosh", "covariance", "cross", "cross_entropy", "cumsum", "cumtrapz", "curl", "curve_fit", "det", "diag", "diff", "diff_data", "digamma", "divergence", "eig", "eigh", "erf", "erfc", "evalf", "expand", "expm", "eye", "fft", "floor", "fmt", "gamma", "gradient", "hessian", "ifft", "integral", "integrate", "integrate2", "interp1", "inv", "jacobian", "kmeans", "kron", "laplacian", "latex", "len", "lgamma", "limit", "linsolve", "linspace", "log10", "log2", "lqr", "lstsq", "lu", "lyap", "math_help", "matrix", "max", "median", "min", "minimize", "modbus_read", "modbus_write", "norm", "normal_cdf", "normal_inv", "normal_pdf", "null_space", "ode45", "ode_stiff", "onehot", "ones", "pca", "pde1d", "pid_step", "pinv", "poisson2d", "polyfit", "polyval", "pow", "prod", "qr", "rand_normal", "rand_uniform", "rank", "reshape", "roots", "round", "row", "rref", "rt_start", "rt_stats", "rt_wait", "sign", "simplify", "sinh", "softmax", "solve_eq", "solve_system", "sort", "spline", "standardize", "std", "subs", "sum_cols", "sum_rows", "sum_series", "svd", "tan", "tanh", "taylor", "text", "trace", "trapz", "variance", "vcat", "wave1d", "zeros"
      ],
      tokenizer: {
        root: [
          [/\/\/.*$/, "comment"],
          [/@[a-zA-Z_][\w.]*/, "annotation"],
          [/"([^"\\]|\\.)*"/, "string"],
          [/\b\d+(\.\d+)?\b/, "number"],
          [/[&|!^](?!=)/, "operator"],
          [/@|\+|\-|\*|\/|%|==|!=|<=|>=|<|>|\.\.|[≤≥≠]/, "operator"],
          [/[a-zA-Z_]\w*/, {
            cases: {
              "@keywords": "keyword",
              "@builtins": "type.identifier",
              "@default": "identifier"
            }
          }]
        ]
      }
    });

    monaco.editor.defineTheme("axiro-dark", {
      base: "vs-dark",
      inherit: true,
      rules: [
        { token: "keyword", foreground: "c084fc", fontStyle: "bold" },
        { token: "type.identifier", foreground: "22d3ee" },
        { token: "comment", foreground: "64748b", fontStyle: "italic" },
        { token: "string", foreground: "4ade80" },
        { token: "number", foreground: "fbbf24" },
        { token: "operator", foreground: "f472b6" },
        { token: "annotation", foreground: "f59e0b", fontStyle: "bold" }
      ],
      colors: {
        "editor.background": "#090e1a",
        "editorLineNumber.foreground": "#475569"
      }
    });

    const active = getActiveTab();
    monacoEditor = monaco.editor.create(monacoContainer, {
      model: null,
      language: "axiro",
      theme: "axiro-dark",
      fontSize: editorFontSize,
      fontFamily: "'Cascadia Code', Consolas, monospace",
      minimap: { enabled: minimapEnabled },
      automaticLayout: true,
      scrollBeyondLastLine: false
    });

    if (active) { active.content = textareaEditor.value || active.content; showTab(active); }
    monacoEditor.onDidChangeModelContent(() => markDirty());
    monacoEditor.addCommand(monaco.KeyMod.chord(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyK, monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyO), () => dispatchAction("open-folder"));
  }, function () {
    enableOfflineEditor();
  });
}

// ---------------------------------------------------------------------------
// Wire UI Events & Global Keyboard Shortcuts
// ---------------------------------------------------------------------------
document.querySelectorAll(".menu-trigger").forEach(btn => {
  btn.addEventListener("click", e => {
    e.stopPropagation();
    const grp = btn.parentElement;
    const wasOpen = grp.classList.contains("open");
    closeAllMenus();
    if (!wasOpen) grp.classList.add("open");
  });
});

document.addEventListener("click", () => closeAllMenus());

document.querySelectorAll("[data-action]").forEach(el => {
  el.addEventListener("click", e => {
    e.stopPropagation();
    dispatchAction(el.dataset.action);
  });
});

document.querySelectorAll("[data-close-modal]").forEach(btn => {
  btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
});

document.querySelectorAll(".modal-backdrop").forEach(bg => {
  bg.addEventListener("click", e => {
    if (e.target === bg) closeModal(bg.id);
  });
});

document.querySelectorAll(".mode-chip").forEach(btn => {
  btn.addEventListener("click", () => setChartMode(btn.dataset.chartMode));
});

document.querySelectorAll("[data-side]").forEach(b => b.addEventListener("click", () => showSide(b.dataset.side)));
document.getElementById("fileFilter").addEventListener("input", e => { fileFilter = e.target.value.trim().toLowerCase(); renderExamples(); renderWorkspace(); });
document.getElementById("btnFix").addEventListener("click", () => { document.getElementById("telemetryPane").classList.remove("hidden"); actionDiagnose(false); });
document.getElementById("btnRepair").addEventListener("click", () => actionDiagnose(false));
document.getElementById("btnAskFix").addEventListener("click", () => actionDiagnose(true));
document.getElementById("btnApply").addEventListener("click", () => applyFix(false));
document.getElementById("btnApplyRun").addEventListener("click", () => applyFix(true));
document.getElementById("btnExport").addEventListener("click", exportAllFigures);
["solverSearch", "solverFilterLicense", "solverFilterLang", "solverFilterCap"].forEach(id => {
  const node = document.getElementById(id);
  if (node) node.addEventListener(id === "solverSearch" ? "input" : "change", renderSolvers);
});

document.querySelectorAll(".console-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".console-tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    consoleOutput.classList.toggle("hidden", tab !== "terminal");
    disasmOutput.classList.toggle("hidden", tab !== "disassembly");
  });
});

document.getElementById("btnInstallPkg").addEventListener("click", async () => {
  const input = document.getElementById("pkgNameInput");
  const name = input.value.trim();
  if (!name) return;
  try {
    const msg = await invokeTauri("add_axiro_package", { name, scriptPath: getScriptPath() });
    input.value = "";
    consoleOutput.textContent = `[Package Installed] ${msg}`;
    await refreshPackageModal();
  } catch (err) {
    consoleOutput.textContent = `[Package Error] ${err}`;
  }
});

textareaEditor.addEventListener("input", () => { updateLineNumbers(); markDirty(); });
textareaEditor.addEventListener("scroll", () => { lineNumbers.scrollTop = textareaEditor.scrollTop; });

// Ctrl+K lalu Ctrl+O; ditangkap lebih dulu daripada Monaco
let chordAt = 0;
window.addEventListener("keydown", e => {
  if (!e.ctrlKey || e.shiftKey || e.altKey) return;
  if (monacoEditor && monacoEditor.hasTextFocus()) { if (e.key.toLowerCase() === "k") chordAt = Date.now(); return; } // Monaco menangani sendiri
  const k = e.key.toLowerCase();
  if (k === "k") chordAt = Date.now();
  else if (k === "o" && Date.now() - chordAt < 2000) { chordAt = 0; e.preventDefault(); e.stopImmediatePropagation(); dispatchAction("open-folder"); }
  else if (k !== "control") chordAt = 0;
}, true);

window.addEventListener("keydown", e => {
  if (e.key === "F5" && e.shiftKey) {
    e.preventDefault(); dispatchAction("stop-code");
  } else if (e.key === "F8") {
    e.preventDefault(); dispatchAction("check-code");
  } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "a") {
    e.preventDefault(); dispatchAction("show-ai");
  } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "c") {
    e.preventDefault(); dispatchAction("show-chat");
  } else if (e.key === "F5" || (e.ctrlKey && e.key === "Enter")) {
    e.preventDefault(); dispatchAction("run-code");
  } else if (e.key === "F1") {
    e.preventDefault(); dispatchAction("open-help");
  } else if (e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === "n") {
    e.preventDefault(); dispatchAction("new-file");
  } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "p") {
    e.preventDefault(); dispatchAction("new-plot-file");
  } else if (e.ctrlKey && e.key.toLowerCase() === "o" && Date.now() - chordAt < 2000) {
    chordAt = 0; return; // bagian kedua Ctrl+K Ctrl+O
  } else if (e.ctrlKey && e.key.toLowerCase() === "o") {
    e.preventDefault(); dispatchAction("open-file");
  } else if (e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === "s") {
    e.preventDefault(); dispatchAction("save-file");
  } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "s") {
    e.preventDefault(); dispatchAction("save-as-file");
  } else if (e.ctrlKey && e.key.toLowerCase() === "e") {
    e.preventDefault(); dispatchAction("export-figures");
  } else if (e.ctrlKey && e.key.toLowerCase() === "b") {
    e.preventDefault(); dispatchAction("toggle-sidebar");
  } else if (e.key === "Escape") {
    closeAllMenus();
    document.querySelectorAll(".modal-backdrop:not(.hidden)").forEach(m => closeModal(m.id));
  }
  if (e.defaultPrevented) e.stopPropagation(); // jangan sampai Monaco memakai pintasan yang sama
}, true);

// Detect hardware on startup
invokeTauri("get_hardware_info").then(hw => {
  document.getElementById("gpuDetailLabel").textContent = `wgpu: ${hw.wgpu}\nCUDA: ${hw.cuda}\nJIT: ${hw.jit}`;
  document.getElementById("statThreads").textContent = `${hw.cpu_threads} threads`;
  document.getElementById("gpuBadgeText").textContent = `GPU: ${hw.wgpu.split("|")[0].trim()}`;
}).catch(() => {
  document.getElementById("gpuDetailLabel").textContent = "Preview mode (Run via AXIRO Studio desktop)";
  document.getElementById("gpuBadgeText").textContent = "Native GPU / JIT";
});

Sim.init();
// Startup default tab
setupLlm();
invokeTauri("list_examples").then(list => { examples = list; }).catch(() => {}).finally(() => {
  renderExamples();
  const f = examples.flatMap(e => e.files).find(f => f.name === "30_gambar_jurnal.axr");
  if (!tabs.length) openTab(f ? { name: f.name, content: f.content } : { name: "untitled_1.axr", content: BLANK_TEMPLATE });
});
const lastFolder = store.get("workspace", null);
if (lastFolder) loadWorkspace(lastFolder, true);
refreshAllPlots();

window.addEventListener("DOMContentLoaded", () => {
  setTimeout(initMonaco, 120);
});
