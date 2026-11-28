// zones.js - web-based polygon editor for table zones.
//
// The canvas has the same pixel size as the video, so every point we store is
// already in ORIGINAL video coordinates. Mouse positions are converted from the
// (CSS-scaled) display size back to canvas pixels in toCanvas().
//
// Each table has a "buffer" (seating area = tabletop grown by buffer * shorter side).
// The seating area is computed by the server with the SAME shapely code the app
// uses (/api/seating_areas) and drawn as a dashed outline.

const canvas = document.getElementById("zoneCanvas");
const ctx = canvas.getContext("2d");
const $ = (id) => document.getElementById(id);

const COLOR_DRAW = "#FFC300";     // points / lines while drawing
const COLOR_ZONE = "#22C55E";     // saved zones
const COLOR_SELECT = "#FF9F1C";   // selected zone
// (window.ZONE holds the page config: video name, frame size and URLs)

const img = new Image();
let tables = [];            // [{id, polygon: [[x, y], ...], buffer}]
let areas = [];             // seating area rings per table (same order as tables)
let points = [];            // polygon being drawn
let selected = -1;
let mouse = null;
let dirty = false;
let defaults = { buffer: 0.5, max_buffer: 1.5 };

// ---------------------------------------------------------------- helpers
function toCanvas(evt) {
  const r = canvas.getBoundingClientRect();
  return [
    Math.round(((evt.clientX - r.left) * canvas.width) / r.width),
    Math.round(((evt.clientY - r.top) * canvas.height) / r.height),
  ];
}

// Line widths / radii in canvas pixels that look the same at any display size
function px(n) {
  return (n * canvas.width) / canvas.getBoundingClientRect().width;
}

function nextName() {
  let i = 1;
  while (tables.some((t) => t.id === "T" + i)) i++;
  return "T" + i;
}

function toast(msg, kind = "") {
  $("toast").textContent = msg;
  $("toast").className = "toast " + kind;
}

function setDirty(v) {
  dirty = v;
  $("saveBtn").textContent = v ? "Save zones •" : "Save zones";
}

// Ask the server for the buffered seating areas (debounced while dragging the slider)
let areaTimer = null;
function refreshAreas() {
  clearTimeout(areaTimer);
  areaTimer = setTimeout(async () => {
    try {
      const res = await fetch("/api/seating_areas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tables }),
      });
      areas = (await res.json()).areas;
    } catch (e) {
      areas = [];
    }
    render();
  }, 40);
}

// ---------------------------------------------------------------- drawing
function pathOf(poly) {
  ctx.beginPath();
  poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}

function drawPolygon(poly, color, alpha) {
  pathOf(poly);
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.lineWidth = px(2);
  ctx.strokeStyle = color;
  ctx.stroke();
}

function drawSeatingArea(rings, color, width) {
  ctx.setLineDash([px(7), px(5)]);
  ctx.lineWidth = px(width);
  ctx.strokeStyle = color;
  rings.forEach((ring) => { pathOf(ring); ctx.stroke(); });
  ctx.setLineDash([]);
}

function drawLabel(text, x, y) {
  ctx.font = `600 ${px(13)}px Inter, system-ui, sans-serif`;
  const w = ctx.measureText(text).width + px(12);
  const h = px(22);
  ctx.fillStyle = "rgba(0,0,0,0.65)";
  ctx.fillRect(x - w / 2, y - h / 2, w, h);
  ctx.fillStyle = "#FFFFFF";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
}

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (img.complete) ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  // seating areas first (dashed), the selected one brighter
  tables.forEach((t, i) => {
    if (areas[i]) drawSeatingArea(areas[i], i === selected ? COLOR_DRAW : "rgba(255,195,0,0.55)", i === selected ? 2 : 1.5);
  });

  tables.forEach((t, i) => {
    const color = i === selected ? COLOR_SELECT : COLOR_ZONE;
    drawPolygon(t.polygon, color, i === selected ? 0.35 : 0.25);
    const cx = t.polygon.reduce((s, p) => s + p[0], 0) / t.polygon.length;
    const cy = t.polygon.reduce((s, p) => s + p[1], 0) / t.polygon.length;
    drawLabel(t.id, cx, cy);
  });

  // Polygon currently being drawn
  if (points.length) {
    ctx.strokeStyle = COLOR_DRAW;
    ctx.lineWidth = px(2);
    ctx.beginPath();
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (mouse) ctx.lineTo(mouse[0], mouse[1]);          // rubber-band line to the cursor
    ctx.stroke();
    points.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(x, y, px(i === 0 ? 6 : 4), 0, Math.PI * 2);
      ctx.fillStyle = COLOR_DRAW;
      ctx.fill();
    });
  }
  renderList();
  renderSlider();
}

function renderList() {
  $("zoneCount").textContent = tables.length;
  const list = $("zoneList");
  list.innerHTML = "";
  if (!tables.length) {
    list.innerHTML = '<li class="empty" style="cursor:default">No tables yet</li>';
    return;
  }
  tables.forEach((t, i) => {
    const li = document.createElement("li");
    li.className = i === selected ? "selected" : "";
    li.innerHTML = `<b></b><small>${t.polygon.length} pts · buffer ${Math.round(t.buffer * 100)}%</small>`;
    li.querySelector("b").textContent = t.id;
    li.onclick = () => { selected = i === selected ? -1 : i; render(); };
    list.appendChild(li);
  });
}

function renderSlider() {
  const slider = $("bufferSlider");
  const t = tables[selected];
  slider.disabled = !t;
  $("selName").textContent = t ? "· " + t.id : "· select a table";
  const value = Math.round((t ? t.buffer : defaults.buffer) * 100);
  if (document.activeElement !== slider) slider.value = value;
  $("bufferValue").textContent = value + "%";
}

// ---------------------------------------------------------------- actions
function closePolygon() {
  if (points.length < 3) return toast("A table needs at least 3 points.", "err");
  const name = $("tableName").value.trim() || nextName();
  if (tables.some((t) => t.id === name)) return toast(`"${name}" already exists - choose another name.`, "err");
  tables.push({ id: name, polygon: points, buffer: defaults.buffer });
  points = [];
  selected = tables.length - 1;
  $("tableName").value = nextName();
  setDirty(true);
  toast(`Added ${name}. Adjust its seating buffer, then save.`);
  refreshAreas();
  render();
}

function undo() {
  if (points.length) points.pop();
  else if (tables.length) { tables.pop(); selected = -1; setDirty(true); refreshAreas(); }
  $("tableName").value = $("tableName").value || nextName();
  render();
}

function deleteSelected() {
  if (selected < 0) return toast("Select a table in the list first.", "err");
  const name = tables[selected].id;
  tables.splice(selected, 1);
  selected = -1;
  $("tableName").value = nextName();
  setDirty(true);
  toast(`Deleted ${name}.`);
  refreshAreas();
  render();
}

function readSettings() {
  const settings = {};
  document.querySelectorAll(".settings-grid input").forEach((inp) => {
    settings[inp.dataset.key] = inp.value === "" ? null : Number(inp.value);
  });
  return settings;
}

async function save() {
  if (points.length) return toast("Close or cancel the polygon you are drawing first.", "err");
  try {
    const res = await fetch(ZONE.apiUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame_size: ZONE.frameSize, tables, settings: readSettings() }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || res.statusText);
    setDirty(false);
    toast(`Saved ${data.saved} table(s) to zones/${data.file}`, "ok");
  } catch (e) {
    toast("Save failed: " + e.message, "err");
  }
}

// ---------------------------------------------------------------- events
canvas.addEventListener("click", (e) => {
  const p = toCanvas(e);
  // Clicking near the first point closes the polygon
  if (points.length >= 3 && Math.hypot(p[0] - points[0][0], p[1] - points[0][1]) < px(12)) {
    closePolygon();
    return;
  }
  points.push(p);
  selected = -1;
  render();
});
canvas.addEventListener("mousemove", (e) => { mouse = toCanvas(e); if (points.length) render(); });
canvas.addEventListener("mouseleave", () => { mouse = null; render(); });

$("bufferSlider").addEventListener("input", (e) => {
  if (selected < 0) return;
  tables[selected].buffer = Number(e.target.value) / 100;
  $("bufferValue").textContent = e.target.value + "%";
  setDirty(true);
  refreshAreas();                      // live dashed preview
});

document.querySelectorAll(".settings-grid input").forEach((inp) => inp.addEventListener("input", () => setDirty(true)));

$("closeBtn").onclick = closePolygon;
$("undoBtn").onclick = undo;
$("deleteBtn").onclick = deleteSelected;
$("clearBtn").onclick = () => {
  if (!tables.length && !points.length) return;
  tables = []; areas = []; points = []; selected = -1;
  $("tableName").value = "T1";
  setDirty(true);
  toast("Cleared all tables (not saved yet).");
  render();
};
$("saveBtn").onclick = save;

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.key !== "Enter") return;
  if (e.key === "Enter") { e.preventDefault(); closePolygon(); }
  else if (e.key === "Escape") { points = []; render(); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
  else if (e.key === "Delete") deleteSelected();
});

window.addEventListener("beforeunload", (e) => { if (dirty) e.preventDefault(); });
window.addEventListener("resize", render);

// ---------------------------------------------------------------- init
img.onload = async () => {
  try {
    const res = await fetch(ZONE.apiUrl);
    const data = await res.json();
    defaults = data.defaults || defaults;
    tables = (data.tables || []).map((t) => ({ ...t, buffer: t.buffer ?? defaults.buffer }));
    $("bufferSlider").max = Math.round(defaults.max_buffer * 100);
    // per-video overrides: show saved values, defaults as placeholders
    document.querySelectorAll(".settings-grid input").forEach((inp) => {
      const key = inp.dataset.key;
      inp.placeholder = defaults[key];
      if (data.settings && data.settings[key] != null) inp.value = data.settings[key];
    });
  } catch (e) {
    toast("Could not load existing zones.", "err");
  }
  $("tableName").value = nextName();
  refreshAreas();
  render();
};
img.src = ZONE.frameUrl;
