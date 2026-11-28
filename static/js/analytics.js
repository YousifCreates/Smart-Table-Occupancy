// analytics.js - Chart.js charts built from /api/analytics (SQLite data).

const ORANGE = "#FF9F1C";
const AMBER = "#FFC300";
const GRID = "#262626";
const MUTED = "#A3A3A3";

Chart.defaults.color = MUTED;
Chart.defaults.borderColor = GRID;
Chart.defaults.font.family = "Inter, system-ui, sans-serif";

const scales = (yTitle, max) => ({
  x: { grid: { color: GRID } },
  y: { grid: { color: GRID }, beginAtZero: true, max, title: { display: true, text: yTitle } },
});

// Vertical orange -> yellow gradient for the line chart fill
function fillGradient(ctx) {
  const { chartArea, ctx: c } = ctx.chart;
  if (!chartArea) return "rgba(255,159,28,0.2)";
  const g = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
  g.addColorStop(0, "rgba(255,159,28,0.35)");
  g.addColorStop(1, "rgba(255,195,0,0.02)");
  return g;
}

const occChart = new Chart(document.getElementById("occChart"), {
  type: "line",
  data: { labels: [], datasets: [{ label: "Occupancy %", data: [], borderColor: ORANGE,
    backgroundColor: fillGradient, fill: true, cubicInterpolationMode: "monotone", pointRadius: 0, borderWidth: 2 }] },
  options: { maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } },
             scales: scales("%", 100) },
});

const barOptions = (yTitle) => ({
  maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: scales(yTitle),
});
const dwellChart = new Chart(document.getElementById("dwellChart"), {
  type: "bar",
  data: { labels: [], datasets: [{ data: [], backgroundColor: ORANGE, borderRadius: 6 }] },
  options: barOptions("seconds"),
});
const turnOptions = barOptions("seatings");
turnOptions.scales.y.ticks = { precision: 0 };          // whole seatings only
const turnChart = new Chart(document.getElementById("turnChart"), {
  type: "bar",
  data: { labels: [], datasets: [{ data: [], backgroundColor: AMBER, borderRadius: 6 }] },
  options: turnOptions,
});

function fmt(sec) {
  sec = Math.round(sec);
  return Math.floor(sec / 60) + "m " + String(sec % 60).padStart(2, "0") + "s";
}

function cell(text, cls) {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  return td;
}

async function load() {
  const video = document.getElementById("videoSelect").value;
  const res = await fetch("/api/analytics?video=" + encodeURIComponent(video));
  const d = await res.json();

  occChart.data.labels = d.occupancy.map((r) => r.timestamp.slice(11));   // HH:MM:SS
  occChart.data.datasets[0].data = d.occupancy.map((r) => r.pct);
  occChart.update();

  dwellChart.data.labels = d.tables.map((t) => t.table_id);
  dwellChart.data.datasets[0].data = d.tables.map((t) => t.avg_dwell);
  dwellChart.update();

  turnChart.data.labels = d.tables.map((t) => t.table_id);
  turnChart.data.datasets[0].data = d.tables.map((t) => t.turnover);
  turnChart.update();

  const body = document.getElementById("eventRows");
  body.innerHTML = "";
  d.events.forEach((e) => {
    const tr = document.createElement("tr");
    tr.appendChild(cell(e.timestamp.replace("T", " ")));
    tr.appendChild(cell(e.table_id));
    const change = cell("");
    change.innerHTML = `<span class="st-${e.old_state}"></span> → <span class="st-${e.new_state}"></span>`;
    change.children[0].textContent = e.old_state;
    change.children[1].textContent = e.new_state;
    tr.appendChild(change);
    tr.appendChild(cell(fmt(e.video_time)));
    tr.appendChild(cell(fmt(e.duration)));
    body.appendChild(tr);
  });
  if (!d.events.length) body.innerHTML = '<tr><td colspan="5" class="empty">No state changes yet.</td></tr>';
}

document.getElementById("videoSelect").addEventListener("change", load);
load();
setInterval(load, 10000);
