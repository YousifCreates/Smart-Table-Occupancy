// dashboard.js - polls /api/status every second and updates the table cards.
// Video names can contain spaces, so they are always passed through encodeURIComponent.

const $ = (id) => document.getElementById(id);

function fmtTime(sec) {
  sec = Math.floor(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  const mmss = String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  return h ? h + ":" + mmss : mmss;
}

function zonesUrl(video) {
  return APP.zonesBase + encodeURIComponent(video);
}

function escapeHtml(text) {
  const d = document.createElement("div");
  d.textContent = text;
  return d.innerHTML;
}

function renderTables(tables) {
  const box = $("tables");
  if (!tables.length) {
    box.innerHTML = '<p class="empty">No tables defined.</p>';
    return;
  }
  box.innerHTML = tables.map((t) => {
    const occ = t.state === "OCCUPIED";
    return `
      <div class="tcard ${occ ? "occupied" : ""}">
        <div class="tcard-top">
          <span class="tcard-id">${escapeHtml(t.id)}</span>
          <span class="badge ${occ ? "occupied" : "vacant"}">${occ ? "OCCUPIED" : "VACANT"}</span>
        </div>
        <div class="tcard-meta">
          <span>People <b>${t.people}</b></span>
          <span>Dwell <b>${occ ? fmtTime(t.dwell) : "--:--"}</b></span>
        </div>
        ${t.pending ? `<div class="pending">Person nearby${t.stationary ? " (still)" : " (moving)"}…</div>` : ""}
      </div>`;
  }).join("");
}

async function poll() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();

    $("feedTitle").textContent = s.video || "No video";
    $("liveBadge").classList.toggle("off", !s.running);
    $("occCount").textContent = s.occupied ?? 0;
    $("occTotal").textContent = s.total ?? 0;
    $("occPct").textContent = Math.round(s.occupancy_pct ?? 0) + "%";
    $("occBar").style.width = (s.occupancy_pct ?? 0) + "%";
    $("peopleCount").textContent = s.people ?? 0;
    $("fps").textContent = (s.fps ?? 0).toFixed(1);
    renderTables(s.tables || []);

    // Prompt to draw zones if this video has none
    const noZones = s.video && !s.has_zones && s.running !== false;
    $("noZones").hidden = !noZones;
    if (noZones) {
      $("noZonesName").textContent = s.video;
      $("noZonesLink").href = zonesUrl(s.video);
    }
    $("errorBox").hidden = !s.error;
    if (s.error) $("errorBox").textContent = "Worker error: " + s.error;
  } catch (e) {
    $("liveBadge").classList.add("off");
  }
}

// Switch video: the server stops the old worker thread and starts a new one.
$("videoSelect").addEventListener("change", async (e) => {
  const video = e.target.value;
  $("editZones").href = zonesUrl(video);
  document.querySelectorAll('.nav a[href*="/zones/"]').forEach((a) => (a.href = zonesUrl(video)));
  await fetch("/api/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video }),
  });
  poll();
});

// Upload: open the file picker, submit as soon as a file is chosen.
$("uploadBtn").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", () => {
  if ($("fileInput").files.length) {
    $("uploadBtn").textContent = "Uploading…";
    $("uploadBtn").disabled = true;
    $("uploadForm").submit();
  }
});

// Overlay toggles (labels / boxes / debug). Remembered in this browser.
const viewInputs = document.querySelectorAll("input[data-view]");

async function sendView() {
  const view = {};
  viewInputs.forEach((i) => (view[i.dataset.view] = i.checked));
  $("debugLegend").hidden = !view.debug;
  try { localStorage.setItem("overlayView", JSON.stringify(view)); } catch (e) { /* private mode */ }
  await fetch("/api/view", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(view),
  });
}

viewInputs.forEach((i) => i.addEventListener("change", sendView));
try {
  const saved = JSON.parse(localStorage.getItem("overlayView") || "null");
  if (saved) {
    viewInputs.forEach((i) => { if (i.dataset.view in saved) i.checked = saved[i.dataset.view]; });
    sendView();
  }
} catch (e) { /* ignore broken storage */ }

poll();
setInterval(poll, APP.pollMs);
