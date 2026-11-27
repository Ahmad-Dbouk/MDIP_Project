/* MDIP Workbench front end. Plain JS, no build step. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v == null ? "–" : (100 * v).toFixed(1) + "%");
const fix = (v, n = 3) => (v == null ? "–" : Number(v).toFixed(n));
const view = $("#view");
let META = null;

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch (_) { /* empty */ }
  if (!res.ok) throw new Error((body && body.detail) || res.statusText);
  return body;
}
const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data || {}) });

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.className = "toast"), err ? 6000 : 3000);
}

const badge = (s) => `<span class="badge ${esc(s)}">${esc(s)}</span>`;
const thumb = (id) => `/api/images/${id}/thumb`;
const ago = (iso) => (iso ? iso.slice(0, 10) : "");

async function refreshMeta() {
  try {
    META = META || (await api("/api/summary"));
    const s = await api("/api/summary");
    META.counts = s.counts;
    $("#count-total").textContent = s.counts.total ?? 0;
    $("#count-flagged").textContent = s.counts.flagged ?? 0;
    $("#model-name").textContent = s.model;
    $("#model-device").textContent = s.device.toUpperCase();
  } catch (e) { /* server not ready */ }
}

function busy(btn, on, text) {
  if (!btn) return;
  if (on) { btn.dataset.label = btn.innerHTML; btn.innerHTML = `<span class="spinner"></span> ${esc(text || "Working")}`; btn.disabled = true; }
  else { btn.innerHTML = btn.dataset.label || btn.innerHTML; btn.disabled = false; }
}

/* ============================================================ library */
const STATUSES = ["all", "unchecked", "clean", "flagged", "poisoned", "restored"];

async function renderLibrary(params) {
  const status = params.get("status") || "all";
  const label = params.get("label") || "";
  view.innerHTML = `
    <div class="page-head">
      <div><h1>Library</h1><div class="sub">Every image in the collection, with its status and the detector's top label.</div></div>
      <div class="btn-row"><a class="btn" href="#/ingest">Add images</a></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <div class="seg" id="status-seg">${STATUSES.map((s) => `<button data-s="${s}" class="${s === status ? "on" : ""}">${s}<span class="muted num" data-count="${s}"></span></button>`).join("")}</div>
        <div class="form-row"><input type="text" id="label-filter" placeholder="Filter by label" value="${esc(label)}" style="width:180px"></div>
      </div>
      <div id="lib-table"><div class="empty"><span class="spinner"></span></div></div>
    </div>`;
  $$("#status-seg button").forEach((b) => b.addEventListener("click", () => {
    const p = new URLSearchParams(); if (b.dataset.s !== "all") p.set("status", b.dataset.s);
    if ($("#label-filter").value) p.set("label", $("#label-filter").value);
    location.hash = "#/library" + (p.toString() ? "?" + p : "");
  }));
  $("#label-filter").addEventListener("change", (e) => {
    const p = new URLSearchParams(); if (status !== "all") p.set("status", status);
    if (e.target.value) p.set("label", e.target.value.trim().toLowerCase());
    location.hash = "#/library" + (p.toString() ? "?" + p : "");
  });
  await refreshMeta();
  if (META) STATUSES.forEach((s) => {
    const n = s === "all" ? META.counts.total : META.counts[s];
    const el = $(`[data-count="${s}"]`); if (el && n) el.textContent = " " + n;
  });
  const q = new URLSearchParams(); if (status !== "all") q.set("status", status); if (label) q.set("label", label);
  const rows = await api("/api/images?" + q);
  const box = $("#lib-table");
  if (!rows.length) {
    box.innerHTML = `<div class="empty">No records${status !== "all" ? ` with status “${esc(status)}”` : ""}. <a href="#/ingest">Ingest images</a> to start.</div>`;
    return;
  }
  box.innerHTML = `<table><thead><tr><th></th><th>ID</th><th>Name</th><th>Kind</th><th>Status</th><th>Detected</th><th class="num">Conf.</th><th>Parent</th><th>Added</th></tr></thead><tbody>
    ${rows.map((r) => `<tr class="link" data-id="${r.id}">
      <td class="thumbcell"><img loading="lazy" src="${thumb(r.id)}" alt=""></td>
      <td class="mono">#${r.id}</td><td>${esc(r.name || "")}</td><td class="kind">${esc(r.kind)}</td>
      <td>${badge(r.status)}</td><td>${esc(r.top_label || "–")}</td><td class="num">${r.top_confidence != null ? fix(r.top_confidence, 2) : "–"}</td>
      <td>${r.parent_id ? `<a href="#/record/${r.parent_id}" class="mono">#${r.parent_id}</a>` : "<span class='muted'>–</span>"}</td>
      <td class="muted small">${esc(ago(r.created_at))}</td></tr>`).join("")}
  </tbody></table>`;
  $$("tr.link", box).forEach((tr) => tr.addEventListener("click", (e) => {
    if (e.target.closest("a")) return;
    location.hash = "#/record/" + tr.dataset.id;
  }));
}

/* ============================================================ ingest */
function renderIngest() {
  view.innerHTML = `
    <div class="page-head"><div><h1>Ingest</h1><div class="sub">Each image is stored losslessly, run through the detector, described (HSV histogram, colour layout, edge histogram, dominant colours) and diagnosed.</div></div></div>
    <div class="panel"><div class="panel-body stack">
      <label class="drop" id="drop"><input type="file" id="files" accept="image/*" multiple hidden>
        <strong>Drop images here</strong> or click to choose files<div class="muted small" style="margin-top:4px">PNG, JPEG, WebP, BMP</div></label>
      <div class="btn-row" style="justify-content:space-between">
        <label class="check"><input type="checkbox" id="trusted"> Trusted reference (curated clean image, skip diagnosis)</label>
        <button class="btn primary" id="go" disabled>Ingest</button>
      </div>
      <div id="picked" class="muted small"></div>
    </div></div>
    <div id="ingest-out"></div>`;
  let files = [];
  const drop = $("#drop"), input = $("#files");
  const pick = (list) => { files = [...list].filter((f) => f.type.startsWith("image/")); $("#picked").textContent = files.length ? files.map((f) => f.name).join(", ") : ""; $("#go").disabled = !files.length; };
  input.addEventListener("change", () => pick(input.files));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files));
  $("#go").addEventListener("click", async (e) => {
    const fd = new FormData(); files.forEach((f) => fd.append("files", f)); fd.append("trusted", $("#trusted").checked);
    busy(e.target, true, files.length > 1 ? `Processing ${files.length} images` : "Detecting and diagnosing");
    try {
      const res = await api("/api/ingest", { method: "POST", body: fd });
      $("#ingest-out").innerHTML = `<div class="panel" style="margin-top:14px"><div class="panel-head"><h2>Result</h2></div>
        <table><thead><tr><th></th><th>ID</th><th>File</th><th>Detected</th><th>Status</th><th>Diagnosis</th><th></th></tr></thead><tbody>
        ${res.map((r) => r.error ? `<tr><td></td><td>–</td><td>${esc(r.name)}</td><td colspan="4" style="color:var(--flagged)">${esc(r.error)}</td></tr>` : `
          <tr><td class="thumbcell"><img src="${thumb(r.id)}" alt=""></td><td class="mono">#${r.id}</td><td>${esc(r.name)}</td>
          <td>${esc(r.record.top_label || "–")} <span class="muted num">${r.record.top_confidence ? fix(r.record.top_confidence, 2) : ""}</span></td>
          <td>${r.duplicate ? '<span class="muted">already in library</span>' : badge(r.record.status)}</td>
          <td>${r.diagnosis ? `${r.diagnosis.verdict === "poisoned" ? '<b style="color:var(--flagged)">poisoned</b>' : "clean"} <span class="muted small">${r.diagnosis.signals_fired}/3 signals</span>` : '<span class="muted">–</span>'}</td>
          <td><a href="#/record/${r.id}">Open</a></td></tr>`).join("")}
        </tbody></table></div>`;
      toast(`${res.filter((r) => !r.error).length} image(s) processed`);
      refreshMeta();
      const flagged = res.filter((r) => r.diagnosis && r.diagnosis.verdict === "poisoned");
      if (res.length === 1 && !res[0].error) setTimeout(() => (location.hash = "#/record/" + res[0].id), 600);
      else if (flagged.length) toast(`${flagged.length} image(s) flagged as poisoned`, true);
    } catch (err) { toast(err.message, true); }
    busy(e.target, false); pick([]);
  });
}

/* ============================================================ record */
async function renderRecord(id) {
  view.innerHTML = `<div class="empty"><span class="spinner"></span></div>`;
  let r;
  try { r = await api(`/api/images/${id}`); } catch (e) { view.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  await refreshMeta();
  const lin = await api(`/api/images/${id}/lineage`);
  const diag = r.diagnoses[0];
  const top = r.detections[0];

  const views = [["image", "Image"], ["annotated", "Detections"], ["difference", "Difference ×10", !r.parent_id], ["contours", "Contours"], ["sobel", "Edge map"], ["silhouette", "Silhouette"]];
  view.innerHTML = `
    <div class="crumbs">${lin.ancestors.map((a) => a.id === r.id ? `<span>#${a.id} ${esc(a.kind)}</span>` : `<a href="#/record/${a.id}">#${a.id} ${esc(a.kind)}</a>`).join(" / ")}</div>
    <div class="page-head">
      <div><h1>${esc(r.name || "Record #" + r.id)}</h1>
        <div class="sub">#${r.id} · ${esc(r.kind)} · ${r.width}×${r.height} · added ${esc(ago(r.created_at))}</div></div>
      <div class="btn-row">${badge(r.status)}<a class="btn" href="/api/images/${r.id}/file?download=true">Download PNG</a></div>
    </div>
    <div class="grid-2">
      <div class="stack">
        <div class="panel">
          <div class="viewer"><img id="main-img" src="/api/images/${r.id}/file" alt="record image"></div>
          <div class="viewer-bar">
            <div class="seg" id="view-seg">${views.map(([k, t, off]) => `<button data-v="${k}" ${off ? "disabled" : ""} class="${k === "image" ? "on" : ""}">${t}</button>`).join("")}</div>
            <span class="muted small" id="view-note">Stored pixels (lossless PNG)</span>
          </div>
        </div>
        ${r.parent_id ? compareBlock(r) : ""}
        <div class="panel"><div class="panel-head"><h2>Detections</h2><span class="muted small">YOLOv8n · confidence ≥ ${META ? META.detection_confidence : 0.25}</span></div>
          ${r.detections.length ? `<table><thead><tr><th>#</th><th>Label</th><th class="num">Confidence</th><th>Box (x1, y1, x2, y2)</th></tr></thead><tbody>
          ${r.detections.map((d) => `<tr><td class="muted">${d.rank + 1}</td><td>${esc(d.label)}</td><td class="num">${fix(d.confidence, 3)}</td><td class="mono">${[d.x1, d.y1, d.x2, d.y2].map((v) => Math.round(v)).join(", ")}</td></tr>`).join("")}
          </tbody></table>` : `<div class="empty">No object above the detection threshold.</div>`}
        </div>
        <div class="panel"><div class="panel-head"><h2>Visually similar</h2><span class="muted small">query by image · HSV intersection + MPEG-7 CLD/EHD</span></div>
          <div class="panel-body"><div class="cards" id="similar"><span class="spinner"></span></div></div></div>
      </div>
      <div class="stack">
        <div id="workflow"></div>
        ${diag ? diagnosisBlock(diag) : ""}
        ${r.attack ? attackBlock(r.attack) : ""}
        ${r.filter_log.length ? filterBlock(r.filter_log) : ""}
        <div class="panel"><div class="panel-head"><h2>Record</h2></div><div class="panel-body">
          <table class="kvtable">
            <tr><td>Kind</td><td>${esc(r.kind)}</td></tr>
            <tr><td>Parent</td><td>${r.parent_id ? `<a href="#/record/${r.parent_id}">#${r.parent_id}</a>` : "–"}</td></tr>
            <tr><td>Top label</td><td>${esc(r.top_label || "–")} ${r.top_confidence ? `<span class="muted num">${fix(r.top_confidence, 3)}</span>` : ""}</td></tr>
            <tr><td>Pixel SHA-256</td><td class="mono" title="${esc(r.sha256)}">${esc(r.sha256.slice(0, 20))}…</td></tr>
            <tr><td>File</td><td class="mono">${esc(r.file_path)}</td></tr>
            <tr><td>Descriptors</td><td class="mono">${Object.entries(r.descriptor_dims).map(([k, v]) => `${k}:${v}`).join("  ")}</td></tr>
            ${r.dominant_colors ? `<tr><td>Dominant colours</td><td><div class="swatches">${r.dominant_colors.map((c) => `<span class="swatch"><i style="background:rgb(${c.rgb.join(",")})"></i>${Math.round(c.share * 100)}%</span>`).join("")}</div></td></tr>` : ""}
          </table></div></div>
        <div class="panel"><div class="panel-head"><h2>Lineage</h2></div><div class="panel-body">${treeBlock(lin.tree, r.id)}</div></div>
        <div class="btn-row"><button class="btn danger" id="del">Delete record</button></div>
      </div>
    </div>`;

  const notes = { image: "Stored pixels (lossless PNG)", annotated: "Detector output drawn on the image", difference: "|record − parent| amplified 10×, black = unchanged",
    contours: "Median 5 → Sobel + Laplacian → Otsu → opening 3 → closing 7 → seal, fill, largest region", sobel: "Sobel gradient magnitude after median 5", silhouette: "Recovered object silhouette" };
  $$("#view-seg button").forEach((b) => b.addEventListener("click", () => {
    $$("#view-seg button").forEach((x) => x.classList.toggle("on", x === b));
    const v = b.dataset.v;
    const src = v === "image" ? `/api/images/${r.id}/file` : v === "annotated" ? `/api/images/${r.id}/annotated` : v === "difference" ? `/api/images/${r.id}/difference`
      : `/api/images/${r.id}/contours?stage=${v === "contours" ? "overlay" : v}`;
    $("#main-img").src = src; $("#view-note").textContent = notes[v];
  }));
  $("#del").addEventListener("click", async () => {
    if (!window.confirm(`Delete record #${r.id}? Its logs are deleted too; children keep their files.`)) return;
    await api(`/api/images/${r.id}`, { method: "DELETE" }); toast("Record deleted"); location.hash = "#/library";
  });
  renderWorkflow(r, diag);
  api(`/api/images/${r.id}/similar?k=8`).then((rows) => { $("#similar").innerHTML = rows.length ? rows.map(card).join("") : '<span class="muted">No other records.</span>'; bindCards($("#similar")); });
}

function compareBlock(r) {
  const parentLabel = r.kind === "restored" ? "Input (poisoned)" : "Parent (original)";
  return `<div class="panel"><div class="panel-head"><h2>Comparison with parent</h2><a href="#/record/${r.parent_id}" class="small">Open parent #${r.parent_id}</a></div>
    <div class="panel-body"><div class="compare">
      <figure><img src="/api/images/${r.parent_id}/annotated" alt=""><figcaption>${parentLabel}</figcaption></figure>
      <figure><img src="/api/images/${r.id}/annotated" alt=""><figcaption>This record (${esc(r.kind)})</figcaption></figure>
      <figure><img src="/api/images/${r.id}/difference" alt=""><figcaption>Difference ×10</figcaption></figure>
    </div></div></div>`;
}

function diagnosisBlock(d) {
  const s = d.signals, c = s.cbir_conflict, h = s.high_frequency, t = s.instability;
  const state = (x) => `<span class="sig-state ${x.fired ? "on" : "off"}">${x.fired ? "FIRED" : "QUIET"}</span>`;
  const hfPct = Math.min(100, (h.noise_sigma / (h.threshold * 2)) * 100);
  return `<div class="panel"><div class="panel-head"><h2>Diagnosis</h2><span class="muted small">${esc(ago(d.created_at))}</span></div>
    <div class="panel-body stack">
      <div class="notice ${d.verdict === "poisoned" ? "bad" : "good"}"><b>${d.verdict === "poisoned" ? "Adversarial anomaly" : "No anomaly"}</b>
        — ${Object.values(s).filter((x) => x.fired).length} of 3 signals fired (score ${fix(d.score, 2)}).</div>
      <table class="signals"><tbody>
        <tr><td style="width:96px">${state(c)}</td><td><b>S1 · CBIR cluster vs label</b><div class="small muted">${c.available === false ? esc(c.reason) :
          `visual cluster <b>${esc(c.cluster_label)}</b> (support ${pct(c.support)}, nearest ${fix(c.nearest_similarity, 3)}) · detector says <b>${esc(c.detected_label || "–")}</b>`}</div></td></tr>
        <tr><td>${state(h)}</td><td><b>S2 · High-frequency energy</b><div class="small muted">flat-region wavelet noise σ = ${fix(h.noise_sigma, 2)} (threshold ${h.threshold})</div>
          <div class="bar ${h.fired ? "warn" : ""}"><i style="width:${hfPct}%"></i></div></td></tr>
        <tr><td>${state(t)}</td><td><b>S3 · Stability under mild filtering</b><div class="small muted">${t.available === false ? esc(t.reason) :
          t.probes.map((p) => `${esc(p.filter.op)} → ${esc(p.label || "none")}${p.confidence != null ? " " + fix(p.confidence, 2) : ""}${p.flipped ? " (flip)" : ""}`).join(" · ")}</div></td></tr>
      </tbody></table>
      <div class="small muted">Rule: ${esc(d.rule)}</div>
    </div></div>`;
}

function attackBlock(a) {
  const p = a.params, st = p.perturbation || {};
  return `<div class="panel"><div class="panel-head"><h2>Attack log</h2>${a.success ? '<span class="badge flagged">target reached</span>' : '<span class="badge unchecked">target not reached</span>'}</div>
    <div class="panel-body"><table class="kvtable">
      <tr><td>Attack type</td><td>${esc(a.attack_type.toUpperCase())}${p.reference_guided ? " · reference-guided" : ""}</td></tr>
      <tr><td>Source → target</td><td>${esc(a.source_label)} → <b>${esc(a.target_label)}</b></td></tr>
      <tr><td>Result on object</td><td>${esc(a.after_label || "no detection")} ${a.after_confidence != null ? `<span class="num">${fix(a.after_confidence, 3)}</span>` : ""}</td></tr>
      <tr><td>Reference image</td><td>${a.reference_image_id ? `<a href="#/record/${a.reference_image_id}">#${a.reference_image_id}</a>` : "–"}</td></tr>
      <tr><td>ε (L∞)</td><td class="num">${a.epsilon_255}/255 = ${fix(a.epsilon, 4)}</td></tr>
      <tr><td>Steps · α · seed</td><td class="num">${esc(a.steps)} · ${p.alpha != null ? fix(p.alpha, 4) : "–"} · ${esc(a.seed)}</td></tr>
      <tr><td>PSNR · SSIM</td><td class="num">${fix(a.psnr, 2)} dB · ${fix(a.ssim, 4)}</td></tr>
      <tr><td>Max |δ| · changed px</td><td class="num">${esc(st.linf_255)} · ${pct(st.changed_fraction)} · range [${esc(st.min)}, ${esc(st.max)}] uint8</td></tr>
      <tr><td>Created</td><td>${esc(ago(a.created_at))} · ${fix(p.seconds, 1)} s</td></tr>
    </table></div></div>`;
}

function filterBlock(log) {
  return `<div class="panel"><div class="panel-head"><h2>Filter log</h2><span class="muted small">applied in this order</span></div>
    <table><thead><tr><th>#</th><th>Operation</th><th>Parameters</th><th class="num">ms</th></tr></thead><tbody>
    ${log.map((s) => `<tr><td class="muted">${s.step_order}</td><td>${esc(s.operation)}</td><td class="mono">${esc(Object.entries(s.params).map(([k, v]) => `${k}=${v}`).join(", "))}</td><td class="num">${fix(s.duration_ms, 1)}</td></tr>`).join("")}
    </tbody></table></div>`;
}

function treeBlock(node, current) {
  if (!node) return "";
  const li = (n) => `<li><span class="node ${n.id === current ? "current" : ""}"><a href="#/record/${n.id}" class="mono">#${n.id}</a> ${esc(n.kind)} ${badge(n.status)} <span class="muted small">${esc(n.top_label || "")}</span></span>
    ${n.children.length ? `<ul>${n.children.map(li).join("")}</ul>` : ""}</li>`;
  return `<ul class="tree">${li(node)}</ul>`;
}

function card(x) {
  const score = x.score != null ? fix(x.score, 3) : x.match_confidence != null ? fix(x.match_confidence, 2) : "";
  return `<div class="card" data-id="${x.id}"><img loading="lazy" src="${thumb(x.id)}" alt="">
    <div class="meta"><span class="l">#${x.id} ${esc(x.label || x.top_label || "–")}</span><span class="num muted">${score}</span></div>
    <div class="meta" style="padding-top:0">${badge(x.status)}<span class="muted small">${esc(x.kind || "")}</span></div></div>`;
}
function bindCards(root, onPick) {
  $$(".card", root).forEach((c) => c.addEventListener("click", () => (onPick ? onPick(c) : (location.hash = "#/record/" + c.dataset.id))));
}

/* -------- workflow panel: the next action depends on the record's status */
function renderWorkflow(r, diag) {
  const box = $("#workflow");
  const s = r.status;
  if (s === "unchecked") {
    box.innerHTML = `<div class="panel"><div class="panel-head"><h2>Next step</h2></div><div class="panel-body stack">
      <div class="notice info"><b>Not diagnosed yet.</b><p>Run the three-signal check to decide whether this image is poisoned.</p></div>
      <button class="btn primary" id="diag">Diagnose</button></div></div>`;
    $("#diag").addEventListener("click", (e) => runDiagnose(r.id, e.target));
    return;
  }
  if (s === "flagged" || s === "poisoned") {
    box.innerHTML = `<div class="panel"><div class="panel-head"><h2>De-poison</h2>${s === "flagged" ? '<button class="btn" id="rediag">Re-diagnose</button>' : ""}</div><div class="panel-body stack">
      <div class="notice bad"><b>${s === "flagged" ? "This image was flagged as poisoned." : "This image was generated by an attack."}</b>
        <p>Run the restoration pipeline. The restored copy is stored as a child of this record, with the filter log.</p></div>
      <div><h3 style="margin-bottom:6px">Pipeline</h3><div class="pipe" id="pipe"></div>
        <div class="btn-row" style="margin-top:8px"><select id="add-op">${Object.keys(META.operations).filter((k) => META.operations[k].denoiser).map((k) => `<option>${k}</option>`).join("")}</select>
          <button class="btn" id="add-step">Add step</button><button class="btn" id="reset-pipe">Operating point</button></div></div>
      <button class="btn primary" id="run-restore">Restore image</button>
      <div id="restore-out"></div></div></div>`;
    let steps = JSON.parse(JSON.stringify(META.default_restoration));
    const draw = () => {
      $("#pipe").innerHTML = steps.map((st, i) => {
        const defs = META.operations[st.op].defaults;
        return `<div class="pipe-step" data-i="${i}"><span class="ord">${i + 1}</span><b>${esc(st.op)}</b>
          ${Object.keys(defs).filter((k) => typeof defs[k] === "number").map((k) => `<label class="check small">${k}<input type="number" step="${Number.isInteger(defs[k]) ? 1 : 0.1}" data-k="${k}" value="${st[k] ?? defs[k]}"></label>`).join("")}
          <button class="x" title="Remove step" data-rm="${i}">×</button></div>`;
      }).join("") || '<span class="muted small">Empty pipeline: add a step.</span>';
      $$("#pipe input").forEach((inp) => inp.addEventListener("change", () => { const i = +inp.closest(".pipe-step").dataset.i; steps[i][inp.dataset.k] = Number(inp.value); }));
      $$("#pipe [data-rm]").forEach((b) => b.addEventListener("click", () => { steps.splice(+b.dataset.rm, 1); draw(); }));
    };
    draw();
    $("#add-step").addEventListener("click", () => { steps.push({ op: $("#add-op").value }); draw(); });
    $("#reset-pipe").addEventListener("click", () => { steps = JSON.parse(JSON.stringify(META.default_restoration)); draw(); });
    if ($("#rediag")) $("#rediag").addEventListener("click", (e) => runDiagnose(r.id, e.target));
    $("#run-restore").addEventListener("click", async (e) => {
      if (!steps.length) return toast("Add at least one step", true);
      busy(e.target, true, "Filtering and re-detecting");
      try {
        const res = await post(`/api/images/${r.id}/depoison`, { pipeline: steps });
        const b = res.before, a = res.after;
        $("#restore-out").innerHTML = `<div class="notice ${res.recovered ? "good" : res.recovered === false ? "bad" : "info"}">
          <b>${res.recovered ? "Original label recovered." : res.recovered === false ? "Label not recovered." : "Restored."}</b>
          <p>Before: ${esc(b ? b.label : "–")} ${b ? fix(b.confidence, 3) : ""} → after: <b>${esc(a ? a.label : "no detection")}</b> ${a ? fix(a.confidence, 3) : ""}
          ${res.original_label ? ` · original: ${esc(res.original_label)} · SSIM to original ${fix(res.quality_vs_original.ssim, 4)}` : ""}</p>
          <p><a href="#/record/${res.id}">Open restored record #${res.id}</a></p></div>`;
        toast("Restored record #" + res.id); refreshMeta();
      } catch (err) { toast(err.message, true); }
      busy(e.target, false);
    });
    return;
  }
  // clean or restored: offer to poison, with reference selection by text
  box.innerHTML = `<div class="panel"><div class="panel-head"><h2>Poison this image</h2>${r.kind === "original" ? '<button class="btn" id="rediag">Re-diagnose</button>' : ""}</div><div class="panel-body stack">
    <div class="notice good"><b>${s === "restored" ? "Restored image." : diag ? "Diagnosed as clean." : "Trusted reference image (added as clean, not diagnosed)."}</b><p>To build a poisoned version, type the object it should be mistaken for, then choose a reference image showing that object.</p></div>
    <div class="steps-guide" id="guide"><span class="on">1 · Target</span><span>2 · Reference</span><span>3 · Attack</span></div>
    <div class="form-row"><label class="field" style="flex:1">Target object<input type="text" id="target" placeholder="e.g. truck, dog, tree" list="labels"></label>
      <button class="btn" id="find">Search references</button></div>
    <datalist id="labels">${META.labels.map((l) => `<option value="${esc(l)}">`).join("")}</datalist>
    <div id="ref-results"></div>
    <div id="attack-form" hidden>
      <div class="form-row">
        <label class="field">Method<select id="method"><option value="pgd">PGD (iterative, recommended)</option><option value="fgsm">FGSM (single step)</option><option value="noise">Noise injection (gradient-free)</option></select></label>
        <label class="field">ε (/255)<select id="eps"><option>2</option><option>4</option><option selected>8</option><option>16</option></select></label>
        <label class="field">Seed<input type="number" id="seed" value="0" style="width:70px"></label>
      </div>
      <div class="btn-row" style="margin-top:10px"><button class="btn primary" id="run-attack">Run attack</button><span class="muted small" id="ref-picked"></span></div>
    </div>
    <div id="attack-out"></div></div></div>`;
  if ($("#rediag")) $("#rediag").addEventListener("click", (e) => runDiagnose(r.id, e.target));
  let ref = null, targetLabel = null;
  const guide = (n) => $$("#guide span").forEach((s, i) => { s.className = i < n ? "done" : i === n ? "on" : ""; });
  const find = async () => {
    const q = $("#target").value.trim(); if (!q) return;
    const res = await api(`/api/search?q=${encodeURIComponent(q)}`);
    targetLabel = res.label; ref = null; $("#attack-form").hidden = true; guide(1);
    const rows = res.results.filter((x) => x.id !== r.id);
    $("#ref-results").innerHTML = !res.known_label ? `<div class="notice bad"><b>“${esc(q)}” is not a class the detector knows.</b><p>Try one of: ${esc(META.labels.slice(0, 12).join(", "))}…</p></div>`
      : `<div class="small muted" style="margin-bottom:6px">${res.label !== q.toLowerCase() ? `“${esc(q)}” → detector class <b>${esc(res.label)}</b>. ` : ""}${rows.length} trusted record(s) contain a ${esc(res.label)}. Choose one as the reference.</div>
         ${rows.length ? `<div class="cards" id="ref-cards">${rows.map(card).join("")}</div>` : `<div class="notice info">No reference image yet. Ingest one as a trusted reference, or <a href="#" id="no-ref">attack with the label only</a>.</div>`}`;
    bindCards($("#ref-results"), (c) => { $$("#ref-cards .card").forEach((x) => x.classList.toggle("selected", x === c)); ref = +c.dataset.id; $("#attack-form").hidden = false; $("#ref-picked").textContent = `reference #${ref} · target ${targetLabel}`; guide(2); });
    const nr = $("#no-ref"); if (nr) nr.addEventListener("click", (e) => { e.preventDefault(); ref = null; $("#attack-form").hidden = false; $("#ref-picked").textContent = `no reference · target ${targetLabel}`; guide(2); });
  };
  $("#find").addEventListener("click", find);
  $("#target").addEventListener("keydown", (e) => { if (e.key === "Enter") find(); });
  $("#run-attack").addEventListener("click", async (e) => {
    busy(e.target, true, "Optimising perturbation");
    try {
      const res = await post(`/api/images/${r.id}/poison`, { reference_id: ref, target: targetLabel, method: $("#method").value, eps: +$("#eps").value, seed: +$("#seed").value });
      const a = res.after;
      $("#attack-out").innerHTML = `<div class="notice ${res.success ? "bad" : "info"}"><b>${res.success ? `Attack succeeded: the detector now reads ${esc(res.target_label)}.` : "Target not reached."}</b>
        <p>${esc(res.source.label)} ${fix(res.source.confidence, 3)} → <b>${esc(a ? a.label : "no detection")}</b> ${a ? fix(a.confidence, 3) : ""} ·
        PSNR ${fix(res.quality.psnr, 2)} dB · SSIM ${fix(res.quality.ssim, 4)} · max |δ| ${res.perturbation.linf_255}/255</p>
        <p><a href="#/record/${res.id}">Open poisoned record #${res.id}</a></p></div>`;
      toast("Poisoned record #" + res.id); refreshMeta();
    } catch (err) { toast(err.message, true); }
    busy(e.target, false);
  });
}

async function runDiagnose(id, btn) {
  busy(btn, true, "Checking 3 signals");
  try { const d = await post(`/api/images/${id}/diagnose`); toast(`Verdict: ${d.verdict}`, d.verdict === "poisoned"); renderRecord(id); }
  catch (err) { toast(err.message, true); busy(btn, false); }
}

/* ============================================================ retrieval */
function renderSearch(params) {
  const mode = params.get("mode") || "text";
  view.innerHTML = `
    <div class="page-head"><div><h1>Retrieval</h1><div class="sub">Query the collection by detected label or by visual similarity.</div></div>
      <div class="seg" id="mode"><button data-m="text" class="${mode === "text" ? "on" : ""}">By text label</button><button data-m="image" class="${mode === "image" ? "on" : ""}">By image</button></div></div>
    <div class="panel"><div class="panel-body" id="q-form"></div></div>
    <div class="panel"><div class="panel-head"><h2>Results</h2><span class="muted small" id="q-info"></span></div><div class="panel-body"><div class="cards" id="q-out"><span class="muted">Run a query.</span></div></div></div>`;
  $$("#mode button").forEach((b) => b.addEventListener("click", () => (location.hash = "#/search?mode=" + b.dataset.m)));
  const out = $("#q-out"), info = $("#q-info");
  if (mode === "text") {
    $("#q-form").innerHTML = `<div class="form-row"><label class="field" style="flex:1">Label<input type="text" id="q" placeholder="car, dog, tree…" list="labels2" value="${esc(params.get("q") || "")}"></label>
      <label class="check"><input type="checkbox" id="untrusted"> include unchecked, flagged and poisoned records</label><button class="btn primary" id="go">Search</button></div>
      <datalist id="labels2">${META.labels.map((l) => `<option value="${esc(l)}">`).join("")}</datalist>`;
    const go = async () => {
      const q = $("#q").value.trim(); if (!q) return;
      const res = await api(`/api/search?q=${encodeURIComponent(q)}&include_untrusted=${$("#untrusted").checked}`);
      info.textContent = `${res.results.length} record(s) · label “${res.label}”${res.known_label ? "" : " is not a detector class"} · ranked by detection confidence`;
      out.innerHTML = res.results.length ? res.results.map(card).join("") : '<span class="muted">No match.</span>'; bindCards(out);
    };
    $("#go").addEventListener("click", go); $("#q").addEventListener("keydown", (e) => e.key === "Enter" && go());
    if (params.get("q")) go();
  } else {
    $("#q-form").innerHTML = `<div class="form-row"><label class="drop" id="qdrop" style="flex:1;padding:18px"><input type="file" id="qfile" accept="image/*" hidden><strong>Choose a query image</strong> (not stored)</label>
      <label class="field">k<input type="number" id="k" value="8" min="1" max="40" style="width:70px"></label></div>`;
    $("#qfile").addEventListener("change", async () => {
      const f = $("#qfile").files[0]; if (!f) return;
      const fd = new FormData(); fd.append("file", f); fd.append("k", $("#k").value);
      out.innerHTML = '<span class="spinner"></span>';
      const rows = await api("/api/query", { method: "POST", body: fd });
      info.textContent = `${rows.length} nearest records · S = 0.5·HI(HSV) + 0.25·(1 − dCLD/255) + 0.25·(1 − dEHD/32)`;
      out.innerHTML = rows.map(card).join(""); bindCards(out);
    });
  }
}

/* ============================================================ method */
function renderMethod() {
  view.innerHTML = `<div class="page-head"><div><h1>Method</h1><div class="sub">What the tool computes, with the parameters in use.</div></div></div>
  <div class="panel"><div class="panel-body prose">
    <h2>Attack</h2>
    <p>All attacks minimise the same targeted loss on the detector anchors that cover the object: binary cross-entropy pushing the target class score to 1 and every other class score to 0, plus, when a reference image is chosen, a feature term <code>1 − cos(f(x), f(ref))</code> on the SPPF backbone output. <b>PGD</b>: random start, step α = max(1/255, 2.5ε/steps), projection on the L∞ ball after every step, up to 40 steps with early stopping. <b>FGSM</b>: one step of size ε. <b>Noise injection</b>: gradient-free random search; Gaussian noise drawn on a 1/8-resolution grid is kept only if it lowers the loss.</p>
    <p>Images are attacked at a size whose long side is 640 and both sides are multiples of 32, so the detector sees exactly the attacked tensor. The perturbation is rounded to integers and projected on the integer image: the output is uint8 in [0, 255], with |δ| ≤ ε·255 and no clipping after the fact. Success: the most confident detection on the object (IoU ≥ 0.45) has the target label with confidence ≥ ${META.success_confidence}.</p>
    <h2>Restoration</h2>
    <p>Operating point: <code>${esc(META.default_restoration_text)}</code>, chosen in the parameter study as the configuration with the best recovery rate among those keeping SSIM to the clean image high. Gaussian, median, bilateral, non-local means, JPEG re-compression and an edge-guided median are available in the pipeline builder. Contour reconstruction: median 5 → Sobel and Laplacian → Otsu threshold → opening (3) to remove speckle → closing (7) to seal contours → filled largest contour.</p>
    <h2>Descriptors and similarity</h2>
    <p>HSV histogram 16×4×4 = 256 bins (L1-normalised), MPEG-7 Color Layout (12 DCT coefficients), Edge Histogram (80 bins) and Dominant Color (3 k-means colours). Similarity S = 0.5·HI(HSV) + 0.25·(1 − d<sub>CLD</sub>/255) + 0.25·(1 − d<sub>EHD</sub>/32). Histogram intersection is used because it is bounded, ignores empty bins and tolerates background clutter.</p>
    <h2>Diagnosis</h2>
    <p>S1: the k = 5 most similar trusted records vote (weight exp(−(1−s)/0.05)) for a visual cluster label; fires when it differs from the detected label and the nearest record has s ≥ 0.80. S2: wavelet noise σ, measured on the 15% flattest areas, above the calibrated threshold (2.5). S3: the main object's label flips under at least 2 of 3 mild filters (Gaussian 5/1.0, median 3, JPEG 75). <b>An image is flagged when at least two signals fire.</b></p>
    <h2>Database</h2>
    <p>SQLite (<code>database/mdip.sqlite</code>) with a PNG file store. Tables: images (self-referencing parent for lineage), attacks, detections, filter_logs (ordered), descriptors (float32 BLOBs), diagnoses. The API is documented at <a href="/api/docs">/api/docs</a>.</p>
  </div></div>`;
}

/* ============================================================ router */
async function route() {
  if (!META) { try { META = await api("/api/summary"); } catch (e) { view.innerHTML = `<div class="empty">Cannot reach the server: ${esc(e.message)}</div>`; return; } }
  refreshMeta();
  const [path, qs] = (location.hash.slice(1) || "/library").split("?");
  const params = new URLSearchParams(qs || "");
  const parts = path.split("/").filter(Boolean);
  $$(".side nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === (parts[0] === "record" ? "library" : parts[0])));
  window.scrollTo(0, 0);
  try {
    if (parts[0] === "ingest") renderIngest();
    else if (parts[0] === "search") renderSearch(params);
    else if (parts[0] === "method") renderMethod();
    else if (parts[0] === "record" && parts[1]) await renderRecord(+parts[1]);
    else await renderLibrary(params);
  } catch (e) { view.innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
}
window.addEventListener("hashchange", route);
route();
