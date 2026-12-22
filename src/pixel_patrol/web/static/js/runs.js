// "Runs" tab: job list with polling, job detail (plan, summary, log, report link).
import { api } from "./api.js";

const $ = (sel, root = document) => root.querySelector(sel);
const ACTIVE = new Set(["queued", "running"]);
const MODE_LABEL = { buildup: "Build-up", patrol: "Patrol", compare: "Compare", analyze: "Land cover" };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const when = (ts) => (ts ? new Date(ts).toLocaleString() : "");

export function initRuns({ onShowArea, onEdit, toast }) {
  const listEl = $("#job-list");
  const detailEl = $("#job-detail");
  let jobs = [];
  let selected = null;
  let timer = null;

  async function refresh() {
    try {
      jobs = await api.jobs();
    } catch (e) {
      toast(`Could not load runs: ${e.message}`, true);
      return;
    }
    renderList();
    if (selected) await showDetail(selected, { quiet: true });
    const active = jobs.filter((j) => ACTIVE.has(j.status)).length;
    $("#runs-count").textContent = jobs.length ? (active ? `${active} active` : String(jobs.length)) : "";
    schedule(active ? 2000 : null);
  }

  function schedule(ms) {
    clearTimeout(timer);
    if (ms) timer = setTimeout(refresh, ms);
  }

  function renderList() {
    $("#runs-empty").hidden = jobs.length > 0;
    listEl.replaceChildren(...jobs.map((j) => {
      const li = document.createElement("li");
      li.dataset.testid = "job-item";
      li.dataset.jobId = j.id;
      li.dataset.status = j.status;
      li.classList.toggle("selected", j.id === selected);
      li.innerHTML = `
        <div class="job-title"><span>${esc(MODE_LABEL[j.mode] || j.mode)} · ${esc(j.aoi_name)}</span>
          <span class="status ${esc(j.status)}" data-testid="job-status">${esc(j.status)}</span></div>
        <div class="muted small">${esc((j.plan || []).slice(0, 2).join(" · "))}</div>
        <div class="muted small">${esc(when(j.created_at))}</div>`;
      li.addEventListener("click", () => showDetail(j.id));
      return li;
    }));
  }

  async function showDetail(id, { quiet = false } = {}) {
    selected = id;
    let j;
    try {
      j = await api.job(id);
    } catch (e) {
      if (!quiet) toast(e.message, true);
      return;
    }
    for (const li of listEl.children) li.classList.toggle("selected", li.dataset.jobId === id);
    // Keep the log <details> open/closed state across polling refreshes.
    const logOpen = $("details", detailEl)?.open ?? j.status === "running";
    detailEl.hidden = false;
    detailEl.dataset.jobId = j.id;
    detailEl.dataset.status = j.status;
    detailEl.innerHTML = `
      <h2>${esc(MODE_LABEL[j.mode] || j.mode)} · ${esc(j.aoi_name)}
        <span class="status ${esc(j.status)}" data-testid="detail-status">${esc(j.status)}</span></h2>
      <ul class="plan" data-testid="detail-plan">${(j.plan || []).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>
      ${j.error ? `<div class="error" data-testid="detail-error">${esc(j.error)}</div>` : ""}
      <div class="btn-row">
        ${j.report_url ? `<a class="btn primary" data-testid="open-report" href="${esc(j.report_url)}" target="_blank" rel="noopener">Open report ↗</a>` : ""}
        <button type="button" class="btn" data-testid="show-area">Show area</button>
        <button type="button" class="btn" data-testid="edit-rerun">Edit &amp; re-run</button>
        ${j.status === "queued" ? '<button type="button" class="btn danger" data-testid="cancel-job">Cancel</button>' : ""}
      </div>
      ${j.summary ? `<details open><summary>Summary</summary><pre data-testid="detail-summary">${esc(j.summary)}</pre></details>` : ""}
      <details ${logOpen ? "open" : ""}><summary>Log (${j.log.length} lines)</summary>
        <pre data-testid="detail-log">${esc(j.log.join("\n")) || "—"}</pre></details>
      <p class="muted small">Created ${esc(when(j.created_at))}${j.finished_at ? ` · finished ${esc(when(j.finished_at))}` : ""} · id ${esc(j.id)}</p>`;
    const pre = $('[data-testid="detail-log"]', detailEl);
    pre.scrollTop = pre.scrollHeight;
    $('[data-testid="show-area"]', detailEl).addEventListener("click", () => onShowArea(j.request.aoi));
    $('[data-testid="edit-rerun"]', detailEl).addEventListener("click", () => onEdit(j.request));
    $('[data-testid="cancel-job"]', detailEl)?.addEventListener("click", async () => {
      try { await api.cancel(j.id); } catch (e) { toast(e.message, true); }
      refresh();
    });
  }

  return { refresh, showDetail, getJobs: () => jobs };
}

export async function loadReports() {
  const el = $("#report-list");
  const reports = await api.reports();
  el.replaceChildren(...(reports.length ? reports : [null]).map((r) => {
    const li = document.createElement("li");
    li.dataset.testid = "report-item";
    li.innerHTML = r
      ? `<a href="${esc(r.url)}" target="_blank" rel="noopener"><strong>${esc(r.aoi)}</strong></a>
         <span class="muted small">${esc(r.run)} · ${esc(r.modified)}</span>`
      : '<span class="muted">No reports yet.</span>';
    if (r) li.addEventListener("click", (e) => { if (e.target.tagName !== "A") window.open(r.url, "_blank"); });
    return li;
  }));
}
