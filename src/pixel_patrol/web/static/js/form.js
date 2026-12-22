// Analysis-type + date form. Produces the structured `params` object the API expects
// (see pixel_patrol/web/schemas.py). The server does all real validation.
import {
  iso, lastCompleteMonths, lastFullYears, lastMonths, sameMonthYears,
} from "./dates.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const val = (id) => $(`#${id}`).value.trim();
const num = (id) => (val(id) === "" ? null : Number(val(id)));

export function initForm({ meta, today, onChange }) {
  let mode = "buildup";
  const changed = () => onChange();

  // ---------------------------------------------------------------- modes
  const modesEl = $("#modes");
  for (const m of meta.modes) {
    const b = document.createElement("button");
    b.type = "button";
    b.role = "radio";
    b.dataset.mode = m.id;
    b.dataset.testid = `mode-${m.id}`;
    b.textContent = m.label;
    b.addEventListener("click", () => setMode(m.id));
    modesEl.append(b);
  }

  function setMode(m) {
    mode = m;
    for (const b of $$("button", modesEl)) b.setAttribute("aria-checked", String(b.dataset.mode === m));
    for (const f of $$(".mode-form")) f.classList.toggle("active", f.dataset.mode === m);
    $("#mode-help").textContent = meta.modes.find((x) => x.id === m)?.help || "";
    changed();
  }

  // ---------------------------------------------------------------- limits + defaults
  for (const el of $$('input[type="date"]')) { el.min = meta.min_date; el.max = iso(today); }
  for (const el of $$('input[type="month"]')) { el.min = meta.min_date.slice(0, 7); el.max = iso(today).slice(0, 7); }
  $("#pa-ref-year").max = today.getUTCFullYear() - 1;

  function setRange(prefix, r) { $(`#${prefix}-start`).value = r.start; $(`#${prefix}-end`).value = r.end; }
  function setBuildup(r) { $("#bu-from").value = r.from; $("#bu-to").value = r.to; }

  setBuildup(lastCompleteMonths(today, 12));
  setRange("pa", lastMonths(today, 3));
  setRange("an", lastMonths(today, 3));
  $("#pa-ref-year").value = today.getUTCFullYear() - 1;

  // ---------------------------------------------------------------- presets
  for (const chip of $$('[data-testid="presets-buildup"] .chip')) {
    chip.addEventListener("click", () => { setBuildup(lastCompleteMonths(today, +chip.dataset.months)); changed(); });
  }
  for (const [box, prefix] of [["patrol", "pa"], ["analyze", "an"]]) {
    for (const chip of $$(`[data-testid="presets-${box}"] .chip`)) {
      chip.addEventListener("click", () => { setRange(prefix, lastMonths(today, +chip.dataset.months)); changed(); });
    }
  }
  for (const chip of $$('[data-testid="presets-compare"] .chip')) {
    chip.addEventListener("click", () => {
      const p = chip.dataset.preset === "years-3"
        ? lastFullYears(today, 3).map((year) => ({ kind: "year", year }))
        : sameMonthYears(today, 3).map((month) => ({ kind: "month", month }));
      setPeriods(p);
      changed();
    });
  }

  // ---------------------------------------------------------------- patrol reference
  function showRef() {
    const k = val("pa-ref-kind");
    for (const el of $$(".ref-opt")) el.classList.toggle("active", el.dataset.ref === k);
  }
  $("#pa-ref-kind").addEventListener("change", showRef);
  showRef();

  // ---------------------------------------------------------------- compare periods
  const periodsEl = $("#periods");

  function periodRow(p = { kind: "month" }) {
    const row = document.createElement("div");
    row.className = "period-row";
    row.dataset.testid = "period-row";
    row.innerHTML = `
      <select data-testid="period-kind" aria-label="Period type">
        <option value="month">Month</option><option value="year">Year</option><option value="range">Range</option>
      </select>
      <div class="inputs"></div>
      <button type="button" class="icon-btn" data-testid="period-remove" title="Remove period" aria-label="Remove period">✕</button>`;
    const kind = $("select", row);
    const inputs = $(".inputs", row);
    const render = (v = {}) => {
      const k = kind.value;
      inputs.innerHTML = k === "month"
        ? `<input type="month" data-testid="period-month" placeholder="YYYY-MM" value="${v.month || ""}">`
        : k === "year"
          ? `<input type="number" data-testid="period-year" min="${meta.min_date.slice(0, 4)}" max="${today.getUTCFullYear()}" value="${v.year || ""}">`
          : `<input type="date" data-testid="period-start" value="${v.range?.start || ""}" min="${meta.min_date}" max="${iso(today)}">
             <input type="date" data-testid="period-end" value="${v.range?.end || ""}" min="${meta.min_date}" max="${iso(today)}">`;
    };
    kind.value = p.kind;
    render(p);
    kind.addEventListener("change", () => { render(); changed(); });
    $(".icon-btn", row).addEventListener("click", () => { row.remove(); updatePeriodButtons(); changed(); });
    return row;
  }

  function updatePeriodButtons() {
    const rows = $$(".period-row", periodsEl);
    $("#add-period").disabled = rows.length >= 6;
    for (const b of $$(".icon-btn", periodsEl)) b.disabled = rows.length <= 2;
  }

  function setPeriods(list) {
    periodsEl.replaceChildren(...list.map(periodRow));
    updatePeriodButtons();
  }

  function readPeriods() {
    return $$(".period-row", periodsEl).map((row) => {
      const kind = $("select", row).value;
      const q = (t) => $(`[data-testid="${t}"]`, row).value.trim();
      if (kind === "month") return { kind, month: q("period-month") };
      if (kind === "year") return { kind, year: q("period-year") === "" ? null : Number(q("period-year")) };
      return { kind, range: { start: q("period-start"), end: q("period-end") } };
    });
  }

  $("#add-period").addEventListener("click", () => {
    periodsEl.append(periodRow());
    updatePeriodButtons();
    changed();
  });
  setPeriods(sameMonthYears(today, 3).map((month) => ({ kind: "month", month })));

  // ---------------------------------------------------------------- read / write
  function params() {
    switch (mode) {
      case "buildup":
        return { mode, from_month: val("bu-from"), to_month: val("bu-to"), baseline: val("bu-baseline"),
          fallback: $("#bu-fallback").checked };
      case "patrol": {
        const kind = val("pa-ref-kind");
        const reference = { kind };
        if (kind === "years_ago") reference.years = num("pa-ref-years");
        if (kind === "year") reference.year = num("pa-ref-year");
        if (kind === "range") reference.range = { start: val("pa-ref-start"), end: val("pa-ref-end") };
        return { mode, period: { start: val("pa-start"), end: val("pa-end") }, reference,
          use_s1: $("#pa-s1").checked };
      }
      case "compare":
        return { mode, periods: readPeriods() };
      default:
        return { mode, period: { start: val("an-start"), end: val("an-end") },
          comparison: val("an-comparison"), model: val("an-model") };
    }
  }

  /** Fill the form from a previous request's params (used by "Edit & re-run"). */
  function load(p) {
    if (p.mode === "buildup") {
      setBuildup({ from: p.from_month, to: p.to_month });
      $("#bu-baseline").value = p.baseline || "previous_year"; // requests made before the option existed
      $("#bu-fallback").checked = p.fallback !== false;
    }
    if (p.mode === "patrol") {
      setRange("pa", p.period);
      const r = p.reference || { kind: "none" };
      $("#pa-ref-kind").value = r.kind;
      if (r.years != null) $("#pa-ref-years").value = r.years;
      if (r.year != null) $("#pa-ref-year").value = r.year;
      if (r.range) { $("#pa-ref-start").value = r.range.start; $("#pa-ref-end").value = r.range.end; }
      $("#pa-s1").checked = p.use_s1 !== false;
      showRef();
    }
    if (p.mode === "compare") setPeriods(p.periods);
    if (p.mode === "analyze") {
      setRange("an", p.period);
      $("#an-comparison").value = p.comparison;
      $("#an-model").value = p.model;
    }
    setMode(p.mode);
  }

  // Any edit inside the form re-validates.
  for (const f of $$(".mode-form")) {
    f.addEventListener("input", changed);
    f.addEventListener("change", changed);
  }

  setMode(mode);
  return { params, load, setMode, getMode: () => mode };
}
