// Pure date helpers (UTC, date-only). No DOM access, so they can be unit-tested with `node --test`.

const pad = (n) => String(n).padStart(2, "0");

/** "YYYY-MM-DD" -> Date at UTC midnight. */
export function parseIso(s) {
  const [y, m, d] = s.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d || 1));
}

export const iso = (d) => `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
export const monthStr = (d) => `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}`;

/** Add n calendar months, clamping the day (Mar 31 - 1 month = Feb 28/29). */
export function addMonths(d, n) {
  const y = d.getUTCFullYear(), m = d.getUTCMonth() + n;
  const last = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  return new Date(Date.UTC(y, m, Math.min(d.getUTCDate(), last)));
}

/** {start, end} covering the last n months up to and including today. */
export function lastMonths(today, n) {
  return { start: iso(addMonths(today, -n)), end: iso(today) };
}

/** The most recent fully finished calendar month. */
export const lastCompleteMonth = (today) => addMonths(new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), 1)), -1);

/** n consecutive months ending with the last complete month: {from: "YYYY-MM", to: "YYYY-MM"}. */
export function lastCompleteMonths(today, n) {
  const to = lastCompleteMonth(today);
  return { from: monthStr(addMonths(to, -(n - 1))), to: monthStr(to) };
}

/** The last complete month in each of the last n years, oldest first. */
export function sameMonthYears(today, n) {
  const m = lastCompleteMonth(today);
  return Array.from({ length: n }, (_, i) => monthStr(addMonths(m, -12 * (n - 1 - i))));
}

/** The last n finished calendar years, oldest first. */
export function lastFullYears(today, n) {
  const y = today.getUTCFullYear();
  return Array.from({ length: n }, (_, i) => y - n + i);
}
