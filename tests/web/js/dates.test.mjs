// node --test tests/web/js
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  addMonths, iso, lastCompleteMonths, lastFullYears, lastMonths, parseIso, sameMonthYears,
} from "../../../src/pixel_patrol/web/static/js/dates.js";

const d = parseIso;

test("addMonths clamps the day", () => {
  assert.equal(iso(addMonths(d("2024-03-31"), -1)), "2024-02-29");
  assert.equal(iso(addMonths(d("2023-03-31"), -1)), "2023-02-28");
  assert.equal(iso(addMonths(d("2024-01-15"), -13)), "2022-12-15");
});

test("lastMonths", () => {
  assert.deepEqual(lastMonths(d("2025-06-30"), 3), { start: "2025-03-30", end: "2025-06-30" });
});

test("lastCompleteMonths ends with the previous month", () => {
  assert.deepEqual(lastCompleteMonths(d("2025-01-10"), 12), { from: "2024-01", to: "2024-12" });
  assert.deepEqual(lastCompleteMonths(d("2025-03-31"), 1), { from: "2025-02", to: "2025-02" });
});

test("sameMonthYears / lastFullYears are oldest first", () => {
  assert.deepEqual(sameMonthYears(d("2025-03-05"), 3), ["2023-02", "2024-02", "2025-02"]);
  assert.deepEqual(lastFullYears(d("2025-03-05"), 3), [2022, 2023, 2024]);
});
