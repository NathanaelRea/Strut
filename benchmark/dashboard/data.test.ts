import assert from "node:assert/strict";
import test from "node:test";
import { filterFromHash, filterRows, parseHistory, segments, shape } from "./data.ts";

const rows = parseHistory(`
{"date":"2026-01-01","main_sha":"a","anchor_sha":"x","cpu_model":"AMD EPYC 7763","geomean":{"ratio":1.25}}
{"date":"2026-01-02","main_sha":"b","anchor_sha":"y","cpu_simd":"avx512","cases":{"beam":{"ratio":0.5}}}
`);

test("history filters understand legacy CPU models and explicit SIMD", () => {
  assert.equal(filterFromHash("#cpu=simd%3Aavx2", rows), "simd:avx2");
  assert.equal(filterFromHash("#cpu=unknown", rows), "all");
  assert.deepEqual(filterRows(rows, "simd:avx512"), [rows[1]]);
});

test("missing measurements stay empty and chart lines stop at anchor changes", () => {
  const data = shape(rows);
  assert.deepEqual(data.anchorChanges, [1]);
  assert.deepEqual(data.geomean, [{ v: 25, lo: null, hi: null }, null]);
  assert.deepEqual(data.cases[0].points, [null, { v: -50, lo: null, hi: null }]);
  assert.deepEqual(segments(data.commits, [data.geomean[0], data.cases[0].points[1]], Boolean), [[0], [1]]);
});
