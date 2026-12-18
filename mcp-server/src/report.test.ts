import assert from "node:assert/strict";
import { test } from "node:test";

import { DEMO_RESULT, isDemoMode, loadConfig } from "./config.js";
import { parseHookResult } from "./neurohookApi.js";
import { bar, formatCurve, formatReport } from "./report.js";

test("bar spans empty to full", () => {
  assert.equal(bar(0, 0, 1, 4), "░░░░");
  assert.equal(bar(1, 0, 1, 4), "████");
  assert.equal(bar(0.5, 0, 1, 4), "██░░");
});

test("bar is full when all values are equal", () => {
  assert.equal(bar(3, 3, 3, 4), "████");
});

test("curve has one line per second and marks the weakest seconds", () => {
  const lines = formatCurve(DEMO_RESULT);
  assert.equal(lines.length, DEMO_RESULT.per_second.length);
  assert.ok(lines[8].endsWith("← weak"));
  assert.ok(!lines[0].includes("← weak"));
});

test("report flags demo mode only when demo mode is on", () => {
  assert.ok(formatReport(DEMO_RESULT, true).startsWith("⚠️ DEMO MODE"));
  assert.ok(!formatReport(DEMO_RESULT, false).includes("DEMO MODE"));
  assert.ok(formatReport(DEMO_RESULT, false).includes("Better than 97%"));
});

test("config is in demo mode without a URL", () => {
  assert.ok(isDemoMode(loadConfig({})));
  assert.ok(isDemoMode(loadConfig({ NEUROHOOK_URL: "  " })));
  assert.ok(!isDemoMode(loadConfig({ NEUROHOOK_URL: "https://x.gradio.live" })));
});

test("report states the scoring mode", () => {
  assert.ok(formatReport(DEMO_RESULT, false).startsWith("Mode: full"));
  const cpu = { ...DEMO_RESULT, mode: "content_only" as const };
  assert.ok(formatReport(cpu, false).includes("content-only (no brain model"));
});

test("parseHookResult accepts valid results and rejects broken ones", () => {
  assert.deepEqual(parseHookResult(DEMO_RESULT), DEMO_RESULT);
  assert.throws(() => parseHookResult({ ...DEMO_RESULT, mode: "fast" }));
  assert.throws(() => parseHookResult({ hook_score: "high" }));
  assert.throws(() => parseHookResult(null));
});
