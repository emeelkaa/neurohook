import type { HookResult, ScoringMode } from "./types.js";

const BAR_WIDTH = 20;

/** How each mode is described to the agent. */
const MODE_LABELS: Record<ScoringMode, string> = {
  full: "full (content + predicted brain response)",
  content_only: "content-only (CPU fallback, no brain model, slightly less accurate)",
};

/** A text bar such as `████████░░░░`, scaled between min and max. */
export function bar(value: number, min: number, max: number, width = BAR_WIDTH): string {
  const fraction = max > min ? (value - min) / (max - min) : 1;
  const filled = Math.round(Math.min(Math.max(fraction, 0), 1) * width);
  return "█".repeat(filled) + "░".repeat(width - filled);
}

/** One line per second, with the weakest seconds marked. */
export function formatCurve(result: HookResult): string[] {
  const min = Math.min(...result.per_second);
  const max = Math.max(...result.per_second);
  return result.per_second.map((value, second) => {
    const label = `${String(second).padStart(2)}s`;
    const marker = result.weakest_seconds.includes(second) ? "  ← weak" : "";
    return `${label} ${bar(value, min, max)} ${value.toFixed(2)}${marker}`;
  });
}

/** The full text report that the agent reads. */
export function formatReport(result: HookResult, demoMode: boolean): string {
  const lines = [
    `Mode: ${MODE_LABELS[result.mode]}`,
    `Hook score: ${result.hook_score.toFixed(2)}`,
    `Better than ${result.better_than_percent}% of 200 reference Snapchat videos`,
    "",
    "Predicted engagement per second (relative):",
    ...formatCurve(result),
    "",
    `Weakest seconds: ${result.weakest_seconds.join(", ")}`,
    "",
    "Notes:",
    "- The score predicts ECR: the share of viewers who keep watching past 5 s.",
    "- Only the first 10 s are scored. The per-second curve is a rough guide to",
    "  where predicted engagement dips, not a measured retention curve.",
  ];
  if (demoMode) {
    lines.unshift("⚠️ DEMO MODE: example result, the live API is not connected.", "");
  }
  return lines.join("\n");
}
