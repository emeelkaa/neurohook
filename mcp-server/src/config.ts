import type { HookResult } from "./types.js";

/** Runtime settings, read once from environment variables. */
export interface Config {
  /** Public Gradio link of the scoring API. Empty means demo mode. */
  apiUrl: string;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  return { apiUrl: (env.NEUROHOOK_URL ?? "").trim() };
}

export function isDemoMode(config: Config): boolean {
  return config.apiUrl === "";
}

/** A real result (a fast-paced creator video), returned in demo mode. */
export const DEMO_RESULT: HookResult = {
  mode: "full",
  hook_score: 0.733,
  better_than_percent: 97,
  per_second: [0.667, 0.725, 0.74, 0.739, 0.754, 0.768, 0.73, 0.622, 0.547, 0.559, 0.593],
  weakest_seconds: [8, 9],
};
