import { Client, handle_file } from "@gradio/client";

import type { HookResult } from "./types.js";

/**
 * Sends a local video to the NeuroHook Gradio app and returns its score.
 *
 * The parameter name `video_path` must match the Python function in
 * `src/neurohook/app.py`. If Gradio's "Use via API" page shows a different
 * input format, update it here only.
 */
export async function scoreVideo(apiUrl: string, videoPath: string): Promise<HookResult> {
  const client = await Client.connect(apiUrl);
  const response = await client.predict("/predict", {
    video_path: { video: handle_file(videoPath) },
  });
  const [result] = response.data as [unknown];
  return parseHookResult(result);
}

/** Checks that an API response has the expected shape. */
export function parseHookResult(value: unknown): HookResult {
  const result = value as Partial<HookResult> | null;
  const isNumberArray = (items: unknown) =>
    Array.isArray(items) && items.every((item) => typeof item === "number");

  if (
    !result ||
    (result.mode !== "full" && result.mode !== "content_only") ||
    typeof result.hook_score !== "number" ||
    typeof result.better_than_percent !== "number" ||
    !isNumberArray(result.per_second) ||
    !isNumberArray(result.weakest_seconds)
  ) {
    throw new Error(`Unexpected API response: ${JSON.stringify(value)}`);
  }
  return result as HookResult;
}
