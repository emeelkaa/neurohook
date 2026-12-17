/** Which model produced a score. */
export type ScoringMode = "full" | "content_only";

/** Result returned by the NeuroHook scoring API for one video. */
export interface HookResult {
  /** "full" = content + brain (GPU); "content_only" = no brain model (CPU). */
  mode: ScoringMode;
  /** Predicted ECR: share of viewers who keep watching past 5 s (0 = worst, 1 = best). */
  hook_score: number;
  /** Share of the 200 reference videos with a lower predicted score. */
  better_than_percent: number;
  /** Score for each second. A relative guide, not a retention curve. */
  per_second: number[];
  /** The lowest-scoring seconds, in time order. */
  weakest_seconds: number[];
}
