#!/usr/bin/env node
/**
 * NeuroHook MCP server: lets an agent score a video's hook and suggest edits.
 *
 * Talks to the client over stdio. Logs go to stderr, because stdout carries
 * the protocol.
 */
import { existsSync } from "node:fs";
import { isAbsolute } from "node:path";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

import { DEMO_RESULT, isDemoMode, loadConfig } from "./config.js";
import { scoreVideo } from "./neurohookApi.js";
import { formatReport } from "./report.js";

const config = loadConfig();
const demoMode = isDemoMode(config);

const server = new McpServer({ name: "neurohook", version: "0.1.0" });

function errorResult(text: string) {
  return { content: [{ type: "text" as const, text }], isError: true };
}

server.registerTool(
  "score_video",
  {
    title: "Score a video's hook",
    description:
      "Predicts how well a short video hooks viewers (its first 10 seconds) from its content " +
      "and, in full mode, Meta's TRIBE v2 brain-response model. The report states which " +
      "mode was used. Returns an overall hook score, " + +
      "a per-second engagement curve and the weakest seconds. After scoring, suggest concrete " +
      "edits for the weakest seconds (a cut, on-screen text, a sound change, a stronger visual).",
    inputSchema: {
      video_path: z.string().describe("Absolute path to a local video file, e.g. /Users/me/clip.mp4"),
    },
  },
  async ({ video_path }) => {
    if (!isAbsolute(video_path)) {
      return errorResult(`Please pass an absolute path, got: ${video_path}`);
    }
    if (!existsSync(video_path)) {
      return errorResult(`File not found: ${video_path}`);
    }

    try {
      const result = demoMode ? DEMO_RESULT : await scoreVideo(config.apiUrl, video_path);
      return { content: [{ type: "text" as const, text: formatReport(result, demoMode) }] };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error("score_video failed:", message);
      return errorResult(
        `NeuroHook API error: ${message}\n` +
          "Is the Colab notebook (04_serve_api) running, and is NEUROHOOK_URL up to date?",
      );
    }
  },
);

await server.connect(new StdioServerTransport());
console.error(`NeuroHook MCP server running (${demoMode ? "demo mode" : config.apiUrl})`);
