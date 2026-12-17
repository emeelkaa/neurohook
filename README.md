# NeuroHook

**Does a brain-encoding model predict whether a short video hooks its viewers?**

> Full write-up, results and demo: coming with the release.

## Repository layout

```
src/neurohook/      Python package: all logic lives here
  config.py           constants and file locations
  media.py            ffmpeg helpers
  data.py             SnapUGC labels and balanced clip download
  brain.py            TRIBE v2 wrapper (GPU)
  features.py         content features (CLIP, motion, loudness) and brain summaries
  modeling.py         models, cross-validation, permutation tests
  scoring.py          end-to-end scorer for new videos
  app.py              Gradio web API
  reporting.py        tables and charts
notebooks/          thin Colab notebooks, run in order
  01_collect_data       CPU  · download 200 labelled clips
  02_brain_responses    GPU  · TRIBE v2 predictions (resumable)
  03_analysis           CPU  · experiment, statistics, final models
  04_serve_api          GPU  · public scoring API
mcp-server/         TypeScript MCP server that exposes `score_video` to agents
tests/              pytest suite (no GPU or downloads needed)
```

## Development

```bash
pip install -e ".[content,dev]"
pytest
ruff check src tests

cd mcp-server && npm install && npm test
```
