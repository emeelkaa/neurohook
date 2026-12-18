# NeuroHook

**Does a brain-encoding model predict whether a short video hooks its viewers?**

NeuroHook tests whether Meta's [TRIBE v2](https://huggingface.co/facebook/tribev2), a model that
predicts human fMRI responses to video, carries information about how well a short video holds
attention. It then turns the result into a tool: a scoring API, a public demo and an
[MCP](https://modelcontextprotocol.io) server that lets an AI agent score a video and suggest edits
for its weakest seconds.

**[▶ Try it on Hugging Face](https://huggingface.co/spaces/emeelkaa/neurohook)** · no install, no GPU of your own

---

## Result

On 200 Snapchat Spotlight videos, **TRIBE v2's predicted brain response adds significant
predictive signal beyond content features**, while the simple "global brain signal" does not
reach significance.

<img src="docs/results.png" alt="Cross-validated prediction of ECR for each model" width="600">

| Model | Features | Spearman ρ with ECR |
|---|---|---|
| Simple | length, motion, brightness, loudness | −0.085 ± 0.051 |
| Content | CLIP image embeddings + simple | 0.327 ± 0.042 |
| Brain only | TRIBE v2 predicted response | 0.195 ± 0.026 |
| **Content + brain** | **all of the above** | **0.387 ± 0.031** |
| Chance level | content + brain, shuffled labels | −0.032 ± 0.080 |

*Mean ± SD over 20 repeats of 5-fold cross-validation with identical splits for every model.*

- **Brain features add signal beyond content:** ρ rises from 0.327 to 0.387 (+0.06), and the
  brain features helped in 19 of the 20 repeats. In a permutation test (5 repeats per run), the
  real gain is +0.068; when each video is given another video's brain features instead, the
  "gain" is −0.091 ± 0.044 (best of 30 shuffles: +0.046). The real gain beats all 30 shuffles:
  **permutation p = 0.032**, the smallest value possible with 30 shuffles.
- **The global brain signal alone is weak:** ρ = 0.12 (p = 0.09) for the whole clip and
  ρ = 0.13 (p = 0.06) for the first 5 s. Controlling for video length barely changes this
  (ρ = 0.11 and 0.12), so it is not just a length effect.

**Target.** ECR (engagement continuation rate) is the share of viewers who keep watching past
the first 5 seconds, which makes it a direct measure of a video's hook. In the released labels it
is spread uniformly between 0 and 1, like a percentile rank, so models are scored with rank
correlation.

---

## How it works

```mermaid
flowchart LR
    V[Video] --> P[First 10 s, 480p]
    P --> T[TRIBE v2<br/>predicted fMRI<br/>20,484 points × seconds]
    P --> C[CLIP · motion ·<br/>brightness · loudness]
    T --> B[Brain summary<br/>hook + whole clip]
    B --> M[PCA → ridge regression]
    C --> M
    M --> S[Hook score + percentile<br/>+ weakest seconds]
```

1. **Data.** 200 clips from [SnapUGC](https://github.com/dasongli1/SnapUGC_Engagement), sampled
   roughly evenly across five ECR levels, cut to their first 10 s at 480p.
2. **Brain features.** TRIBE v2 predicts the cortical response at 20,484 points for every second.
   Each clip is summarised as its average response during the first 5 s (the hook) and over the
   whole clip. Speech-to-text is skipped, so predictions use video and audio only.
3. **Content features.** CLIP ViT-B/32 embeddings of 8 frames (hook half and whole clip), plus
   length, motion, brightness and three loudness measures.
4. **Models.** Each feature group is standardised, large groups are compressed to 10 PCA
   components, and a ridge regression predicts ECR. All preprocessing is fitted inside the
   cross-validation folds, so no information leaks from test videos.
5. **Per-second scores.** Each second is scored on its own by the brain-only model (or, in CPU
   mode, by the content model on one frame per second). The lowest seconds are reported as the
   weakest. This is a relative guide to where predicted engagement dips, not a measured retention
   curve.

---

## Two modes

| | Full | Content-only |
|---|---|---|
| Features | content + predicted brain response | content only |
| Accuracy (ρ) | 0.39 | 0.33 |
| Needs | a GPU (free Colab T4 works), ~1–2 min per video | nothing on your side: runs on the Hugging Face Space |
| Where | [`notebooks/04_serve_api`](notebooks/04_serve_api.ipynb) | [the Space](https://huggingface.co/spaces/emeelkaa/neurohook) |

Every result states its `mode`, so the two are never confused.

---

## Use it from Claude (MCP)

The MCP server exposes one tool, `score_video`. An agent scores a local video, reads the
per-second curve, and suggests concrete edits for the weakest seconds.

```bash
cd mcp-server
npm install
npm run build
```

Add it to Claude Desktop (**Settings → Developer → Edit Config**):

```json
{
  "mcpServers": {
    "neurohook": {
      "command": "node",
      "args": ["/absolute/path/to/neurohook/mcp-server/build/index.js"],
      "env": { "NEUROHOOK_URL": "emeelkaa/neurohook" }
    }
  }
}
```

`NEUROHOOK_URL` is either the Space name (content-only mode) or the `*.gradio.live` link printed by
notebook 04 (full mode). Left empty, the server runs in a clearly labelled demo mode. If Claude
Desktop can't find `node`, use the full path from `which node`.

Then ask: *"Score the video /path/to/clip.mp4 and suggest how to fix the weak seconds."*

---

## Reproduce

The notebooks run on Google Colab and call the `neurohook` package. Run them in order:

| Notebook | Runtime | What it does |
|---|---|---|
| [`01_collect_data`](notebooks/01_collect_data.ipynb) | CPU, ~20 min | downloads 200 balanced, labelled clips |
| [`02_brain_responses`](notebooks/02_brain_responses.ipynb) | T4 GPU, ~4 h | TRIBE v2 predictions (resumable across sessions) |
| [`03_analysis`](notebooks/03_analysis.ipynb) | CPU, ~25 min | features, models, statistics, final model bundle |
| [`04_serve_api`](notebooks/04_serve_api.ipynb) | T4 GPU | full-mode scoring API with a public link |

Notebooks 02 and 04 need a HuggingFace token stored as the Colab secret `HF_TOKEN`.

---

## Repository layout

```
src/neurohook/      Python package: all logic
  config.py           settings and file locations
  media.py            ffmpeg helpers
  data.py             SnapUGC labels and balanced clip download
  brain.py            TRIBE v2 wrapper (GPU)
  features.py         content features and brain summaries
  modeling.py         models, cross-validation, permutation tests
  scoring.py          end-to-end scorer (full and content-only modes)
  app.py              Gradio web API
  reporting.py        tables and figures
notebooks/          Colab notebooks, run in order
space/              Hugging Face Space (content-only mode on ZeroGPU)
mcp-server/         TypeScript MCP server exposing `score_video`
tests/              pytest suite (no GPU or downloads needed)
```

## Development

```bash
pip install -e ".[content,dev]"
pytest
ruff check src tests

cd mcp-server && npm install && npm test
```

The tests use stand-in encoders, so they need neither a GPU nor model downloads. Tests that build
videos need `ffmpeg` and are skipped without it.

**Intel Macs:** recent PyTorch and numba releases no longer ship Intel macOS builds. For local
development, install only what the tests need, and run scoring on Colab or the Space:

```bash
pip install -e ".[dev]" opencv-python-headless "librosa>=0.10" "numba==0.62.1" "llvmlite==0.45.1" "numpy<2.4"
```

---

## Limitations

- **Small sample.** 200 videos from one platform (Snapchat Spotlight). The effect is significant
  but modest; a larger and more varied dataset is needed before drawing broad conclusions.
- **Content baseline.** The content model uses CLIP, not the V-JEPA 2 video features that TRIBE
  builds on. The result shows that TRIBE's predicted response adds signal beyond CLIP-based content
  features; whether it adds signal beyond TRIBE's own inputs is still open.
- **No speech.** Transcription is skipped, so the language part of TRIBE is unused.
- **Predicted, not measured, brain activity.** TRIBE models an average viewer. Scores describe
  correlations with engagement, not causes.
- **Per-second scores** are a rough guide to relative dips, not a retention curve.

## Next steps

- Compare against V-JEPA 2 features, to test the brain mapping itself.
- Distil the brain features into a small model, so full mode runs without TRIBE.
- Agent tools to look at frames, cut weak seconds and re-score the edit.

---

## Credits and licenses

- Code: [MIT](LICENSE).
- [TRIBE v2](https://huggingface.co/facebook/tribev2) by Meta, released under **CC BY-NC 4.0**.
  Full mode is for non-commercial use.
- [SnapUGC](https://github.com/dasongli1/SnapUGC_Engagement) dataset from
  [*Delving Deep into Engagement Prediction of Short Videos*](https://arxiv.org/abs/2410.00289)
  (Li et al., ECCV 2024), used under its own terms. No videos are redistributed in this repository.
- [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B/32 with OpenAI weights.

Built by [Emil Kim](https://github.com/emeelkaa).
