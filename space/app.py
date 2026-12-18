"""Hugging Face Space: NeuroHook in content-only mode, on ZeroGPU.

Scores come from the content model (CLIP, motion, brightness, loudness), with
no brain model, and every result says so in its ``mode`` field. ZeroGPU
attaches a GPU only while ``score_on_gpu`` runs, which speeds up CLIP.
"""

from pathlib import Path

import spaces

from neurohook.app import build_app
from neurohook.features import ClipEncoder
from neurohook.scoring import HookResult, HookScorer, ModelBundle

BUNDLE_PATH = Path(__file__).with_name("neurohook_model.joblib")

# ZeroGPU pattern: move models to "cuda" at startup; a real GPU is attached
# only during calls to functions decorated with @spaces.GPU.
scorer = HookScorer(
    bundle=ModelBundle.load(BUNDLE_PATH),
    clip_encoder=ClipEncoder(device="cuda"),
)


@spaces.GPU(duration=60)
def score_on_gpu(video_path: str) -> HookResult:
    """Scores one video while a GPU is attached."""
    return scorer.score(video_path)


class ZeroGpuScorer:
    """Gives build_app the scorer interface, but runs scoring on ZeroGPU."""

    mode = scorer.mode

    def score(self, video_path: str) -> HookResult:
        """Scores one video inside a ZeroGPU allocation."""
        return score_on_gpu(video_path)


build_app(ZeroGpuScorer()).launch()
