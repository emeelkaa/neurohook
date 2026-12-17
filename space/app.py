"""Hugging Face Space: NeuroHook in content-only (CPU) mode.

Free CPU hardware is enough: no TRIBE, no GPU. Scores come from the content
model (CLIP, motion, brightness, loudness), and every result says so in its
``mode`` field.
"""

from pathlib import Path

from neurohook.app import build_app
from neurohook.features import ClipEncoder
from neurohook.scoring import HookScorer, ModelBundle

BUNDLE_PATH = Path(__file__).with_name("neurohook_model.joblib")

scorer = HookScorer(bundle=ModelBundle.load(BUNDLE_PATH), clip_encoder=ClipEncoder())
build_app(scorer).launch()
