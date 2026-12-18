"""Generate predicted brain responses using Meta's TRIBE v2 model.

TRIBE v2 predicts fMRI activity at 20,484 cortical points, once per second,
from video frames and audio. Inference requires a GPU.

https://aidemos.atmeta.com/tribev2
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from neurohook.media import skip_transcription

logger = logging.getLogger(__name__)

TRIBE_REPO = "facebook/tribev2"


class BrainEncoder:
    """Wraps TRIBE v2 to predict brain responses from videos."""

    def __init__(self, cache_dir: str | Path = "/content/cache") -> None:
        """Loads TRIBE v2 (~6 GB) and download its weights if not already cached.

        Args:
            cache_dir: Directory for cached model weights and intermediate
                features.
        """
        from tribev2 import TribeModel

        self._model = TribeModel.from_pretrained(TRIBE_REPO, cache_folder=str(cache_dir))

    def predict(self, video_path: str | Path) -> np.ndarray:
        """Predicts the brain response for a preprocessed video.

        Args:
            video_path: Path to the input video.

        Returns:
            Float32 array of shape (seconds, 20484), containing predicted
            activity at each cortical point.
        """
        import torch

        skip_transcription(video_path)
        # half precision is ~3x faster on a T4; all reported results were computed this way
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            events = self._model.get_events_dataframe(video_path=str(video_path))
            response, _ = self._model.predict(events=events)
        return np.asarray(response, dtype=np.float32)


def predict_all(
    encoder: BrainEncoder,
    video_ids: Sequence[str],
    clips_dir: str | Path,
    output_dir: str | Path,
) -> list[str]:
    """Generates and saves brain-response predictions for a collection of videos.

    Saves one ``<video_id>.npy`` file per video. Existing prediction files are
    skipped, allowing the function to resume after an interrupted run.

    Args:
        encoder: Loaded TRIBE v2 model wrapper.
        video_ids: IDs of the videos to process.
        clips_dir: Directory containing preprocessed ``.mp4`` clips.
        output_dir: Directory for saved prediction arrays.

    Returns:
        List of video IDs that failed during prediction.
    """
    clips_dir, output_dir = Path(clips_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    todo = [vid for vid in video_ids if not (output_dir / f"{vid}.npy").exists()]
    logger.info("%d of %d clips left", len(todo), len(video_ids))

    failed = []
    for i, video_id in enumerate(todo, start=1):
        started = time.time()
        try:
            response = encoder.predict(clips_dir / f"{video_id}.mp4")
            np.save(output_dir / f"{video_id}.npy", response.astype(np.float16))
            logger.info(
                "[%d/%d] %s %s %.0fs", i, len(todo), video_id, response.shape, time.time() - started
            )
        except Exception as error:
            logger.warning("[%d/%d] %s failed: %s", i, len(todo), video_id, error)
            failed.append(video_id)
    return failed


def load_predictions(video_ids: Sequence[str], predictions_dir: str | Path) -> list[np.ndarray]:
    """Loads saved predictions as float32 arrays, in the order of ``video_ids``."""
    predictions_dir = Path(predictions_dir)
    return [np.load(predictions_dir / f"{vid}.npy").astype(np.float32) for vid in video_ids]
