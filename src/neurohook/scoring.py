"""Score new videos using trained models."""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from neurohook.brain import BrainEncoder
from neurohook.features import (
    ClipEncoder,
    brain_summary,
    content_features,
    per_second_content_inputs,
    per_second_inputs,
    read_frames_per_second,
)
from neurohook.media import audio_path_for, extract_audio, trim_and_resize

FULL_MODE = "full"  # content + predicted brain response (needs a GPU)
CONTENT_ONLY_MODE = "content_only"  # content features only (no GPU required)
DEFAULT_WORK_DIR = Path(tempfile.gettempdir()) / "neurohook"


@dataclass(frozen=True)
class ModelBundle:
    """Stores the trained models and reference scores required for scoring.

    Attributes:
        final_model: Content + brain model; input = [clip, simple, brain summary].
        brain_model: Brain-only model; used to score individual seconds.
        reference_scores: Out-of-fold predictions on the training videos, used
            to express a new score as a percentile.
        content_model: Content-only model; input = [clip, simple].
            None in bundles saved before content-only mode existed.
        content_reference_scores: Out-of-fold predictions of the content model.
    """

    final_model: object
    brain_model: object
    reference_scores: np.ndarray
    content_model: object | None = None
    content_reference_scores: np.ndarray | None = None

    def save(self, path: str | Path) -> None:
        """Writes the bundle as a plain dict (readable without this package)."""
        joblib.dump(asdict(self), path)

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        """Reads a bundle; missing content-model fields default to None."""
        return cls(**joblib.load(path))


@dataclass(frozen=True)
class HookResult:
    """Stores the scoring results for one video.

    Attributes:
        mode: ``"full"`` (content + brain) or ``"content_only"`` (no brain model).
        hook_score: Predicted ECR (0 = worst hook, 1 = best).
        better_than_percent: Share of reference videos with a lower predicted score.
        per_second: Score for each second (relative guide). From the brain
            model in full mode, from the content model in content-only mode.
        weakest_seconds: Lowest-scoring seconds, in time order.
    """

    mode: str
    hook_score: float
    better_than_percent: int
    per_second: list[float]
    weakest_seconds: list[int]

    def to_dict(self) -> dict:
        """Returns the result as a JSON-ready dict (the API response)."""
        return asdict(self)


class HookScorer:
    """Scores videos through preprocessing, feature extraction, and prediction.

    Runs in one of two modes, chosen by whether a brain encoder is given:

    - **full**: content + TRIBE brain features. Needs a GPU.
    - **content_only**: content features only. Runs on a CPU; slightly less
      accurate (cross-validated rho 0.33 instead of 0.39).

    Args:
        bundle: Trained models and reference scores.
        clip_encoder: Loaded CLIP image encoder.
        brain_encoder: Loaded TRIBE v2 encoder, or None for content-only mode.
        work_dir: Directory for preprocessed video and intermediate files.
        num_weakest: Number of lowest-scoring seconds to return.

    Raises:
        ValueError: In content-only mode, if the bundle has no content model.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        clip_encoder: ClipEncoder,
        brain_encoder: BrainEncoder | None = None,
        work_dir: str | Path = DEFAULT_WORK_DIR,
        num_weakest: int = 2,
    ) -> None:
        if brain_encoder is None and bundle.content_model is None:
            raise ValueError(
                "Content-only mode needs a bundle with a content model: "
                "re-run the last section of notebook 03."
            )
        self._bundle = bundle
        self._clip = clip_encoder
        self._brain = brain_encoder
        self._work_dir = Path(work_dir)
        self._num_weakest = num_weakest

    @property
    def mode(self) -> str:
        """``"full"`` with a brain encoder, ``"content_only"`` without."""
        return FULL_MODE if self._brain is not None else CONTENT_ONLY_MODE

    def score(self, video_path: str | Path) -> HookResult:
        """Predicts a video's hook score and identifies its weakest seconds.

        The video is cut to its first 10 s and resized to 480p, like the
        training clips.

        Args:
            video_path: Path to the input video.

        Returns:
            HookResult containing the mode, predicted ECR, percentile,
            per-second scores, and weakest seconds.
        """
        clip = trim_and_resize(video_path, self._work_dir / f"{Path(video_path).stem}_clip.mp4")
        if self._brain is not None:
            return self._score_full(clip)
        return self._score_content_only(clip)

    def _score_full(self, clip: Path) -> HookResult:
        """Content + brain model; per-second scores from the brain model."""
        response = self._brain.predict(clip)  # also writes the .wav used below.
        clip_vector, simple_vector = content_features(clip, audio_path_for(clip), self._clip)
        features = np.concatenate([clip_vector, simple_vector, brain_summary(response)])

        per_second = self._bundle.brain_model.predict(per_second_inputs(response))
        return self._result(
            score=float(self._bundle.final_model.predict(features[None, :])[0]),
            reference_scores=self._bundle.reference_scores,
            per_second=per_second,
        )

    def _score_content_only(self, clip: Path) -> HookResult:
        """Content model only; per-second scores from one CLIP frame per second."""
        extract_audio(clip)  # TRIBE normally writes the .wav; here ffmpeg does.
        clip_vector, simple_vector = content_features(clip, audio_path_for(clip), self._clip)
        features = np.concatenate([clip_vector, simple_vector])

        per_second_embeddings = self._clip.embed_frames(read_frames_per_second(clip))
        per_second = self._bundle.content_model.predict(
            per_second_content_inputs(per_second_embeddings, simple_vector)
        )
        return self._result(
            score=float(self._bundle.content_model.predict(features[None, :])[0]),
            reference_scores=self._bundle.content_reference_scores,
            per_second=per_second,
        )

    def _result(
        self, score: float, reference_scores: np.ndarray, per_second: np.ndarray
    ) -> HookResult:
        """Packages a score: percentile, rounding, and the weakest seconds."""
        percentile = float((reference_scores < score).mean() * 100)
        weakest = sorted(int(s) for s in np.argsort(per_second)[: self._num_weakest])
        return HookResult(
            mode=self.mode,
            hook_score=round(score, 3),
            better_than_percent=round(percentile),
            per_second=[round(float(v), 3) for v in per_second],
            weakest_seconds=weakest,
        )
