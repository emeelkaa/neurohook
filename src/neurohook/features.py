"""Extract content features and brain-response summaries from video clips.

Content features describe the video itself, including visual appearance,
motion, brightness, and loudness. Brain features summarise TRIBE's predicted
brain response.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurohook.config import (
    AUDIO_SAMPLE_RATE,
    CLIP_MODEL,
    CLIP_PRETRAINED,
    HOOK_SECONDS,
    NUM_FRAMES,
    RMS_HOP_LENGTH,
)


# Brain features
def brain_summary(response: np.ndarray, hook_seconds: int = HOOK_SECONDS) -> np.ndarray:
    """Concatenates the average response during the hook and over the whole clip."""
    return np.concatenate([response[:hook_seconds].mean(axis=0), response.mean(axis=0)])


def per_second_inputs(response: np.ndarray) -> np.ndarray:
    """Repeats each second in both halves, to score seconds with the brain model."""
    return np.concatenate([response, response], axis=1)


def global_brain_signal(response: np.ndarray, seconds: int | None = None) -> float:
    """Computes global field power: spread across vertices, averaged over time."""
    if seconds is not None:
        response = response[:seconds]
    return float(response.std(axis=1).mean())


# Content features
PositionChooser = Callable[[int, float], np.ndarray]  # (total_frames, fps) -> frame positions


@dataclass
class Frames:
    """Stores video frames sampled for visual feature extraction.

    Attributes:
        images: List of BGR uint8 images, as returned by OpenCV.
        duration_sec: Total video duration in seconds.
    """

    images: list[np.ndarray]
    duration_sec: float


def _read_frames_at(path: str | Path, choose_positions: PositionChooser) -> Frames:
    """Reads the frames chosen by ``choose_positions(total_frames, fps)``.

    Raises:
        ValueError: If no frames can be read from the video.
    """
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS) or 25.0
        images = []
        for position in choose_positions(total, fps):
            video.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, image = video.read()
            if ok:
                images.append(image)
    finally:
        video.release()
    if not images:
        raise ValueError(f"Could not read any frame from {path}")
    return Frames(images=images, duration_sec=total / fps)


def read_frames(path: str | Path, num_frames: int = NUM_FRAMES) -> Frames:
    """Reads evenly spaced frames from a video.

    Args:
        path: Path to the input video.
        num_frames: Number of frame positions to sample across the video.

    Returns:
        Frames containing the successfully read images and video duration.

    Raises:
        ValueError: If no frames can be read from the video.
    """
    return _read_frames_at(
        path, lambda total, fps: np.linspace(0, max(total - 1, 0), num_frames).astype(int)
    )


def read_frames_per_second(path: str | Path) -> Frames:
    """Reads one frame from the middle of every second of a video.

    Args:
        path: Path to the input video.

    Returns:
        Frames with one image per second, in time order.

    Raises:
        ValueError: If no frames can be read from the video.
    """

    def middle_of_each_second(total: int, fps: float) -> np.ndarray:
        seconds = max(int(np.ceil(total / fps)), 1)
        positions = ((np.arange(seconds) + 0.5) * fps).astype(int)
        return np.clip(positions, 0, max(total - 1, 0))

    return _read_frames_at(path, middle_of_each_second)


def motion_and_brightness(frames: Frames) -> tuple[float, float]:
    """Calculates visual motion and average brightness from sampled frames.

    Args:
        frames: Sampled video frames.

    Returns:
        Tuple of (motion, brightness). Motion is the mean absolute pixel
        difference between consecutive frames. Brightness is the mean
        grayscale intensity on a scale from 0 to 255.
    """
    import cv2

    # frames are resized and converted to grayscale to reduce noise and speed up calculations
    gray = [
        cv2.cvtColor(cv2.resize(image, (64, 64)), cv2.COLOR_BGR2GRAY).astype(np.float64)
        for image in frames.images
    ]
    changes = [np.abs(curr - prev).mean() for prev, curr in zip(gray[:-1], gray[1:], strict=True)]
    motion = float(np.mean(changes)) if changes else 0.0
    brightness = float(np.mean([g.mean() for g in gray]))
    return motion, brightness


def loudness_features(audio_path: str | Path, hook_seconds: int = HOOK_SECONDS) -> list[float]:
    """Extracts mean loudness, hook loudness, and loudness variability.

    Args:
        audio_path: Path to the audio file.
        hook_seconds: Number of initial seconds included in the hook feature.

    Returns:
        List containing [mean RMS, mean hook RMS, RMS standard deviation].
    """
    import librosa

    audio_path = Path(audio_path)
    if not audio_path.exists():
        return [0.0, 0.0, 0.0]
    audio, sample_rate = librosa.load(audio_path, sr=AUDIO_SAMPLE_RATE)
    if audio.size == 0:
        return [0.0, 0.0, 0.0]
    rms = librosa.feature.rms(y=audio, hop_length=RMS_HOP_LENGTH)[0]
    hook = rms[: int(hook_seconds * sample_rate / RMS_HOP_LENGTH)]
    return [float(rms.mean()), float(hook.mean()), float(rms.std())]


class ClipEncoder:
    """Extracts visual embeddings from sampled video frames using CLIP."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL,
        pretrained: str = CLIP_PRETRAINED,
        device: str = "cpu",
    ) -> None:
        """Loads the CLIP model and its image preprocessing pipeline.

        Args:
            model_name: OpenCLIP model architecture.
            pretrained: Name of the pretrained weights to load.
            device: Where to run CLIP, e.g. "cpu" or "cuda".
        """
        import open_clip

        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._device = device
        self._model.to(device).eval()

    def embed_frames(self, frames: Frames) -> np.ndarray:
        """Computes one L2-normalised CLIP embedding per frame.

        Args:
            frames: Sampled video frames.

        Returns:
            Array of shape (frames, 512).
        """
        import cv2
        import torch
        from PIL import Image

        batch = torch.stack(
            [
                self._preprocess(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                for image in frames.images
            ]
        )
        with torch.no_grad():
            embeddings = self._model.encode_image(batch.to(self._device)).cpu().numpy()
        return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    def embed(self, frames: Frames) -> np.ndarray:
        """Extracts and aggregates CLIP embeddings from sampled video frames.

        Args:
            frames: Sampled video frames.

        Returns:
            Vector of length 1024, formed by concatenating the mean embedding
            of the first half (512) of the frames and the mean embedding of all
            frames (512).
        """
        embeddings = self.embed_frames(frames)
        half = len(embeddings) // 2
        return np.concatenate([embeddings[:half].mean(axis=0), embeddings.mean(axis=0)])


def content_features(
    video_path: str | Path, audio_path: str | Path, clip_encoder: ClipEncoder
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (clip_vector, simple_vector) for one clip; see SIMPLE_FEATURE_NAMES."""
    frames = read_frames(video_path)
    motion, brightness = motion_and_brightness(frames)
    simple = [frames.duration_sec, motion, brightness, *loudness_features(audio_path)]
    return clip_encoder.embed(frames), np.asarray(simple, dtype=np.float64)


def per_second_content_inputs(
    frame_embeddings: np.ndarray, simple_vector: np.ndarray
) -> np.ndarray:
    """Creates one content-model input per second.

    Mirrors :func:`per_second_inputs`: each second's CLIP embedding fills both
    halves of the CLIP vector. The simple features describe the whole clip and
    are the same for every second, so only the CLIP part varies.

    Args:
        frame_embeddings: One CLIP embedding per second, shape (seconds, 512).
        simple_vector: Simple features of the whole clip, shape (6,).

    Returns:
        Array with shape (seconds, 1024 + 6), in the column order of the
        content model: [clip, simple].
    """
    seconds = len(frame_embeddings)
    return np.hstack([frame_embeddings, frame_embeddings, np.tile(simple_vector, (seconds, 1))])
