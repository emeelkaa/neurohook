"""Utilities for processing video files."""

from __future__ import annotations

import subprocess
from pathlib import Path

from neurohook.config import CLIP_HEIGHT, CLIP_SECONDS


def trim_and_resize(
    source: str | Path,
    destination: str | Path,
    seconds: int = CLIP_SECONDS,
    height: int = CLIP_HEIGHT,
) -> Path:
    """Trims and resizes a video.

    Args:
        source: Path to the input video.
        destination: Path for the output .mp4 file.
        seconds: Number of seconds to keep from the beginning.
        height: Output height in pixels (width is scaled proportionally).

    Returns:
        Path to the processed video.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-t",
            str(seconds),
            "-vf",
            f"scale=-2:{height}",
            str(destination),
        ],
        check=True,
    )
    return destination


def skip_transcription(video_path: str | Path) -> Path:
    """Creates an empty ``<name>.tsv`` transcript so TRIBE skips speech-to-text."""
    transcript = Path(video_path).with_suffix(".tsv")
    if not transcript.exists():
        transcript.touch()
    return transcript


def audio_path_for(video_path: str | Path) -> Path:
    """Returns ``<name>.wav``, where TRIBE (or :func:`extract_audio`) writes the audio."""
    return Path(video_path).with_suffix(".wav")


def extract_audio(video_path: str | Path) -> Path:
    """Writes the video's soundtrack to ``<name>.wav``, like TRIBE does.

    Used when TRIBE is not run (content-only mode). Silent videos produce no file, which
    :func:`neurohook.features.loudness_features` treats as silence.

    Args:
        video_path: Path to the video file.

    Returns:
        Path where the .wav file is (or would be, for silent videos).
    """
    audio = audio_path_for(video_path)
    audio.unlink(missing_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-vn", str(audio)],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:  # ffmpeg fails when there is no audio stream.
        audio.unlink(missing_ok=True)
    return audio
