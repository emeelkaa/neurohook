"""Build a dataset from SnapUGC labels and downloaded video clips."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from neurohook.config import SNAPUGC_TRAIN_CSV_DRIVE_ID
from neurohook.media import trim_and_resize

logger = logging.getLogger(__name__)

MIN_VIDEO_BYTES = 50_000  # minimum response size to accept as a video


def download_snapugc_labels(destination: str | Path) -> pd.DataFrame:
    """Downloads and loads the SnapUGC (≈106k videos) training labels.

    Args:
        destination: Path to save the CSV file.

    Returns:
        DataFrame with columns Id, Title, Description, Download_link, and ECR.
    """
    import gdown

    destination = Path(destination)
    if not destination.exists():
        gdown.download(id=SNAPUGC_TRAIN_CSV_DRIVE_ID, output=str(destination), quiet=False)
    return pd.read_csv(destination)


def balanced_order(labels: pd.DataFrame, n_bins: int = 5, seed: int = 0) -> pd.DataFrame:
    """Shuffles and interleaves videos across ECR levels.

    Videos are divided into equal-sized ECR bins, shuffled within each bin,
    and interleaved from lowest to highest ECR. This keeps the distribution
    balanced when selecting the first N rows.

    Args:
        labels: DataFrame containing an ECR column.
        n_bins: Number of ECR groups to create.
        seed: Random seed for reproducible shuffling.

    Returns:
        A reordered copy with an extra ``bin`` column (0 = lowest ECR).
    """
    ordered = labels.copy()
    ordered["bin"] = pd.qcut(ordered.ECR.rank(method="first"), n_bins, labels=False)
    ordered = ordered.groupby("bin").sample(frac=1, random_state=seed)
    ordered["_round"] = ordered.groupby("bin").cumcount()
    return ordered.sort_values(["_round", "bin"]).drop(columns="_round")


def _download_one(video_id: str, url: str, clips_dir: Path) -> str | None:
    """Downloads and preprocesses one video clip."""
    try:
        response = requests.get(url, timeout=15)
        if response.status_code != 200 or len(response.content) < MIN_VIDEO_BYTES:
            return None
        with tempfile.NamedTemporaryFile(suffix=".mp4") as raw:
            raw.write(response.content)
            raw.flush()
            trim_and_resize(raw.name, clips_dir / f"{video_id}.mp4")
        return video_id
    except Exception as error:  # expired links, timeouts, corrupt files
        logger.debug("Skipping %s: %s", video_id, error)
        return None


def _batches(frame: pd.DataFrame, size: int) -> Iterable[pd.DataFrame]:
    for start in range(0, len(frame), size):
        yield frame.iloc[start : start + size]


def download_clips(
    candidates: pd.DataFrame,
    clips_dir: str | Path,
    target: int = 200,
    workers: int = 16,
    batch_size: int = 400,
) -> pd.DataFrame:
    """Downloads and preprocesses clips until the target is reached.

    Args:
        candidates: DataFrame with Id and Download_link columns, in priority
            order (see :func:`balanced_order`).
        clips_dir: Directory where processed .mp4 clips are saved.
        target: Number of successfully downloaded clips to keep.
        workers: Maximum number of parallel download workers.
        batch_size: Number of candidates to process in each batch.

    Returns:
        DataFrame containing the successfully downloaded candidates,
        limited to target rows and kept in the original candidate order.
    """
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    saved: set[str] = set()

    for batch in _batches(candidates, batch_size):
        with ThreadPoolExecutor(workers) as pool:
            results = pool.map(
                lambda row: _download_one(row.Id, row.Download_link, clips_dir),
                batch.itertuples(),
            )
            saved.update(video_id for video_id in results if video_id)
        logger.info("Saved %d clips so far", len(saved))
        if len(saved) >= target:
            break

    kept = candidates[candidates.Id.isin(saved)].head(target)
    for extra in saved - set(kept.Id):
        (clips_dir / f"{extra}.mp4").unlink(missing_ok=True)
    return kept.reset_index(drop=True)
