"""Shared project settings and file paths.

Keep all experiment settings in one place so training and
inference always use the same configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Video preprocessing
CLIP_SECONDS = 10  # first 10s are analysed: ECR depends on the first 5s
CLIP_HEIGHT = 480  # resize to 480p for faster processing
HOOK_SECONDS = 5   # ECR measures viewers who continue watching beyond 5 seconds

# Content features
NUM_FRAMES = 8              # snapshots of the video for CLIP and motion
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
AUDIO_SAMPLE_RATE = 16_000  # samples/second (standard for speech/audio)
RMS_HOP_LENGTH = 512        # librosa default: one loudness value every 32 ms

# Names and order of "simple" features used by the model
# Keep unchanged to ensure compatibility with saved models
SIMPLE_FEATURE_NAMES = (
    "duration_sec",
    "motion",
    "brightness",
    "loudness_mean",
    "loudness_hook",
    "loudness_std",
)

# Modelling
PCA_COMPONENTS = 10     # (CLIP, brain) compressed to 10 dimensions
CV_FOLDS = 5
CV_REPEATS = 20

# Data source
# SnapUGC (Li et al., ECCV 2024): https://github.com/dasongli1/SnapUGC_Engagement
SNAPUGC_TRAIN_CSV_DRIVE_ID = "1Mv5Esq5gGuxRTayabRUb5NmHwEN3JdbD"


@dataclass(frozen=True)
class ProjectPaths:
    """Defines the locations of all project files and outputs.

    Attributes:
        root: Main project directory (e.g., /content/drive/MyDrive/neurohook).
    """

    root: Path

    @classmethod
    def at(cls, root: str | Path) -> ProjectPaths:
        """Creates a project directory and returns its file paths."""
        paths = cls(Path(root))
        paths.root.mkdir(parents=True, exist_ok=True)
        return paths

    @property
    def clips(self) -> Path:
        """Directory with 10s/480p clips, plus TRIBE audio (.wav) and transcript (.tsv) files."""
        return self.root / "snap_clips"

    @property
    def brain_predictions(self) -> Path:
        """Directory with one .npy prediction per clip, shape (seconds, 20484)."""
        return self.root / "snap_preds"

    @property
    def labels(self) -> Path:
        """CSV file with one row per clip and columns: Id, Title, Description, ECR, bin."""
        return self.root / "snap_labels.csv"

    @property
    def content_features(self) -> Path:
        """Cached CLIP embeddings and simple features, stored as 'clip' and 'simple' arrays."""
        return self.root / "content_feats.npz"

    @property
    def model_bundle(self) -> Path:
        """Joblib file containing trained models used by the scoring API."""
        return self.root / "neurohook_model.joblib"

    @property
    def results_csv(self) -> Path:
        """CSV file containing cross-validation scores for each model."""
        return self.root / "results.csv"

    @property
    def results_plot(self) -> Path:
        """PNG bar chart comparing the main model results."""
        return self.root / "results.png"
