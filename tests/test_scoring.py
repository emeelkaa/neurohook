"""End-to-end tests of HookScorer with stand-in encoders (no GPU, no downloads)."""

import shutil
import subprocess

import numpy as np
import pytest

from neurohook.config import SIMPLE_FEATURE_NAMES
from neurohook.features import brain_summary
from neurohook.modeling import FeatureGroup, build_model, stack
from neurohook.scoring import CONTENT_ONLY_MODE, FULL_MODE, HookResult, HookScorer, ModelBundle

VERTICES = 30
EMBEDDING_DIM = 8  # Per-frame CLIP size in these tests (512 in reality).
CLIP_DIM = 2 * EMBEDDING_DIM  # Hook half + whole-clip half.
SECONDS = 6

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class FakeBrainEncoder:
    """Returns a response that peaks in the middle of the clip."""

    def predict(self, video_path):
        profile = np.hanning(SECONDS)[:, None]
        return (profile * np.ones((SECONDS, VERTICES))).astype(np.float32)


class FakeClipEncoder:
    """Gives every frame a different (but deterministic) embedding."""

    def embed_frames(self, frames):
        n = len(frames.images)
        return np.linspace(0, 1, n * EMBEDDING_DIM).reshape(n, EMBEDDING_DIM)

    def embed(self, frames):
        embeddings = self.embed_frames(frames)
        half = len(embeddings) // 2
        return np.concatenate([embeddings[:half].mean(axis=0), embeddings.mean(axis=0)])


def make_video(path, seconds=12):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=320x240:rate=10",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "input.mp4")


def train_bundle(with_content_model=True):
    """Models trained on random data with the real feature layout."""
    rng = np.random.default_rng(0)
    n = 40
    clip = FeatureGroup("clip", rng.normal(size=(n, CLIP_DIM)), 3)
    simple = FeatureGroup("simple", rng.normal(size=(n, len(SIMPLE_FEATURE_NAMES))))
    brain = FeatureGroup("brain", rng.normal(size=(n, 2 * VERTICES)), 3)
    target = rng.uniform(size=n)
    content_extras = {}
    if with_content_model:
        content_extras = {
            "content_model": build_model([clip, simple]).fit(stack([clip, simple]), target),
            "content_reference_scores": np.linspace(0, 1, 100),
        }
    return ModelBundle(
        final_model=build_model([clip, simple, brain]).fit(stack([clip, simple, brain]), target),
        brain_model=build_model([brain]).fit(brain.values, target),
        reference_scores=np.linspace(0, 1, 100),
        **content_extras,
    )


@pytest.fixture
def bundle():
    return train_bundle()


def assert_complete(result, expected_seconds):
    assert isinstance(result, HookResult)
    assert len(result.per_second) == expected_seconds
    assert len(result.weakest_seconds) == 2
    assert result.weakest_seconds == sorted(result.weakest_seconds)
    assert 0 <= result.better_than_percent <= 100
    assert set(result.to_dict()) == {
        "mode",
        "hook_score",
        "better_than_percent",
        "per_second",
        "weakest_seconds",
    }


def test_full_mode_returns_a_complete_result(video, bundle, tmp_path):
    scorer = HookScorer(
        bundle, FakeClipEncoder(), brain_encoder=FakeBrainEncoder(), work_dir=tmp_path / "w"
    )
    result = scorer.score(video)

    assert scorer.mode == FULL_MODE
    assert result.mode == FULL_MODE
    assert_complete(result, expected_seconds=SECONDS)


def test_content_only_mode_needs_no_brain_encoder(video, bundle, tmp_path):
    scorer = HookScorer(bundle, FakeClipEncoder(), work_dir=tmp_path / "w")
    result = scorer.score(video)

    assert scorer.mode == CONTENT_ONLY_MODE
    assert result.mode == CONTENT_ONLY_MODE
    assert_complete(result, expected_seconds=10)  # One CLIP frame per second of the 10 s clip.


def test_content_only_mode_requires_a_content_model():
    with pytest.raises(ValueError, match="content model"):
        HookScorer(train_bundle(with_content_model=False), FakeClipEncoder())


def test_input_is_trimmed_to_ten_seconds(video, bundle, tmp_path):
    work_dir = tmp_path / "w"
    HookScorer(bundle, FakeClipEncoder(), work_dir=work_dir).score(video)
    duration = float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(work_dir / "input_clip.mp4"),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert duration == pytest.approx(10, abs=0.2)


def test_bundle_round_trip(bundle, tmp_path):
    bundle.save(tmp_path / "bundle.joblib")
    loaded = ModelBundle.load(tmp_path / "bundle.joblib")
    np.testing.assert_allclose(loaded.reference_scores, bundle.reference_scores)
    assert loaded.content_model is not None


def test_old_bundles_without_content_model_still_load(tmp_path):
    import joblib

    old = train_bundle(with_content_model=False)
    joblib.dump(
        {
            "final_model": old.final_model,
            "brain_model": old.brain_model,
            "reference_scores": old.reference_scores,
        },
        tmp_path / "old.joblib",
    )
    loaded = ModelBundle.load(tmp_path / "old.joblib")
    assert loaded.content_model is None


def test_brain_summary_matches_model_width():
    response = FakeBrainEncoder().predict(None)
    assert brain_summary(response).shape == (2 * VERTICES,)
