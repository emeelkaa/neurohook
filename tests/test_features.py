"""Tests for feature extraction that need no models or downloads."""

import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from neurohook.data import balanced_order
from neurohook.features import (
    Frames,
    brain_summary,
    global_brain_signal,
    loudness_features,
    motion_and_brightness,
    per_second_content_inputs,
    per_second_inputs,
    read_frames_per_second,
)
from neurohook.media import extract_audio


def test_brain_summary_concatenates_hook_and_whole_clip():
    response = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    summary = brain_summary(response, hook_seconds=2)
    np.testing.assert_allclose(summary[:3], response[:2].mean(axis=0))
    np.testing.assert_allclose(summary[3:], response.mean(axis=0))


def test_brain_summary_handles_clips_shorter_than_the_hook():
    response = np.ones((3, 4))
    assert brain_summary(response, hook_seconds=5).shape == (8,)


def test_per_second_inputs_match_summary_layout():
    response = np.random.default_rng(0).normal(size=(6, 4))
    inputs = per_second_inputs(response)
    assert inputs.shape == (6, 8)
    # A clip made of one repeated second has the same summary as that second's input.
    one_second = np.repeat(response[2:3], 6, axis=0)
    np.testing.assert_allclose(brain_summary(one_second), inputs[2])


def test_global_brain_signal_is_zero_for_flat_response():
    assert global_brain_signal(np.full((5, 10), 3.0)) == 0.0


def test_motion_is_zero_for_a_still_video():
    still = np.full((32, 32, 3), 100, dtype=np.uint8)
    motion, brightness = motion_and_brightness(Frames(images=[still] * 4, duration_sec=4))
    assert motion == 0.0
    assert brightness == pytest.approx(100, abs=1)


def test_motion_is_positive_when_the_picture_changes():
    dark = np.zeros((32, 32, 3), dtype=np.uint8)
    light = np.full((32, 32, 3), 255, dtype=np.uint8)
    motion, _ = motion_and_brightness(Frames(images=[dark, light], duration_sec=1))
    assert motion > 200


def test_loudness_is_zero_without_audio(tmp_path):
    assert loudness_features(tmp_path / "missing.wav") == [0.0, 0.0, 0.0]


def test_balanced_order_interleaves_bins():
    labels = pd.DataFrame({"Id": [str(i) for i in range(100)], "ECR": np.linspace(0, 1, 100)})
    ordered = balanced_order(labels, n_bins=5)
    assert sorted(ordered.head(10).bin.value_counts().tolist()) == [2] * 5
    assert set(ordered.Id) == set(labels.Id)


def test_per_second_content_inputs_layout():
    embeddings = np.arange(3 * 4, dtype=float).reshape(3, 4)
    simple = np.array([7.0, 8.0])
    inputs = per_second_content_inputs(embeddings, simple)
    assert inputs.shape == (3, 4 + 4 + 2)
    np.testing.assert_allclose(inputs[1], [4, 5, 6, 7, 4, 5, 6, 7, 7, 8])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_read_frames_per_second_gives_one_frame_per_second(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=64x48:rate=10",
            str(video),
        ],
        check=True,
    )
    frames = read_frames_per_second(video)
    assert len(frames.images) == 4
    assert frames.duration_sec == pytest.approx(4, abs=0.1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_extract_audio_handles_sound_and_silence(tmp_path):
    with_sound = tmp_path / "sound.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=64x48:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-shortest",
            str(with_sound),
        ],
        check=True,
    )
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=64x48:rate=10",
            str(silent),
        ],
        check=True,
    )

    assert extract_audio(with_sound).exists()
    assert loudness_features(extract_audio(with_sound))[0] > 0
    assert not extract_audio(silent).exists()
    assert loudness_features(extract_audio(silent)) == [0.0, 0.0, 0.0]
