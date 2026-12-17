"""Tests for the modelling and statistics code, on synthetic data."""

import numpy as np
import pytest

from neurohook.modeling import (
    FeatureGroup,
    build_model,
    chance_scores,
    cross_validated_scores,
    evaluate_added_value,
    partial_spearman,
    stack,
)

N_VIDEOS = 120


@pytest.fixture
def data():
    """A target, a group that predicts it, and a group of pure noise."""
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(N_VIDEOS, 5))
    target = signal[:, 0] + 0.5 * rng.normal(size=N_VIDEOS)
    noise = rng.normal(size=(N_VIDEOS, 50))
    return target, FeatureGroup("signal", signal), FeatureGroup("noise", noise, 5)


def test_stack_preserves_order():
    a = FeatureGroup("a", np.zeros((3, 2)))
    b = FeatureGroup("b", np.ones((3, 1)))
    assert stack([a, b]).tolist() == [[0, 0, 1]] * 3


def test_build_model_fits_and_predicts(data):
    target, signal, noise = data
    model = build_model([signal, noise]).fit(stack([signal, noise]), target)
    assert model.predict(stack([signal, noise])).shape == (N_VIDEOS,)


def test_informative_group_beats_noise(data):
    target, signal, noise = data
    assert cross_validated_scores([signal], target, repeats=3).mean() > 0.5
    assert abs(cross_validated_scores([noise], target, repeats=3).mean()) < 0.3


def test_scores_are_reproducible(data):
    target, signal, _ = data
    first = cross_validated_scores([signal], target, repeats=2)
    second = cross_validated_scores([signal], target, repeats=2)
    np.testing.assert_allclose(first, second)


def test_chance_scores_are_near_zero(data):
    target, signal, _ = data
    assert abs(chance_scores([signal], target, permutations=5).mean()) < 0.2


def test_added_value_detects_useful_group(data):
    target, signal, noise = data
    result = evaluate_added_value([noise], signal, target, permutations=9, repeats=2)
    assert result.gain > 0.3
    assert result.p_value == pytest.approx(0.1)  # Beats all 9 shuffles: 1 / (9 + 1).


def test_added_value_ignores_useless_group(data):
    target, signal, noise = data
    result = evaluate_added_value([signal], noise, target, permutations=9, repeats=2)
    assert result.p_value > 0.1


def test_partial_spearman_removes_confound():
    rng = np.random.default_rng(1)
    confound = rng.normal(size=300)
    x = confound + 0.1 * rng.normal(size=300)
    y = confound + 0.1 * rng.normal(size=300)
    rho, _ = partial_spearman(x, y, confound)
    assert abs(rho) < 0.2
