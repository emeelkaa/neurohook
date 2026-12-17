"""Train and evaluate models that predict ECR from different feature groups.

Each feature group is standardised independently. Groups with many features
can be compressed using PCA before ridge regression predicts ECR.

Models are evaluated using repeated 5-fold cross-validation and Spearman's
rho. The same splits are used across models to ensure paired comparisons.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from neurohook.config import CV_FOLDS, CV_REPEATS

RIDGE_ALPHAS = np.logspace(-2, 4, 20)


@dataclass(frozen=True)
class FeatureGroup:
    """Stores a feature group and its optional PCA dimensionality.

    Attributes:
        name: Short label for the group, such as "clip" or "brain".
        values: Feature array with shape (videos, features).
        n_components: Number of PCA components to retain, or None to keep
            all features without dimensionality reduction.
    """

    name: str
    values: np.ndarray
    n_components: int | None = None

    @property
    def width(self) -> int:
        """Returns the number of features in the group (e.g., 40,986 for brain)."""
        return self.values.shape[1]


def stack(groups: Sequence[FeatureGroup]) -> np.ndarray:
    """Combines feature groups column-wise, in the order given (e.g. clip, simple, brain)."""
    return np.hstack([group.values for group in groups])


def build_model(groups: Sequence[FeatureGroup]) -> Pipeline:
    """Builds an unfitted preprocessing and ridge regression pipeline."""
    steps, start = [], 0
    for group in groups:
        columns = list(range(start, start + group.width))
        if group.n_components:
            preprocess = make_pipeline(StandardScaler(), PCA(group.n_components))
        else:
            preprocess = StandardScaler()
        steps.append((group.name, preprocess, columns))
        start += group.width
    return make_pipeline(ColumnTransformer(steps), RidgeCV(alphas=RIDGE_ALPHAS))


def cross_validated_scores(
    groups: Sequence[FeatureGroup],
    target: np.ndarray,
    repeats: int = CV_REPEATS,
    folds: int = CV_FOLDS,
) -> np.ndarray:
    """Evaluates a model using repeated K-fold cross-validation.

    Args:
        groups: Feature groups used to build the model.
        target: Target ECR values, with one value per video.
        repeats: Number of cross-validation repeats.
        folds: Number of folds in each repeat.

    Returns:
        Array of length ``repeats`` containing one Spearman correlation
        coefficient per repeat.
    """
    features = stack(groups)
    scores = []
    for seed in range(repeats):
        splits = KFold(n_splits=folds, shuffle=True, random_state=seed)
        predicted = cross_val_predict(build_model(groups), features, target, cv=splits)
        scores.append(spearmanr(predicted, target)[0])
    return np.asarray(scores)


def chance_scores(
    groups: Sequence[FeatureGroup],
    target: np.ndarray,
    permutations: int = 10,
    repeats: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Estimates chance-level performance using shuffled target values."""
    rng = np.random.default_rng(seed)
    return np.asarray(
        [
            cross_validated_scores(groups, rng.permutation(target), repeats=repeats).mean()
            for _ in range(permutations)
        ]
    )


@dataclass(frozen=True)
class AddedValueTest:
    """Stores the results of an added-feature permutation test.

    Attributes:
        gain: Mean Spearman rho improvement after adding the feature group.
        null_gains: Improvements obtained after shuffling the added group
            across videos.
        p_value: One-sided permutation p-value.
    """

    gain: float
    null_gains: np.ndarray
    p_value: float

    def __str__(self) -> str:
        return (
            f"gain {self.gain:+.3f} | shuffled {self.null_gains.mean():+.3f} "
            f"± {self.null_gains.std():.3f} (max {self.null_gains.max():+.3f}) "
            f"| p = {self.p_value:.3f}"
        )


def evaluate_added_value(
    base: Sequence[FeatureGroup],
    added: FeatureGroup,
    target: np.ndarray,
    permutations: int = 30,
    repeats: int = 5,
    seed: int = 1,
) -> AddedValueTest:
    """Tests whether an added feature group improves prediction beyond chance.

    Args:
        base: Feature groups included in the baseline model.
        added: Feature group being tested.
        target: Target ECR values, with one value per video.
        permutations: Number of row-shuffling permutations for the null
            distribution.
        repeats: Number of cross-validation repeats per evaluation.
        seed: Random seed for reproducible shuffling.

    Returns:
        AddedValueTest containing the observed mean gain, null gains, and
        one-sided permutation p-value.

    Note:
        The smallest possible p-value is ``1 / (permutations + 1)``.
    """
    base_scores = cross_validated_scores(base, target, repeats=repeats)
    real = cross_validated_scores([*base, added], target, repeats=repeats)
    gain = float((real - base_scores).mean())

    rng = np.random.default_rng(seed)
    null_gains = []
    for _ in range(permutations):
        shuffled = FeatureGroup(
            added.name, added.values[rng.permutation(len(target))], added.n_components
        )
        scores = cross_validated_scores([*base, shuffled], target, repeats=repeats)
        null_gains.append((scores - base_scores).mean())
    null_gains = np.asarray(null_gains)
    p_value = (1 + np.sum(null_gains >= gain)) / (1 + permutations)
    return AddedValueTest(gain=gain, null_gains=null_gains, p_value=float(p_value))


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> tuple[float, float]:
    """Calculates partial Spearman correlation while controlling for one variable.

    Args:
        x: First variable.
        y: Second variable.
        control: Variable whose linear effect is removed from both x and y.

    Returns:
        Tuple of (rho, p_value) for the correlation between the residuals.
    """
    rx, ry, rc = rankdata(x), rankdata(y), rankdata(control)

    def residual(values: np.ndarray) -> np.ndarray:
        return values - np.polyval(np.polyfit(rc, values, 1), rc)

    rho, p_value = spearmanr(residual(rx), residual(ry))
    return float(rho), float(p_value)
