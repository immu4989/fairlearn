# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Investigation of issue #1261.

Reporter (CarlaFernandez) observed that ExponentiatedGradient with a
CatBoost classifier produced different MetricFrame results across runs
despite identical configuration and data.

Three-layer diagnosis on current main:

1. ``fit()`` is fully deterministic when given a deterministic inner
   estimator. (No bug — see ``test_fit_is_deterministic_*``.)
2. ``predict(X, random_state=k)`` is deterministic. (Documented
   behavior works — see ``test_predict_with_random_state_*``.)
3. ``predict(X)`` *without* a random_state is non-deterministic when
   ``weights_`` is a real mixture, because it falls back to numpy's
   global random state. ``ExponentiatedGradient.__init__`` has no
   ``random_state`` parameter, breaking the sklearn convention users
   rely on. (See ``test_predict_without_seed_with_mixture_is_nondeterministic``
   and ``test_init_random_state_propagates_to_predict``.)

The proposed fix is to add ``random_state`` to
``ExponentiatedGradient.__init__`` and use it as the default in
``predict()`` when no per-call seed is supplied.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fairlearn.reductions import DemographicParity, ExponentiatedGradient


def _mixture_data(n=500, seed=7):
    """Synthetic data that produces a non-degenerate weights_ mixture."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    A = pd.Series(rng.integers(0, 3, size=n).astype(str), name="A")
    logits = 0.6 * X["x1"] - 0.4 * X["x2"] + 0.3 * X["x3"] + 0.7 * A.astype(int)
    y = (logits + rng.normal(scale=0.7, size=n) > 0).astype(int).values
    return X, y, A


def _fit_mixture(estimator, **eg_kwargs):
    X, y, A = _mixture_data()
    eg = ExponentiatedGradient(
        estimator=estimator,
        constraints=DemographicParity(),
        max_iter=50,
        eps=0.001,
        **eg_kwargs,
    )
    eg.fit(X, y, sensitive_features=A)
    return eg, X


def test_fit_is_deterministic_with_deterministic_inner_estimator_logreg():
    """Two fits on identical data must yield identical EG state."""
    eg1, _ = _fit_mixture(LogisticRegression(solver="liblinear", random_state=42))
    eg2, _ = _fit_mixture(LogisticRegression(solver="liblinear", random_state=42))

    assert eg1.best_iter_ == eg2.best_iter_
    assert eg1.last_iter_ == eg2.last_iter_
    pd.testing.assert_series_equal(eg1.weights_, eg2.weights_)
    pd.testing.assert_frame_equal(eg1.lambda_vecs_EG_, eg2.lambda_vecs_EG_)
    pd.testing.assert_frame_equal(eg1.lambda_vecs_LP_, eg2.lambda_vecs_LP_)


def test_fit_is_deterministic_with_deterministic_inner_estimator_tree():
    eg1, _ = _fit_mixture(DecisionTreeClassifier(random_state=42))
    eg2, _ = _fit_mixture(DecisionTreeClassifier(random_state=42))

    assert eg1.best_iter_ == eg2.best_iter_
    pd.testing.assert_series_equal(eg1.weights_, eg2.weights_)


def test_predict_with_random_state_is_deterministic():
    eg, X = _fit_mixture(LogisticRegression(solver="liblinear", random_state=42))
    p1 = eg.predict(X, random_state=123)
    p2 = eg.predict(X, random_state=123)
    np.testing.assert_array_equal(p1, p2)


def test_predict_without_seed_with_mixture_is_nondeterministic():
    """Documents the failure mode reported in #1261.

    With a real weights_ mixture, predict() without random_state uses
    numpy's global state and gives different output across calls.
    """
    eg, X = _fit_mixture(LogisticRegression(solver="liblinear", random_state=42))

    # Confirm we have a real mixture; otherwise the test is vacuous
    assert (eg.weights_ > 0).sum() > 1, (
        "Test setup did not produce a mixture; predict-randomization is "
        "unobservable when weights_ collapses to a single predictor."
    )
    probs = eg._pmf_predict(X)[:, 1]
    assert not set(np.unique(probs)).issubset({0.0, 1.0}), (
        "_pmf_predict produced only 0/1; predict-randomization is a no-op."
    )

    p1 = eg.predict(X)
    p2 = eg.predict(X)
    assert not np.array_equal(p1, p2), (
        "Expected predict() without seed to differ across calls due to "
        "global numpy random state. If this fails, the API may already "
        "be deterministic by accident."
    )


@pytest.mark.xfail(
    reason="#1261 fix: ExponentiatedGradient.__init__ should accept random_state "
    "and use it as the default for predict()",
    strict=True,
)
def test_init_random_state_propagates_to_predict():
    """Proposed fix: random_state on __init__ should make predict() deterministic.

    This test is expected to fail until the fix lands. When the fix
    is implemented, removing the xfail marker will turn this into an
    enforced regression test.
    """
    X, y, A = _mixture_data()
    eg = ExponentiatedGradient(
        estimator=LogisticRegression(solver="liblinear", random_state=42),
        constraints=DemographicParity(),
        max_iter=50,
        eps=0.001,
        random_state=42,  # not yet supported on main
    )
    eg.fit(X, y, sensitive_features=A)

    p1 = eg.predict(X)
    p2 = eg.predict(X)
    np.testing.assert_array_equal(p1, p2)


@pytest.mark.xfail(
    reason="#1261 fix: per-call random_state should still override __init__ random_state",
    strict=True,
)
def test_predict_per_call_random_state_overrides_init():
    X, y, A = _mixture_data()
    eg = ExponentiatedGradient(
        estimator=LogisticRegression(solver="liblinear", random_state=42),
        constraints=DemographicParity(),
        max_iter=50,
        eps=0.001,
        random_state=42,  # not yet supported on main
    )
    eg.fit(X, y, sensitive_features=A)

    p_init_default = eg.predict(X)  # uses init's random_state=42
    p_explicit = eg.predict(X, random_state=42)  # should match
    p_other = eg.predict(X, random_state=999)  # should differ

    np.testing.assert_array_equal(p_init_default, p_explicit)
    assert not np.array_equal(p_init_default, p_other)
