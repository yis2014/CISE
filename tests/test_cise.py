"""Unit and mathematical property verification tests for CISE."""
from __future__ import annotations

import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import NotFittedError

from cise import CISE, run_CISE


class CISETests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(10320)
        self.sources = [self.rng.normal(loc=k, size=(411 + k, 8)) for k in (0, 2)]

    def test_orthogonal_decomposition_and_initial_state_recovery(self) -> None:
        """Verify Proposition 1: L + S == ||z - s_hat D T W||^2 + eta ||alpha_hat||^2 and sum(beta) == 1."""
        detector = CISE().fit(self.sources)
        graph = detector.model.chart
        endpoints = np.arange(detector.window, 250, 3)
        info = detector.explain(self.sources[1], endpoints)

        # Affine weights sum strictly to 1
        assert_allclose(info["weights"].sum(axis=1), 1.0, atol=1e-11)

        # Rolled-out trajectory from estimated initial state maps strictly to subspace fit
        mapped = graph.metric(info["trajectory"] - graph.center)
        assert_allclose(mapped, info["fitted_metric"], atol=1e-9)

        # Exact orthogonal Pythagorean decomposition
        total_fit = np.sum((info["whitened"] - info["fitted_metric"]) ** 2, axis=1) + info["penalty"]
        assert_allclose(total_fit, info["law"] + info["state"], rtol=1e-10)

        # Orthogonal perturbations strictly affect only L or only S
        pert = self.rng.normal(size=info["observed"].shape)
        P = graph.proj @ graph.proj.T
        W_mat = graph.metric(np.eye(detector.model.width))
        W_inv = np.linalg.inv(W_mat)
        perp = (pert - pert @ P) @ W_inv
        par = (pert @ P) @ W_inv
        assert_allclose(graph.inverse(info["observed"] + perp)["state"], info["state"], atol=1e-8)
        assert_allclose(graph.inverse(info["observed"] + par)["law"], info["law"], atol=1e-8)

    def test_strict_online_causality(self) -> None:
        """Verify online detection (causal=True) never leaks future timestamps."""
        for d in (1, 8):
            detector = CISE().fit([x[:, :d] for x in self.sources])
            series = self.rng.normal(size=(520, d))
            base_online = detector.score(series, causal=True)

            mutated = series.copy()
            mutated[260:] += 100.0
            mutated_online = detector.score(mutated, causal=True)
            truncated_online = detector.score(series[:260], causal=True)

            assert_allclose(base_online[:260], mutated_online[:260], atol=1e-8)
            assert_allclose(base_online[:260], truncated_online, atol=1e-8)

    def test_univariate_and_multivariate_interfaces(self) -> None:
        x_uni = np.sin(np.arange(384) / 7.0)
        prefix = x_uni[:192]
        det = CISE().fit(prefix)
        expected_prefix = det.decision_function(prefix)
        assert_array_equal(det.decision_scores_, expected_prefix)

        scores = det.decision_function(x_uni)
        self.assertEqual(scores.shape, x_uni.shape)
        self.assertTrue(np.isfinite(scores).all())
        assert_array_equal(run_CISE(prefix, x_uni), scores)
        assert_array_equal(det.predict(x_uni), (scores > det.threshold_).astype(int))

        # Constant channel and constant matrix handling
        mixed = self.rng.standard_normal((384, 5))
        mixed[:, -1] = 1.0
        for arr in (mixed, np.ones((384, 2))):
            copy_arr = arr.copy()
            s = run_CISE(arr[:200], arr)
            self.assertEqual(s.shape, (len(arr),))
            self.assertTrue(np.isfinite(s).all())
            assert_array_equal(arr, copy_arr)

    def test_invalid_inputs(self) -> None:
        x = np.arange(160.0)
        with self.assertRaises(NotFittedError):
            CISE().decision_function(x)
        for bad in (x[:0], x[:99], x[:, None, None], np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                CISE().fit(bad)
        det = CISE().fit(x)
        for bad in (x[:0], np.column_stack([x, x]), np.full_like(x, np.inf)):
            with self.assertRaises(ValueError):
                det.decision_function(bad)


if __name__ == "__main__":
    unittest.main()
