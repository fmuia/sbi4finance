import unittest

import numpy as np

from scripts import misspecification_discrepancy as study


class DiscrepancyCovarianceTest(unittest.TestCase):
    def test_grid_factors_reproduce_the_kernel(self):
        factors = study.GridFactors()
        index, omega = 200, .3
        ell = study.ELL_GRID[index]
        combined = (omega * factors.shared[index] @ factors.shared[index].T
                    + (1 - omega) * factors.maturity[index] @ factors.maturity[index].T)
        expected = study.kernel(ell, omega) + study.JITTER * np.eye(63)
        np.testing.assert_allclose(combined, expected, rtol=0, atol=1e-10)

    def test_draws_have_the_model_covariance(self):
        factors = study.GridFactors()
        rng = np.random.default_rng(0)
        n = 20000
        u = np.column_stack([np.full(n, .5), np.full(n, .4), np.full(n, .7)])
        log_a, log_ell, omega, delta = factors.draw(u, rng.standard_normal((n, 63)), rng.standard_normal((n, 63)))
        s = study.design()["vega_per_bp"]
        expected = np.exp(log_a[0]) ** 2 * np.outer(s, s) * study.kernel(np.exp(log_ell[0]), omega[0])
        scale = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        np.testing.assert_allclose(np.cov(delta, rowvar=False) / scale, expected / scale, rtol=0, atol=.05)


if __name__ == "__main__":
    unittest.main()
