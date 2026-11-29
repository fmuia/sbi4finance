import unittest

import numpy as np

from scripts import misspecification_study as study


class RescalingIdentityTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.spreads = rng.uniform(.05, 2., 12)
        mixing = rng.normal(size=(12, 12))
        self.raw = rng.normal(size=(500, 12)) @ mixing + 50.
        self.new = rng.normal(size=(20, 12)) @ mixing + 50.

    def test_diagonal_standardization_removes_the_rescaling(self):
        on = study.Preprocessor(True, "diag", self.spreads).fit(self.raw)
        off = study.Preprocessor(False, "diag", self.spreads).fit(self.raw)
        np.testing.assert_allclose(on(self.new), off(self.new), rtol=0, atol=1e-10)

    def test_zca_removes_the_rescaling_up_to_a_rotation(self):
        on = study.Preprocessor(True, "zca", self.spreads).fit(self.raw)
        off = study.Preprocessor(False, "zca", self.spreads).fit(self.raw)
        rotation = off.whitening.inverse_matrix @ np.diag(1 / self.spreads) @ on.whitening.whitening_matrix
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(12), rtol=0, atol=1e-8)
        np.testing.assert_allclose(on(self.new), off(self.new) @ rotation, rtol=0, atol=1e-8)
        self.assertGreater(np.abs(on(self.new) - off(self.new)).max(), 1e-3)


class NoisePriorTest(unittest.TestCase):
    def test_noise_multiplier_priors(self):
        u = np.array([0., .5, 1.])
        np.testing.assert_allclose(study.c_from_u(u, "narrow"), [.5, 1.25, 2.])
        np.testing.assert_allclose(study.c_from_u(u, "wide"), [.5, np.sqrt(.5 * 30.), 30.])


if __name__ == "__main__":
    unittest.main()
