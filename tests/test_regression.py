"""Regression: the 579 klx.s model under the uniaxial 2 +- 2 MPa ratchetting test against the stored reference
(tests/generate_reference.py). No test data needed."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import generate_reference as gr  # noqa: E402


class TestRegression(unittest.TestCase):
    def test_579_ratchet_2pm2(self):
        ref = np.load(gr.OUT)
        new = gr.simulate()
        np.testing.assert_array_equal(new["t"], ref["t"])
        np.testing.assert_array_equal(new["stress"], ref["stress"])
        for key in ("strain", "eps_vp", "p", "ratchet_per_cycle"):
            with self.subTest(key=key):
                np.testing.assert_allclose(new[key], ref[key], rtol=1e-9, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
