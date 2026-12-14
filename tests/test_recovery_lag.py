"""Recovery-lag modes: property M1 (monotonic proportional loading), non-negative dissipation (Proposition 4) and
agreement of the numpy linear modes with the torch Kelvin modes. No test data needed."""
import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from nsratchet import protocols as pc  # noqa: E402
from nsratchet.model import StressPaths, ve_modes, s_unit_matrix  # noqa: E402
from nsratchet.recovery_lag import tensor_modes, scalar_modes, lag_rate, lag_dissipation  # noqa: E402
from nsratchet.spectrum import load_spectrum, spectrum_modes  # noqa: E402

PARAMS = pathlib.Path(__file__).resolve().parent.parent/"params"
S = s_unit_matrix().numpy()
LAM = spectrum_modes(load_spectrum(PARAMS/"spectrum_four_doses.json"), "579 klx.s")[0]


def as6(s):
    s6 = np.zeros((len(s), 6)); s6[:, 2] = s
    return s6


class TestM1(unittest.TestCase):
    """Under proportional loading with non-decreasing stress magnitude z_k = y_k (Proposition 1, M1)."""

    def check(self, t, SG):
        Y = tensor_modes(t, SG, LAM, S, rho=1.0)
        for rho in (0.0, 0.15, 0.25):
            Z = tensor_modes(t, SG, LAM, S, rho=rho)
            self.assertLessEqual(float(np.abs(Z - Y).max()), 1e-13*max(1.0, float(np.abs(SG).max())))

    def test_creep(self):
        for stress in (0.5, 1.0, 2.0):
            t, s = pc.creep_history(stress)
            self.check(t, as6(s))

    def test_tension_ramp(self):
        t = np.linspace(0.0, 150.0, 301)
        s = 8.0*(1.0 - np.exp(-t/40.0))                     # non-decreasing, ever slower
        self.check(t, as6(s))

    def test_proportional_biaxial_ramp_and_hold(self):
        t = np.concatenate([np.linspace(0.0, 5.0, 21), 5.0 + np.geomspace(0.01, 1000.0, 60)])
        f = np.minimum(t/5.0, 1.0)*5.34
        SG = np.zeros((len(t), 6)); SG[:, 0] = f; SG[:, 1] = f
        self.check(t, SG)

    def test_unloading_differs(self):
        """Control: after unloading the recovery-lag modes recover more slowly (M2)."""
        t, s, _ = pc.ratchet_history(2.0, 2.0, 0.5, ncyc=3, t_rec=600.0)
        Y = scalar_modes(t, s, LAM, rho=1.0); Z = scalar_modes(t, s, LAM, rho=0.25)
        slow = 1.0/LAM > 100.0
        self.assertTrue(np.all(Z[-1, slow] >= Y[-1, slow]))
        self.assertGreater(float((Z[-1] - Y[-1]).max()), 1e-3)


class TestDissipation(unittest.TestCase):
    """The dissipation J <sigma - z, dz/dt>_S of every recovery-lag mode is non-negative along a random cyclic
    non-proportional history (Proposition 4), at every state and in the energy balance of the whole history."""

    def test_random_cyclic_history(self):
        rng = np.random.default_rng(1)
        nv = 40                                            # random vertices of a plane-stress cyclic path, MPa
        V = np.zeros((nv + 2, 6))
        V[1:-1, 0] = 2.7 + 2.5*np.sin(np.linspace(0, 8*np.pi, nv)) + 0.6*rng.standard_normal(nv)
        V[1:-1, 1] = 2.7 + 2.5*np.cos(np.linspace(0, 6*np.pi, nv)) + 0.6*rng.standard_normal(nv)
        V[1:-1, 5] = 0.5*rng.standard_normal(nv)
        tv = np.concatenate([[0.0], np.cumsum(rng.uniform(0.5, 4.0, nv + 1))])
        t = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(tv[:-1], tv[1:])]))
        SG = np.stack([np.interp(t, tv, V[:, c]) for c in range(6)], 1)
        J = np.ones(len(LAM))
        for rho in (0.0, 0.25, 1.0):
            Z = tensor_modes(t, SG, LAM, S, rho=rho, nsub=16)
            worst, gap = 0.0, 0.0
            for i in range(len(t)):
                direct, closed = lag_dissipation(Z[i], SG[i], LAM, rho, S, J)
                self.assertTrue(np.all(closed >= 0.0))
                scale = LAM*max(1.0, float(np.abs(SG[i]).max()))**2
                worst = min(worst, float((direct/scale).min()))
                gap = max(gap, float((np.abs(direct - closed)/scale).max()))
            self.assertGreaterEqual(worst, -1e-12)
            self.assertLessEqual(gap, 1e-12)
            # energy balance over the history: work J int sigma.S dz minus the stored energy J/2 z.S z at the end
            dz = np.diff(Z, axis=0); smid = 0.5*(SG[1:] + SG[:-1])
            work = np.einsum("nkc,cd,nd->k", dz, S, smid)
            stored = 0.5*np.einsum("kc,cd,kd->k", Z[-1], S, Z[-1])
            self.assertTrue(np.all(work - stored >= -1e-6*np.abs(work).max()))

    def test_rate_law_radial_split(self):
        """The rate of the law: loading (d_r >= 0) at lam, recovery at rho lam along the radial direction."""
        z = np.zeros((len(LAM), 6)); z[:, 2] = 1.0
        up = lag_rate(z, np.array([0, 0, 2.0, 0, 0, 0]), LAM, 0.25, S)
        down = lag_rate(z, np.zeros(6), LAM, 0.25, S)
        np.testing.assert_allclose(up[:, 2], LAM*1.0, rtol=1e-14)
        np.testing.assert_allclose(down[:, 2], -0.25*LAM*1.0, rtol=1e-14)


class TestLinearModes(unittest.TestCase):
    """rho = 1: the numpy integration of the modes equals the torch Kelvin modes (Eq. (4)) on a non-proportional path."""

    def test_rhombic(self):
        t, SG, _ = pc.biaxial_history("rhombic", ncyc=3, t_rec=60.0)
        Yn = tensor_modes(t, SG, LAM, S, rho=1.0)
        Yt = ve_modes(StressPaths([(t, SG)]), LAM)[0].numpy()
        self.assertLessEqual(float(np.abs(Yn - Yt).max()), 1e-12)


if __name__ == "__main__":
    unittest.main()
