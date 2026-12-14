"""Exact gradients through the time integration (paper Sec. 6.2): automatic differentiation against central finite
differences in the unconstrained parameters, on a small synthetic problem (two short histories, a synthetic target),
at a point away from the optimum. No test data needed."""
import json
import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from nsratchet import calibration as cb, protocols as pc  # noqa: E402
from nsratchet.model import StressPaths, ve_modes, ve_strain, ViscoplasticModel  # noqa: E402
from nsratchet.spectrum import load_spectrum, spectrum_modes  # noqa: E402

PARAMS = pathlib.Path(__file__).resolve().parent.parent/"params"
DOSE = "386 klx.s"                       # eta != 0: the dose slopes b of Eq. (22) enter
# entries checked: ln Q0 (a, b), ln K_v, ln(m - 1), logit Qd/Q0, ln w_1, ln c_R, ln c_B, ln v_1, ln t_s,
# logit phi_inf, ln tau_c, ln gamma
ENTRIES = (0, 1, 2, 4, 6, 10, 14, 15, 17, 20, 22, 23, 24)


class SmallProblem:
    def __init__(self, rho=0.25):
        torch.set_num_threads(1)
        lam, Jk, J0 = spectrum_modes(load_spectrum(PARAMS/"spectrum_four_doses.json"), DOSE)
        t1, s1, _ = pc.ratchet_history(2.0, 2.0, 0.5, ncyc=4, t_rec=60.0)
        t2, S2, _ = pc.biaxial_history("rhombic", ncyc=2, t_rec=30.0, dt=0.5)
        hists = [(t1, s1), (t2, S2)]
        self.paths = StressPaths(hists)
        self.E_ve = ve_strain(self.paths, ve_modes(self.paths, lam), Jk, J0)
        D = np.zeros((2, self.paths.n, len(lam), 6))
        for h, (t, s) in enumerate(hists):
            SG = self.paths.SG[h, :len(t)].numpy()
            d, _ = cb.lag_increment(t, SG, lam, Jk, rho)
            D[h, :len(t)] = d; D[h, len(t):] = d[-1]
        self.D = torch.tensor(D)
        self.tau = torch.tensor(1.0/lam)
        self.model = ViscoplasticModel()
        self.x = torch.full((2,), cb.eta(DOSE), dtype=torch.float64)
        self.group = torch.tensor([0, 2])                  # ratchetting specimen (c_R), biaxial specimen (c_B)

    def loss(self, th):
        ph = cb.physical(th, self.x)
        Evp, _ = self.model.vp_strain(self.paths, cb.vp_params(ph, 2))
        fac = torch.stack([ph["cR"], torch.ones_like(ph["cR"]), ph["cB"]])
        Eve = self.E_ve + torch.einsum("hnkc,k->hnc", self.D, cb.phi_modes(ph, self.tau, self.x[0]))
        E = 100*(fac[self.group][:, None, None]*Eve + Evp)
        # synthetic target: 0.6 % axial strain everywhere (away from any optimum)
        return ((E[0, :, 2] - 0.6)**2).mean() + ((0.5*(E[1, :, 0] + E[1, :, 1]) - 0.6)**2).mean()


def gradient_table():
    """(name, autograd, central difference h = 1e-4, central difference h = 1e-5) of the checked entries."""
    card = json.loads((PARAMS/"four_dose_model.json").read_text(encoding="utf-8"))
    th0 = torch.tensor(card["theta"], dtype=torch.float64)
    th0[0] -= 0.25                                         # lower threshold, larger corner sensitivity and a
    th0[17] += 0.3                                         # stronger stress-ratio factor: away from the optimum
    th0[10] = float(np.log(0.5))
    pr = SmallProblem()
    th = th0.clone().requires_grad_(True)
    L = pr.loss(th); L.backward()
    g = th.grad.detach().numpy()
    rows = []
    with torch.no_grad():
        for i in ENTRIES:
            fd = []
            for h in (1e-4, 1e-5):
                tp, tm = th0.clone(), th0.clone(); tp[i] += h; tm[i] -= h
                fd.append(float((pr.loss(tp) - pr.loss(tm))/(2*h)))
            rows.append((cb.PARAM_NAMES[i], float(g[i]), *fd))
    return rows


class TestGradient(unittest.TestCase):
    def test_autograd_against_central_differences(self):
        """Pass: for one of the two steps |FD - AD| <= 1e-3 |AD| + 1e-6 max|AD|. Between neighbouring parameter
        values the loss (about 0.28) jumps by up to about 1e-9, presumably through the stopping test of the iteration
        for the plastic multiplier (tested every fourth iteration for the whole batch); this limits the agreement of
        the differences, not of the exact gradient, to about 1e-4 at these steps."""
        rows = gradient_table()
        scale = max(abs(r[1]) for r in rows)
        sys.stderr.write("\n  entry               autograd           FD h=1e-4          FD h=1e-5          best rel. diff\n")
        for name, ga, f4, f5 in rows:
            err = min(abs(ga - f4), abs(ga - f5))
            sys.stderr.write(f"  {name:18s} {ga: .10e} {f4: .10e} {f5: .10e} {err/max(abs(ga), 1e-300):.1e}\n")
            with self.subTest(entry=name):
                self.assertLessEqual(err, 1e-3*abs(ga) + 1e-6*scale)


if __name__ == "__main__":
    unittest.main()
