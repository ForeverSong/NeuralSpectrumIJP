"""
Public API: load a calibrated model and compute the strain response to any prescribed stress history.

    from nsratchet import CalibratedModel
    model = CalibratedModel.load("model_579")                 # a model card of params/ (or a path to one)
    t, s, _ = nsratchet.protocols.ratchet_history(2.0, 2.0, 0.5)
    out = model.simulate(t, s, dose="579 klx.s")                # uniaxial: axial stress s(t) in MPa
    out["strain"]                                               # (n, 6) Mandel strain (dimensionless)

The stress history is piecewise linear between the given times (MPa, s). It may be uniaxial (an array (n,) of the
axial stress, component 3) or general (an array (n, 6) of Mandel components [s11, s22, s33, sqrt2 s23, sqrt2 s13,
sqrt2 s12]). The dose is a label ("193 klx.s", "386 klx.s", "579 klx.s", "965 klx.s") or a crosslink density in
mol/m^3: the spectrum network, the modulus law and the dose laws are evaluated at it (paper Sec. 3.6). The 579 model
was calibrated at 579 klx.s only; the four-dose and hold-out models carry the dose laws.

series selects the series factor c_g of Eq. (3): "reference" (c_g = 1: creep, multi-level and tension specimens),
"ratchet" (c_g = c_R: uniaxial ratchetting specimens) or "biaxial" (c_g = c_B: biaxial specimens). The factor c_C of
the creep residuals belongs to the calibration objective and is not applied.
"""
import json
import pathlib

import numpy as np
import torch

from . import calibration as cb
from .model import StressPaths, ve_modes, ve_strain, s_unit_matrix, ViscoplasticModel
from .spectrum import load_spectrum, spectrum_modes

PARAMS_DIR = pathlib.Path(__file__).resolve().parent.parent/"params"
MODELS = {"four_dose_model": "four_dose_model.json", "model_579": "model_579.json",
          "holdout_386_model": "holdout_386_model.json"}


def model_card_path(name):
    """Path of a model card: a name of MODELS or a path to a JSON file."""
    if name in MODELS:
        return PARAMS_DIR/MODELS[name]
    p = pathlib.Path(name)
    return p if p.suffix == ".json" else PARAMS_DIR/f"{name}.json"


def load_model_card(name):
    """The model card (dict) with the parameter vector and the settings of a calibrated model; the spectrum file
    is resolved relative to the card."""
    p = model_card_path(name)
    card = json.loads(p.read_text(encoding="utf-8"))
    card["spectrum_path"] = str((p.parent/card["spectrum"]).resolve())
    card["card_path"] = str(p.resolve())
    return card


def ratchet_per_cycle(t, eps, cycle_ends):
    """Ratchetting strain (eps_max + eps_valley)/2 of each cycle (the observation of the uniaxial tests)."""
    out = []
    for a_, b_ in zip(cycle_ends[:-1], cycle_ends[1:]):
        w = (t >= a_ - 1e-9) & (t <= b_ + 1e-9)
        out.append(0.5*(eps[w].max() + eps[int(np.argmin(np.abs(t - b_)))]))
    return np.array(out)


def biaxial_per_cycle(t, eps, windows, proportional=False):
    """Biaxial ratchetting strain of each cycle: (max + min)/2 in the cycle window; proportional path: the peak and
    the valley that ends the cycle."""
    if proportional:
        ends = np.array([w[0] for w in windows] + [windows[-1][1]])
        return ratchet_per_cycle(t, eps, ends)
    out = []
    for a_, b_ in windows:
        w = (t >= a_ - 1e-9) & (t <= b_ + 1e-9)
        out.append(0.5*(eps[w].max() + eps[w].min()))
    return np.array(out)


class CalibratedModel:
    """A calibrated model: parameter vector theta (27,), spectrum network theta (36,), recovery-rate factor rho."""

    def __init__(self, theta, spectrum, rho, ablate=(), nsub=16, nq=64, name=""):
        self.theta = cb.apply_settings(torch.as_tensor(np.asarray(theta, float), dtype=torch.float64), ablate=ablate)
        self.spectrum = np.asarray(spectrum, float)
        self.rho, self.nsub, self.nq, self.name = float(rho), int(nsub), int(nq), name
        self.vp = ViscoplasticModel(nq=nq)
        self.S = s_unit_matrix().numpy()

    @classmethod
    def load(cls, name="model_579"):
        """Load a model card of params/ ("four_dose_model", "model_579", "holdout_386_model") or a card file."""
        card = load_model_card(name)
        return cls(card["theta"], load_spectrum(card["spectrum_path"]), card["rho"], ablate=card.get("ablate", ()),
                   nsub=card.get("nsub", 16), nq=card.get("nq", 64), name=card.get("name", str(name)))

    def parameters(self, dose="579 klx.s"):
        """Physical parameters at a dose (dict of floats and lists) and the lagging shares phi_k of the 27 modes."""
        x = torch.tensor([cb.eta(dose)], dtype=torch.float64)
        ph = cb.physical(self.theta, x)
        lam, Jk, J0 = spectrum_modes(self.spectrum, dose)
        out = {k: (v[0].tolist() if v.dim() > 1 else float(v if v.dim() == 0 else v[0])) for k, v in ph.items()}
        out.update(rho=self.rho, tau_k=(1.0/lam).tolist(), J_k=Jk.tolist(), J0=float(J0),
                   phi_k=cb.phi_modes(ph, torch.tensor(1.0/lam, dtype=torch.float64), x[0]).tolist())
        return out

    def simulate_many(self, histories, dose="579 klx.s", series="reference"):
        """Strain response of several stress histories [(t, sigma), ...] at one dose, integrated as one batch.
        Returns a list of dicts with arrays strain, eps_ve, eps_vp (n, 6; dimensionless) and p (n,)."""
        lam, Jk, J0 = spectrum_modes(self.spectrum, dose)
        paths = StressPaths(histories)
        Y = ve_modes(paths, lam)
        E_ve = ve_strain(paths, Y, Jk, J0)
        H, n = paths.H, paths.n
        D = np.zeros((H, n, len(lam), 6))
        for h in range(H):
            t = paths.times[h]; k = len(t)
            d, _ = cb.lag_increment(t, paths.SG[h, :k].numpy(), lam, Jk, self.rho, self.nsub, self.S)
            D[h, :k] = d; D[h, k:] = d[-1]
        x = torch.full((H,), cb.eta(dose), dtype=torch.float64)
        with torch.no_grad():
            ph = cb.physical(self.theta, x)
            Evp, Pp = self.vp.vp_strain(paths, cb.vp_params(ph, H))
            phi = cb.phi_modes(ph, torch.tensor(1.0/lam, dtype=torch.float64), x[0])
            Eve = E_ve + torch.einsum("hnkc,k->hnc", torch.tensor(D, dtype=torch.float64), phi)
            cg = {"reference": torch.ones_like(ph["cR"]), "ratchet": ph["cR"], "biaxial": ph["cB"]}[series]
            Eve = cg*Eve
        out = []
        for h, k in enumerate(paths.lengths):
            ve, vp = Eve[h, :k].numpy(), Evp[h, :k].numpy()
            out.append(dict(t=paths.times[h], strain=ve + vp, eps_ve=ve, eps_vp=vp, p=Pp[h, :k].numpy()))
        return out

    def simulate(self, t, sigma, dose="579 klx.s", series="reference"):
        """Strain response to one stress history (see the module docstring)."""
        return self.simulate_many([(np.asarray(t, float), np.asarray(sigma, float))], dose, series)[0]
