"""
Stage 2: parameterisation, dose conditioning, joint training problem and L-BFGS training (paper Sec. 3.6, Sec. 6).

Parameter vector theta (27 entries, unconstrained; physical() maps it to the model parameters):
     0,  1   ln Q0                 = a + b eta        (dose law, Eq. (22); eta of Eq. (21))
     2,  3   ln K_v                = a + b eta
     4,  5   ln(m - 1)             = a + b eta
     6,  7   logit(Q_d/Q0)         = a + b eta
     8,  9   logit(b_d/b_max)      = a + b eta,  b_max = 1e4
    10-13    ln w_1..w_4           weights of the stress-ratio factor M(r) (Table B.10; ln 1e-8 when switched off)
    14       ln c_R                series factor of the uniaxial ratchetting specimens (Sec. 3.1)
    15       ln c_B                series factor of the biaxial specimens
    16       ln c_C                factor on the creep residuals (Sec. 6.1)
    17-19    ln v_1..v_3           weights of N_p(Z) (Eq. (17))
    20       ln t_s                slow memory time (Eq. (19))
    21       ln t_f                fast memory time (Eq. (18)), held at ln 0.02
    22       logit phi_inf         recovery-lag share (Eq. (12))
    23       ln tau_c              cut-off time (Eq. (12))
    24       ln gamma              exponent of the transition (Eq. (12)), kept in [0.3, 8]
    25, 26   phi_dose, tau_dose    dose slopes of logit phi_inf and ln tau_c, held at 0 (shared by the doses)
The recovery-rate factor rho is fixed within a run (Sec. 6.2; selected by a profile over complete calibrations).

The joint problem integrates all load histories of the doses built as one batch, each with its dose-dependent
parameters; the training objective is chi2/n = mean squared normalised residual (Eq. (54)) of the standard tests of
the training doses (the further tests of 386 klx.s, EXTRA_386, are never trained on).
"""
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from . import data as dt
from . import protocols as pc
from .model import StressPaths, ve_modes, ve_strain, s_unit_matrix, ViscoplasticModel, NQ, DELTA
from .recovery_lag import tensor_modes
from .spectrum import NU, spectrum_modes, crosslink_density

DOSES = ("193 klx.s", "386 klx.s", "579 klx.s", "965 klx.s")
# tests of 386 klx.s beyond the standard set of every dose: never trained on (loading-condition prediction)
EXTRA_386 = ("Fig9 3+-1 MPa", "Fig9 3+-2 MPa", "Fig9 3+-3 MPa", "Fig9 4+-2 MPa", "creep 0.5 MPa", "creep 1.5 MPa",
             "creep 2.0 MPa")
CORE = ("Q", "Kv", "m", "Qd_frac", "bd")                    # dose-conditioned (Eq. (22))
NREF, NSPAN = NU["579 klx.s"], NU["965 klx.s"] - NU["193 klx.s"]
BD_MAX = 1e4
N_THETA = 27
SLOPE, PHI_DOSE, TAU_DOSE = 24, 25, 26
PARAM_NAMES = ("lnQ0_a", "lnQ0_b", "lnKv_a", "lnKv_b", "ln(m-1)_a", "ln(m-1)_b", "logit(Qd/Q0)_a", "logit(Qd/Q0)_b",
               "logit(bd/bmax)_a", "logit(bd/bmax)_b", "ln_w1", "ln_w2", "ln_w3", "ln_w4", "ln_cR", "ln_cB", "ln_cC",
               "ln_v1", "ln_v2", "ln_v3", "ln_ts", "ln_tf", "logit_phi_inf", "ln_tau_c", "ln_gamma", "phi_dose",
               "tau_dose")
FIXABLE = {"phi_inf": 22, "tau_c": 23, "slope": SLOPE, "ts": 20}
SLOPE_BOUNDS = (0.3, 8.0)


def eta(dose):
    """Dose coordinate eta = (nu - nu_579)/(nu_965 - nu_193) of Eq. (21) (dose label or crosslink density)."""
    return (crosslink_density(dose) - NREF)/NSPAN


# ---------------------------------------------------------------------------------------------- parameters
def physical(th, x):
    """Per-history physical parameters; x (H,) dose coordinate eta of each history."""
    a, b = th[0:10:2], th[1:10:2]
    core = a[None, :] + b[None, :]*x[:, None]                 # (H, 5)
    Q = torch.exp(core[:, 0])
    sh = th[10:21]
    ph = dict(Q=Q, Kv=torch.exp(core[:, 1]), m=1.0 + torch.exp(core[:, 2]), Qd=Q*torch.sigmoid(core[:, 3]),
              bd=BD_MAX*torch.sigmoid(core[:, 4]),
              Mw=torch.exp(sh[0:4])[None, :].expand(len(x), -1),
              cR=torch.exp(sh[4]), cB=torch.exp(sh[5]), c=torch.exp(sh[6]),
              Nw=torch.exp(sh[7:10])[None, :].expand(len(x), -1), tn=torch.exp(sh[10]).expand(len(x)))
    ph["tf"] = torch.exp(th[21]).expand(len(x))
    ph["phi_inf"] = torch.sigmoid(th[22]); ph["tau_c"] = torch.exp(th[23]); ph["slope"] = torch.exp(th[24])
    ph["phi_logit"] = th[22]; ph["phi_dose"] = th[25]; ph["tau_dose"] = th[26]
    return ph


def phi_modes(ph, tau, x=0.0):
    """Lagging shares phi_k of the modes (Eq. (12)) at the dose coordinate x (x = 0: 579 klx.s)."""
    return torch.sigmoid(ph["phi_logit"] + ph["phi_dose"]*x)/(1.0 + (ph["tau_c"]*torch.exp(ph["tau_dose"]*x)/tau)**ph["slope"])


def vp_params(ph, H, device="cpu"):
    """Arguments of ViscoplasticModel.vp_strain from physical(); back-stress constants C = 1 MPa, B = 1e4,
    beta = 0.05 (Appendix B)."""
    one = lambda v: torch.full((H,), v, dtype=torch.float64, device=device)
    return dict(Q=ph["Q"], Kv=ph["Kv"], m=ph["m"], Qd=ph["Qd"], bd=ph["bd"], Mw=ph["Mw"], Nw=ph["Nw"], tn=ph["tn"],
                tf=ph["tf"], C=one(1.0), B=one(1e4), beta=one(0.05))


def lag_increment(t, SG, lam, Jk, rho, nsub=16, S=None):
    """sum-ready increment of the recovery-lag modes over the linear ones, ((z_k - y_k) S_unit) J_k (n, K, 6), and
    the linear modes y_k (n, K, 6) of one history (numpy). The viscoelastic strain is
    eps_ve = c_g [S_unit (J0 sigma + sum_k J_k y_k) + sum_k phi_k ((z_k - y_k) S_unit) J_k] (Eq. (3))."""
    S = s_unit_matrix().numpy() if S is None else S
    Y = tensor_modes(t, SG, lam, S, rho=1.0)
    if rho == 1.0:
        return np.zeros_like(Y), Y
    Z = tensor_modes(t, SG, lam, S, rho=rho, nsub=nsub)
    return ((Z - Y) @ S)*Jk[None, :, None], Y


def theta_from_file(path, phi0=(0.9, 350.0, 4.0)):
    """theta (27,) from a parameter file (JSON with key "theta" of 22 or 25 to 27 entries). 22 entries: a parameter
    vector without recovery lag, extended with logit phi_inf, ln tau_c, ln gamma of phi0. Missing dose slopes: 0."""
    th = torch.tensor(json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["theta"], dtype=torch.float64)
    if len(th) == 22:
        th = torch.cat([th, torch.tensor([float(np.log(phi0[0]/(1.0 - phi0[0]))), float(np.log(phi0[1])), float(np.log(phi0[2]))],
                                         dtype=torch.float64)])
    if 25 <= len(th) < N_THETA:
        th = torch.cat([th, torch.zeros(N_THETA - len(th), dtype=torch.float64)])
    assert len(th) == N_THETA, "the parameter file must have 22 or 25 to 27 entries"
    return th


def apply_settings(th, ablate=(), fixtn=None):
    """Values held by the settings of a run: t_s fixed (profile), ablations (paper Sec. 7, ablation table):
    "nomem" (M = 1), "nosoft" (Q_d = 0), "nonp" (N_p = 1)."""
    th = th.clone()
    if fixtn is not None:
        th[20] = float(np.log(fixtn))
    if "nomem" in ablate:
        th[10:14] = float(np.log(1e-8))
    if "nosoft" in ablate:
        th[6] = float(np.log(1e-9)); th[7] = 0.0
    if "nonp" in ablate:
        th[17:20] = float(np.log(1e-8))
    return th


def training_mask(rho, fix=(), ablate=(), fixtn=None):
    """1 for trained entries, 0 for held ones (t_f, dose slopes of the recovery lag, ablated or fixed entries)."""
    mask = torch.ones(N_THETA, dtype=torch.float64)
    mask[21] = 0.0                                            # ln t_f: regularisation parameter, held
    for name in fix:
        mask[FIXABLE[name]] = 0.0
    if fixtn is not None:
        mask[20] = 0.0
    if "nomem" in ablate:
        mask[10:14] = 0.0
    if "nosoft" in ablate:
        mask[6:10] = 0.0
    if "nonp" in ablate:
        mask[17:21] = 0.0
    mask[PHI_DOSE] = 0.0; mask[TAU_DOSE] = 0.0
    if rho == 1.0:
        mask[22:] = 0.0
    return mask


# ---------------------------------------------------------------------------------------------- the joint problem
class JointProblem:
    """All tests of the doses built, as one batch of stress histories.
    data_dir: folder with the test data (data/README.md); doses: dose labels to build; spectrum: network parameters
    theta (36,) of stage 1; rho: recovery-rate factor; nsub: sub-steps of the recovery-lag modes on non-proportional
    paths; np_train: biaxial paths of 579 klx.s used for training; j0_scale_386: factor on J0 of 386 klx.s
    (sensitivity of the hold-out prediction)."""

    def __init__(self, data_dir, doses, spectrum, rho, nsub=16, device="cpu", nq=NQ, delta=DELTA,
                 np_train=pc.BIAXIAL_PATHS, j0_scale_386=1.0, nu=0.31):
        self.dev = device
        self.rho, self.nsub = rho, nsub
        self.spectrum = np.asarray(spectrum, float)
        modes = lambda dose: spectrum_modes(self.spectrum, dose, j0_scale=j0_scale_386 if dose == "386 klx.s" else 1.0)
        self.blocks = []
        allh, offs = [], 0
        for dose in doses:
            hists, uni, bi = dt.build_dose(data_dir, dose, full386=dose == "386 klx.s", np_train=np_train)
            lam, Jk, J0 = modes(dose)
            pth = StressPaths(hists, device=device)
            Y = ve_modes(pth, lam)
            E_ve = ve_strain(pth, Y, Jk, J0, nu)                    # (H_d, n_d, 6), unit series factors
            nu_ = len(uni.cases)
            group = [0 if c["kind"] == "ratchet" else 1 for c in uni.cases] + [2]*len(bi)
            self.blocks.append(dict(dose=dose, hists=hists, uni=uni, bi=bi, n_uni=nu_, off=offs, H=len(hists),
                                    E_ve=E_ve, group=torch.tensor(group, device=device), paths=pth,
                                    obs_u=dt.Observations(uni, pth, device),
                                    x=(NU[dose] - NREF)/NSPAN))
            allh += hists; offs += len(hists)
        self.paths = StressPaths(allh, device=device)
        self.model = ViscoplasticModel(nu=nu, device=device, nq=nq, delta=delta)
        self.x = torch.tensor(np.concatenate([[b["x"]]*b["H"] for b in self.blocks]), dtype=torch.float64, device=device)
        for b in self.blocks:
            b["obs_b"] = dt.BiaxialObservations(b["bi"], b["n_uni"], device)
        # recovery-lag modes: computed once per history (they depend on the stress history, lam_k and rho only)
        S = s_unit_matrix(nu).numpy()
        self.check = 0.0
        for b in self.blocks:
            lam, Jk, J0 = modes(b["dose"])
            H, nd = b["H"], b["E_ve"].shape[1]
            D = np.zeros((H, nd, len(lam), 6))
            Eve = b["E_ve"].cpu().numpy()
            for h in range(H):
                t = np.asarray(b["paths"].times[h]); n = len(t)
                SG = b["paths"].SG[h, :n].cpu().numpy()
                d, Y = lag_increment(t, SG, lam, Jk, rho, nsub, S)
                # the numpy linear modes reproduce the torch ones (check printed by the scripts)
                self.check = max(self.check, float(np.abs((J0*SG + np.einsum("nkc,k->nc", Y, Jk)) @ S - Eve[h, :n]).max()))
                if rho != 1.0:
                    D[h, :n] = d; D[h, n:] = d[-1]
            b["D"] = torch.tensor(D, dtype=torch.float64, device=device)
            b["tau"] = torch.tensor(1.0/lam, dtype=torch.float64, device=device)

    def strains(self, th):
        """Strain (%) of every history, one array (H_d, n_d, 6) per dose block, and the physical parameters."""
        ph = physical(th, self.x)
        p = vp_params(ph, self.paths.H, self.dev)
        Evp, _ = self.model.vp_strain(self.paths, p)
        out = []
        fac = torch.stack([ph["cR"], torch.ones_like(ph["cR"]), ph["cB"]])
        for b in self.blocks:
            n_d = b["E_ve"].shape[1]
            Eve = b["E_ve"] + torch.einsum("hnkc,k->hnc", b["D"], phi_modes(ph, b["tau"], self.x[b["off"]]))
            Eb = fac[b["group"]][:, None, None]*Eve + Evp[b["off"]:b["off"] + b["H"], :n_d]
            out.append(100*Eb)
        return out, ph

    def residuals(self, th, train_doses, train_only=True):
        """Training residual vector (standard tests of the training doses, biaxial paths trained) and every test's
        residuals in parts (key "<dose> | <test>"), with the strains and physical parameters."""
        E, ph = self.strains(th)
        rs, parts = [], {}
        for b, Eb in zip(self.blocks, E):
            _, pu = b["obs_u"].residuals(Eb[:b["n_uni"], :, 2], ph["c"])
            _, pb = b["obs_b"].residuals(Eb, False)
            for k, v in pu.items():
                parts[f"{b['dose']} | {k}"] = v
                if b["dose"] in train_doses and k not in EXTRA_386:
                    rs.append(v)
            for it in b["obs_b"].items:
                k = f"biaxial {it['path']}"
                parts[f"{b['dose']} | {k}"] = pb[k]
                if b["dose"] in train_doses and it["train"]:
                    rs.append(pb[k])
        return torch.cat(rs), parts, E, ph


# ---------------------------------------------------------------------------------------------- outputs
def per_test_errors(J, E, ph):
    """RMS model-minus-data error (% strain) and relative error of every uniaxial test and biaxial path."""
    rows = []
    for b, Eb in zip(J.blocks, E):
        _, pu = b["obs_u"].residuals(Eb[:b["n_uni"], :, 2], ph["c"])
        for e, c in zip(b["obs_u"].cases, b["uni"].cases):
            r = pu[e["name"]].detach().cpu().numpy()
            sig = np.full(len(r), e["sig"])
            if e["kind"] == "multilevel":
                sig[len(e["y"]):] = e["sig_tip"]
            err = r*sig
            y = np.concatenate([c["d"]["eps_r"], c["d"]["eps_rec"]]) if c["kind"] == "ratchet" else \
                (np.concatenate([c["y"], b["uni"].tips]) if c["kind"] == "multilevel" else c["y"])
            rows.append(dict(dose=b["dose"], test=e["name"], rms_pct=float(np.sqrt(np.mean(err**2))),
                             rel=float(np.sqrt(np.mean(err**2))/np.mean(np.abs(y)))))
        _, pb = b["obs_b"].residuals(Eb, False)
        for k, v in pb.items():
            err = v.detach().cpu().numpy()*pc.SIG_BI
            rows.append(dict(dose=b["dose"], test=k, rms_pct=float(np.sqrt(np.mean(err**2))), rel=np.nan))
    return pd.DataFrame(rows)


def every(v, k):
    """Every k-th element of v and always its last (a strided curve must reach the end of the test)."""
    v = np.asarray(v)
    return v[np.unique(np.r_[np.arange(0, len(v), k), len(v) - 1])] if len(v) else v


def curves(J, E, ph_c=None):
    """Model and data curves: biaxial (x + y)/2 per cycle and recovery in x and y; uniaxial ratchetting per cycle
    and recovery; creep (times the creep factor ph_c); tension; multi-level holds and loop tips."""
    rows = []
    for b, Eb in zip(J.blocks, E):
        for it, bb in zip(b["obs_b"].items, b["bi"]):
            pm = 0.5*(b["obs_b"].per_cycle(it, Eb[it["h"], :, 0]) + b["obs_b"].per_cycle(it, Eb[it["h"], :, 1]))
            (Nx, yx), (Ny, yy) = bb["rx"], bb["ry"]
            Nc = np.intersect1d(Nx, Ny); ym = 0.5*(np.interp(Nc, Nx, yx) + np.interp(Nc, Ny, yy))
            for k, v in enumerate(pm.detach().cpu().numpy(), start=1):
                rows.append(dict(dose=b["dose"], test=f"biaxial {bb['path']}", kind="model", x=k, y=float(v)))
            rows += [dict(dose=b["dose"], test=f"biaxial {bb['path']}", kind="data", x=int(k), y=float(v)) for k, v in zip(Nc, ym)]
            t = bb["t"]; T0 = bb["P"]["T0"]; rec = t >= T0 - 1e-9          # recovery after the cycles, x and y
            for comp, key in ((0, "gx"), (1, "gy")):
                lab = "xy"[comp]
                ev = Eb[it["h"], :len(t), comp].detach().cpu().numpy()
                rows += [dict(dose=b["dose"], test=f"biaxial {bb['path']}", kind=f"model_recovery_{lab}", x=float(a - T0),
                              y=float(z)) for a, z in zip(every(t[rec], 8), every(ev[rec], 8))]
                rows += [dict(dose=b["dose"], test=f"biaxial {bb['path']}", kind=f"data_recovery_{lab}", x=float(a),
                              y=float(z)) for a, z in zip(*bb[key])]
        for h, c in enumerate(b["uni"].cases):
            t = b["hists"][h][0]; e = Eb[h, :len(t), 2].detach().cpu().numpy()
            if c["kind"] == "ratchet":
                P = c["P"]; ends = P["cycle_ends"]
                for k, (a, z) in enumerate(zip(ends[:-1], ends[1:]), start=1):
                    w = (t >= a - 1e-9) & (t <= z + 1e-9)
                    rows.append(dict(dose=b["dose"], test=c["name"], kind="model", x=k,
                                     y=float(0.5*(e[w].max() + e[int(np.argmin(np.abs(t - z)))]))))
                rows += [dict(dose=b["dose"], test=c["name"], kind="data", x=float(a), y=float(z))
                         for a, z in zip(c["d"]["N"], c["d"]["eps_r"])]
                rec = t >= P["T0"] - 1e-9                      # recovery after the cycles (time from unloading)
                rows += [dict(dose=b["dose"], test=c["name"], kind="model_recovery", x=float(a - P["T0"]), y=float(z))
                         for a, z in zip(every(t[rec], 4), every(e[rec], 4))]
                rows += [dict(dose=b["dose"], test=c["name"], kind="data_recovery", x=float(a), y=float(z))
                         for a, z in zip(c["d"]["t"], c["d"]["eps_rec"])]
            elif c["kind"] == "creep":
                cc = float(ph_c) if ph_c is not None else 1.0
                rows += [dict(dose=b["dose"], test=c["name"], kind="model", x=float(a), y=float(cc*z))
                         for a, z in zip(pc.CREEP_T, np.interp(pc.CREEP_T, t, e))]
                rows += [dict(dose=b["dose"], test=c["name"], kind="data", x=float(a), y=float(z)) for a, z in zip(pc.CREEP_T, c["y"])]
            elif c["kind"] == "tension":
                s = b["hists"][h][1]
                rows += [dict(dose=b["dose"], test=c["name"], kind="model", x=float(a), y=float(z)) for a, z in zip(every(e, 3), every(s, 3))]
                rows += [dict(dose=b["dose"], test=c["name"], kind="data", x=float(a), y=float(z))
                         for a, z in zip(c["y"], np.interp(c["t_abs"], t, s))]
            elif c["kind"] == "multilevel":
                rows += [dict(dose=b["dose"], test=c["name"], kind="model", x=float(a), y=float(z)) for a, z in zip(every(t, 4), every(e, 4))]
                rows += [dict(dose=b["dose"], test=c["name"], kind="data", x=float(a), y=float(z)) for a, z in zip(c["t_abs"], c["y"])]
                for k, (a, z) in enumerate(b["uni"].windows, start=1):
                    w = (t >= a - 1e-9) & (t <= z + 1e-9)
                    rows.append(dict(dose=b["dose"], test="loop tips", kind="model", x=k, y=float(e[w].max())))
                    rows.append(dict(dose=b["dose"], test="loop tips", kind="data", x=k, y=float(b["uni"].tips[k - 1])))
    return pd.DataFrame(rows)


def biaxial_summary(cv, dose="579 klx.s"):
    """Ratchetting strain (x + y)/2 of cycle 49 (model; data where read at N = 49), the path effect relative to the
    proportional path and the residual strain after 3600 s of recovery."""
    out = {}
    for path in pc.BIAXIAL_PATHS:
        g = cv[(cv.dose == dose) & (cv.test == f"biaxial {path}")]
        if not len(g):
            continue
        mo = g[(g.kind == "model") & (g.x == 49)].y
        da = g[(g.kind == "data") & (g.x == 49)].y
        rm = g[g.kind == "model_recovery_x"]; ry = g[g.kind == "model_recovery_y"]
        res = 0.5*(float(rm.sort_values("x").y.iloc[-1]) + float(ry.sort_values("x").y.iloc[-1])) if len(rm) else None
        out[path] = dict(model_N49=float(mo.iloc[0]) if len(mo) else None, data_N49=float(da.iloc[0]) if len(da) else None,
                         model_residual_3600=res)
    if "proportional" in out:
        for path, v in out.items():
            if path != "proportional":
                v["path_effect_model"] = v["model_N49"]/out["proportional"]["model_N49"] - 1
                if v["data_N49"] and out["proportional"]["data_N49"]:
                    v["path_effect_data"] = v["data_N49"]/out["proportional"]["data_N49"] - 1
    return out


def chi2_by_dose(parts, build):
    """chi2/n of the standard and of the further tests of every dose built (the circular path excluded from the
    standard set, as in the paper's tables)."""
    by_dose = {}
    for dose in build:
        for grp, sel in (("standard", lambda k: k.split(" | ")[1] not in EXTRA_386 and "circular" not in k),
                         ("extra", lambda k: k.split(" | ")[1] in EXTRA_386)):
            v = [x for k, x in parts.items() if k.startswith(dose) and sel(k)]
            if v:
                v = torch.cat(v); by_dose[f"{dose} {grp}"] = dict(chi2n=float((v**2).mean()), n=len(v))
    return by_dose


def evaluate(J, th, train, build, curves_out=True):
    """Every test at theta: training chi2/n, chi2/n per dose and per test, dose-conditioned and shared parameters,
    lagging shares, biaxial summary at 579 klx.s. Returns (result dict, curves DataFrame, per-test DataFrame)."""
    with torch.no_grad():
        r, parts, E, ph = J.residuals(th, train, train_only=False)
    chi2 = {k: float((v**2).mean()) for k, v in parts.items()}
    th_ = th.detach()
    dose_params = {}
    for dose in DOSES:
        x = (NU[dose] - NREF)/NSPAN
        pp = physical(th_, torch.tensor([x], dtype=torch.float64))
        dose_params[dose] = {k: float(pp[k][0]) for k in ("Q", "Kv", "m", "Qd", "bd")}
    shared = {k: (pp[k][0].tolist() if pp[k].dim() > 1 else float(pp[k] if pp[k].dim() == 0 else pp[k][0]))
              for k in ("Mw", "Nw", "tn", "tf", "cR", "cB", "c", "phi_inf", "tau_c", "slope", "phi_dose", "tau_dose")}
    tau = J.blocks[0]["tau"]
    cv = curves(J, E, ph["c"]) if curves_out or "579 klx.s" in build else None
    res = dict(n_train=len(r), chi2n_train=float((r**2).mean()), chi2n_by_dose=chi2_by_dose(parts, build),
               chi2_parts=chi2, dose_params=dose_params, shared=shared, tau_s=tau.tolist(),
               phi_k=phi_modes(pp, tau).tolist(),
               biaxial_579=biaxial_summary(cv) if "579 klx.s" in build else {},
               linear_mode_check_pct=100*J.check)
    return res, cv, per_test_errors(J, E, ph)


# ---------------------------------------------------------------------------------------------- training
def train(J, th, train_doses, mask, out_dir, tag, maxiter=40, restarts=3, log=print):
    """L-BFGS with strong Wolfe line search (memory 20), up to `restarts` chained runs, each restarted from the best
    point so far with the curvature memory discarded; the chain stops when a run improves chi2/n by less than 0.1 %.
    The exponent gamma (entry 24) is kept in [0.3, 8]: when a run leaves this interval, gamma is held at the bound
    and the other parameters are optimised again from the projected point (Sec. 6.2). The best point is written to
    <out_dir>/<tag>_params_running.json at every improvement. Returns (theta, number of evaluations, best chi2/n,
    gamma held at a bound)."""
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mask = mask.clone()
    th = th.clone().requires_grad_(True)
    hist, best = [], [float("inf")]
    run_file = out_dir/f"{tag}_params_running.json"
    lo = torch.tensor([np.log(SLOPE_BOUNDS[0]), np.log(SLOPE_BOUNDS[1])])

    def closure():
        opt.zero_grad()
        r_, _, _, _ = J.residuals(th, train_doses)
        L = (r_**2).mean()
        L.backward()
        th.grad.mul_(mask)
        hist.append(float(L))
        if float(L) < best[0]:
            best[0] = float(L)
            json.dump(dict(theta=th.detach().tolist(), chi2n=float(L), n_evals=len(hist), train=list(train_doses),
                           rho=J.rho), open(run_file, "w"))
        if len(hist) % 5 == 0:
            log(f"  eval {len(hist)}: chi2/n {float(L):.3f} ({time.time() - t0:.0f} s)")
        return L
    prev = float("inf")
    k, runs_left, slope_held = 0, (max(1, restarts) if maxiter > 0 else 0), False
    while runs_left > 0:
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=maxiter, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-6)
        opt.step(closure)
        k += 1; runs_left -= 1
        with torch.no_grad():
            th.copy_(torch.tensor(json.load(open(run_file))["theta"], dtype=torch.float64))
            raw = float(th[SLOPE])
            th[SLOPE] = torch.clamp(th[SLOPE], lo[0], lo[1])
        log(f"[{tag}] L-BFGS run {k}: best chi2/n {best[0]:.4f} after {len(hist)} evaluations")
        if mask[SLOPE] != 0 and abs(raw - float(th[SLOPE])) > 1e-12:
            # gamma left its bounds in this run: held at the bound from here on, the other parameters optimised
            # again from the projected point; the best value so far belongs to a point outside the bounds
            mask[SLOPE] = 0.0; slope_held = True
            best[0] = float("inf"); prev = float("inf"); runs_left = max(runs_left, 2)
            log(f"[{tag}] gamma {np.exp(raw):.2f} outside its bounds: held at {float(torch.exp(th[SLOPE])):.2f}")
            continue
        if prev - best[0] < 1e-3*best[0]:
            break
        prev = best[0]
    return th.detach(), len(hist), best[0], slope_held
