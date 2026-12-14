"""
Stage 1: the dose-conditioned, non-negative neural retardation spectrum (paper Sec. 3.2, Eqs. (5)-(8); Sec. 6.1).

Creep compliance at the crosslink density nu (mol/m^3), for the creep test at 1 MPa reached in 0.6 s:
    J(t; nu) = J0(nu) r(t) + int H(u; nu) R(u, t) du,      u = ln(lambda),
    r: unit stress ramp of 0.6 s;  R: response of a unit Kelvin mode with rate lambda to that ramp;
    J0(nu) = 1/E_e(nu), the published modulus law E_e = 420 + 3.2 exp(nu/1200) MPa (Wang et al. 2026, Eq. (41));
    H(u; nu) = J_ve(nu) Phi_alpha(nu)(u + ln tau_b) exp[Pi(u) g(u_hat, nu_hat; w)]                       (Eq. (6))
        Phi_alpha: Cole-Cole density; tau_b = 2e4 s (published characteristic time, not refitted);
        backbone (Eq. (7)): 1/J_ve = exp(b0) + exp(b1) zeta,  alpha = sigmoid(b2 + b3 zeta),  zeta = exp(nu/1200)/100;
        g: one hidden layer of 8 tanh units of (u_hat, nu_hat), linear output (Eq. (8));
        Pi(u): window of the rates resolved by the 20-1800 s creep window.
H > 0 for every value of the 36 parameters (4 backbone + 32 network), so every spectrum is admissible.

Fit (Sec. 6.1): weighted least squares (sigma = 0.02 % strain) on the 1 MPa creep curves sampled at 60 log-spaced
times in 20-1800 s, solved by L-BFGS-B. The backbone is fitted first; if it fails the discrepancy test
chi2/n <= 1 + 2 sqrt(2/n), the network is switched on with the largest weight decay of a 13-value scan
(1e3 ... 1e-3, four random starts each) that passes it.

Discretisation for the stage-2 model (Sec. 3.2): H is sampled on 81 nodes u_j = -16, -15.75, ..., 4 with
J_j = H(u_j) du, du = 0.25, and consecutive triples are merged into K = 27 Kelvin modes,
J_k = sum_{j in T_k} J_j,  ln lambda_k = sum_{j in T_k} J_j ln lambda_j / J_k   (spectrum_modes).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# crosslink densities of the four exposure doses (mol/m^3; Wang et al. 2026, Table 1)
NU = {"193 klx.s": 3856.28, "386 klx.s": 5310.03, "579 klx.s": 5932.34, "965 klx.s": 6467.93}
TAU, TRP, SIG = 2e4, 0.6, 0.02          # backbone time tau_b (s), creep ramp time (s), reading uncertainty (% strain)
U = np.arange(-16.0, 4.0 + 1e-9, 0.25); DU = 0.25
T = np.geomspace(20, 1800, 60)          # sampling times of the creep curves (s)
U_WIN = (np.log(1/1800.0), np.log(1/20.0))
UMID, UHALF = 0.5*(U_WIN[0] + U_WIN[1]), 0.5*(U_WIN[1] - U_WIN[0])
M_HID = 8


def nu_hat(nu):
    """Normalised crosslink density of the network input (Eq. (8))."""
    return (nu - 5400.0)/1100.0


def published_dose_laws(nu):
    """Dose laws of the source model (Wang et al. 2026, Eqs. (41)-(43)): E_e, E_ve (MPa) and alpha."""
    e = np.exp(nu/1200.0)
    return 420 + 3.2*e, 9 + 0.134*e, 0.48 + 4.72e-4*(1 - e)


def cole_cole(u, a):
    """Cole-Cole density Phi_alpha(xi) of Eq. (6)."""
    return np.sin(a*np.pi)/(2*np.pi*(np.cosh(a*u) + np.cos(a*np.pi)))


def ramp_response(lam, t, trp):
    """Response at times t of unit Kelvin modes with rates lam to a unit stress reached linearly in trp seconds."""
    lam = np.asarray(lam)[None, :]; t = np.asarray(t)[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        r_on = (t - (1 - np.exp(-lam*t))/lam)/trp
        r_off = 1 - (np.exp(-lam*np.maximum(t - trp, 0)) - np.exp(-lam*t))/(lam*trp)
    return np.where(t <= trp, r_on, r_off)


def window(u, s=0.6):
    """Window Pi(u) of the rates resolved by the creep window (Sec. 3.2)."""
    return 0.5*(np.tanh((u - U_WIN[0])/s) - np.tanh((u - U_WIN[1])/s))


RA = ramp_response(np.exp(U), T, TRP)*DU
R0 = np.minimum(T/TRP, 1.0)


class ConditionedSpectrum:
    """Backbone (4 parameters) and network (4*M_HID parameters) in one vector theta:
    theta[0:4] = (b0, b1, b2, b3) of the backbone (Eq. (7)); theta[4:] reshaped (4, M_HID) holds the rows
    (weights of u_hat, weights of nu_hat, biases, output weights) of the network (Eq. (8))."""
    n_bb = 4

    def __init__(self, n_hid=M_HID):
        self.m = n_hid

    def bb_params(self, bb, nu):
        """ln J_ve and alpha of the backbone at nu."""
        z = np.exp(nu/1200.0)/100.0
        return -np.log(np.exp(bb[0]) + np.exp(bb[1])*z), 1/(1 + np.exp(-(bb[2] + bb[3]*z)))

    def split(self, th):
        bb = th[:4]
        if len(th) == 4:
            return bb, None
        p = th[4:].reshape(4, self.m)
        return bb, p                      # rows: w_u, w_x, bias, out

    def H(self, th, nu, u=U):
        """Spectral density H(u; nu) >= 0 (Eq. (6))."""
        bb, p = self.split(th)
        x = nu_hat(nu)
        lA, a = self.bb_params(bb, nu)
        H = np.exp(lA)*cole_cole(u + np.log(TAU), a)
        if p is not None:
            un = (u - UMID)/UHALF
            g = np.tanh(np.outer(un, p[0]) + x*p[1][None, :] + p[2][None, :]) @ p[3]
            H = H*np.exp(window(u)*g)
        return H

    def creep(self, th, nu, t=None):
        """Creep strain (%) at 1 MPa (default: at the 60 sampling times T)."""
        if t is None:
            return 100*(R0/published_dose_laws(nu)[0] + RA @ self.H(th, nu))
        return 100*(np.minimum(t/TRP, 1)/published_dose_laws(nu)[0] + ramp_response(np.exp(U), t, TRP)*DU @ self.H(th, nu))

    def loss(self, th, data, doses, wd):
        L = 0.0
        for s in doses:
            L += np.sum(((self.creep(th, NU[s]) - data[s])/SIG)**2)
        if len(th) > 4:
            L += wd*np.sum(th[4:]**2)
        return L

    def chi2n(self, th, data, doses):
        return np.mean(np.concatenate([((self.creep(th, NU[s]) - data[s])/SIG)**2 for s in doses]))


def backbone_start():
    """The published laws as start: E_ve = 9 + 13.4 zeta, logit alpha ~ linear in zeta."""
    return np.array([np.log(9.0), np.log(13.4), np.log(0.48/0.52), -0.2])


def fit(data, doses, wds=np.logspace(3, -3, 13), n_rest=4, seed=0):
    """Stage-1 fit with the discrepancy principle: backbone alone, else backbone + network with the largest weight
    decay that passes chi2/n <= 1 + 2 sqrt(2/n). data: dose label -> creep strain (%) at the times T (load_creep).
    Returns dict(th, network, wd, chi2n, chi2n_backbone, tol, log, model)."""
    model = ConditionedSpectrum()
    n = 60*len(doses); tol = 1 + 2*np.sqrt(2/n)
    bb = minimize(model.loss, backbone_start(), args=(data, doses, 0.0), method="L-BFGS-B").x
    c_bb = model.chi2n(bb, data, doses)
    log = [dict(stage="backbone", wd=np.inf, chi2n=c_bb)]
    if c_bb <= tol:
        return dict(th=bb, network=False, wd=np.inf, chi2n=c_bb, chi2n_backbone=c_bb, tol=tol, log=log, model=model)
    rng = np.random.default_rng(seed)
    best_pass, th = None, None
    for wd in wds:
        best = None
        for _ in range(n_rest):
            th0 = np.concatenate([bb, 0.1*rng.standard_normal(4*model.m)])
            r = minimize(model.loss, th0, args=(data, doses, wd), method="L-BFGS-B", options=dict(maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
        th = best.x; c = model.chi2n(th, data, doses)
        log.append(dict(stage="network", wd=wd, chi2n=c))
        if c <= tol:
            best_pass = (th, wd, c)
            break
    th, wd, c = best_pass if best_pass is not None else (th, wds[-1], c)
    return dict(th=th, network=True, wd=wd, chi2n=c, chi2n_backbone=c_bb, tol=tol, log=log, model=model)


def load_creep(creep_traces_csv):
    """The 1 MPa creep curve of each dose (rows figure == "Fig5a", series == "<dose> klx.s" of creep_traces.csv),
    interpolated at the 60 sampling times T. Returns dict dose label -> strain (%)."""
    tr = pd.read_csv(creep_traces_csv)
    out = {}
    for s in NU:
        g = tr[(tr.figure == "Fig5a") & (tr.series == s)].sort_values("x")
        out[s] = np.interp(T, g.x, g.y)
    return out


def rms_error(th, data, dose):
    """RMS creep error (% strain) of the spectrum theta at one dose."""
    pred = ConditionedSpectrum().creep(th, NU[dose])
    return float(np.sqrt(np.mean((pred - data[dose])**2)))


# ---------------------------------------------------------------------------------------------- files and modes
def load_spectrum(path):
    """Network parameters theta (36,) of a spectrum file (JSON with key "theta")."""
    return np.array(json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["theta"])


def save_spectrum(path, f, train, note=""):
    """Write the result of fit() as a spectrum file."""
    rec = dict(theta=np.asarray(f["th"]).tolist(), wd=float(f["wd"]), chi2n=float(f["chi2n"]),
               chi2n_backbone=float(f["chi2n_backbone"]), backbone="published form (Eq. (7))", train=list(train),
               network=bool(f["network"]), note=note)
    pathlib.Path(path).write_text(json.dumps(rec, indent=1), encoding="utf-8")


def crosslink_density(dose):
    """Crosslink density of a dose label ("579 klx.s") or a number (mol/m^3) passed through."""
    return NU[dose] if isinstance(dose, str) else float(dose)


def spectrum_modes(th, dose, du_merge=3, j0_scale=1.0):
    """The K = 27 Kelvin modes of the spectrum theta at a dose (label or crosslink density): rates lambda_k (1/s),
    compliances J_k (1/MPa) and the instantaneous compliance J0 = j0_scale/E_e (1/MPa)."""
    nu = crosslink_density(dose)
    Jk = ConditionedSpectrum().H(th, nu, U)*DU
    lam = np.exp(U)
    nb = len(lam)//du_merge
    Jb = Jk[:nb*du_merge].reshape(nb, du_merge).sum(1)
    lb = np.exp((np.log(lam[:nb*du_merge]).reshape(nb, du_merge)*Jk[:nb*du_merge].reshape(nb, du_merge)).sum(1)/Jb)
    J0 = 1.0/published_dose_laws(nu)[0]
    if j0_scale != 1.0:
        J0 = J0*j0_scale
    return np.append(lb, lam[nb*du_merge:]), np.append(Jb, Jk[nb*du_merge:]), J0
