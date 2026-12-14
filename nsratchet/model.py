"""
Stage 2 forward model: the stress-driven viscoelastic-viscoplastic theory of the paper (Sec. 3), differentiable in
PyTorch (float64, CPU).

For a prescribed stress history sigma(t) (Mandel 6-vectors; a uniaxial test is [0, 0, s, 0, 0, 0]) the strain is
    eps = eps_ve + eps_vp                                                                           (Eq. (2))
    eps_ve = c_g S_unit [ J0 sigma + sum_k J_k ((1 - phi_k) y_k + phi_k z_k) ]                       (Eq. (3))
  * y_k: linear Kelvin modes, dy_k/dt = lam_k (sigma - y_k) (Eq. (4)), integrated exactly for piecewise-linear stress
    (ve_modes); z_k: recovery-lag modes (recovery_lag.py). Both depend on the stress history only, so they are
    computed once per history and eps_ve is linear in the trainable coefficients (Sec. 6.2 (ii)).
  * eps_vp: J2 Perzyna flow (Eq. (14)), dp/dt = <(sigma_eq - Q(p))/K_eff>^m, with the bounded threshold softening
    Q(p) = max(Q0 - Qd (1 - exp(-b_d p)), 0) (Eq. (15)) and the modulated viscosity (Eqs. (16)-(17))
        K_eff = K_v M(r) / N_p(Z),   N_p = exp(sum_i v_i Z^q_i), q = (1, 2, 4);
        M(r) = exp(sum_i w_i (1 - r)^p_i), p = (1, 2, 4, 8), r = min(sigma_eq / max past sigma_eq, 1)
        (the stress-ratio factor of Table B.10; switched off in the 579 model).
    Z = A B is the state-based corner measure (Eq. (20)) of the fast stress memory a = s - s_f (Eq. (18), time t_f)
    and the slow memory m of the unit loading direction (Eq. (19), time t_s). Within a step the deviatoric stress is
    linear in time, a is advanced exactly (Eq. (47)), m by the exponential recursion over n_q sub-intervals, and the
    step uses the mean fluidity L = (1/m) ln[(1/dt) int exp(m sum_i v_i Z^q_i)] (Eq. (48); mid-point rule, n_q = 64).
    The implementation also carries a kinematic back stress (spectrum of static-recovery rates R_X with fixed
    constants C = 1 MPa, B = 1e4, beta = 0.05; saturation C/B = 1e-4 MPa, Appendix B).
    The plastic multiplier of each step solves the scalar flow equation (Eq. (55)) by a bracketed Newton iteration
    without a graph, followed by one Newton step with the graph (Eq. (56)): exact derivatives by the implicit-function
    theorem.
"""
import math

import numpy as np
import torch

R_X = np.logspace(-5, 1, 13)          # static-recovery rates of the back-stress spectrum (1/s)
MEM_P = (1.0, 2.0, 4.0, 8.0)          # exponents p_i of the stress-ratio factor M(r)
NP_P = (1.0, 2.0, 4.0)                # exponents q_i of N_p(Z) (Eq. (17))
DELTA = 1e-3                          # MPa: regularisation delta of the norms in the corner measure
EPS_M = 1e-3                          # regularisation eps_m of the norm of the slow memory
NQ = 64                               # mid-points per step of the step average (Eq. (48))
NU_POISSON = 0.31


# ----------------------------------------------------------------------------------------------- tensor helpers
def dev(v):
    m = v[..., :3].mean(-1, keepdim=True)
    return torch.cat([v[..., :3] - m, v[..., 3:]], -1)


def mises(v):
    return torch.sqrt(1.5*(v*v).sum(-1))


def s_unit_matrix(nu=NU_POISSON, dtype=torch.float64, device="cpu"):
    """Unit isotropic compliance S_unit of Eq. (1) in Mandel notation (E = 1)."""
    S = torch.zeros(6, 6, dtype=dtype, device=device)
    S[:3, :3] = -nu
    S[range(3), range(3)] = 1.0
    S[range(3, 6), range(3, 6)] = 1.0 + nu
    return S


def phi_e(lam, dt):
    """e = exp(-lam dt), phi = (1 - e)/(lam dt) with series near 0; lam (K,), dt (H,) -> (H, K)."""
    xl = lam[None, :]*dt[:, None]
    e = torch.exp(-xl)
    sm = xl < 1e-3
    xs = torch.where(sm, torch.ones_like(xl), xl)
    phi = torch.where(sm, 1 - xl/2 + xl*xl/6 - xl**3/24, -torch.expm1(-xl)/xs)
    return e, phi


# ----------------------------------------------------------------------------------------------- stress paths
class StressPaths:
    """A batch of prescribed stress histories, padded to a common length (stress held after the end, dt = 0)."""

    def __init__(self, histories, device="cpu", dtype=torch.float64):
        """histories: list of (t (n,), sigma (n, 6) or (n,) axial stress of a uniaxial test)."""
        H = len(histories); n = max(len(t) for t, _ in histories)
        DT = np.zeros((H, n - 1)); SG = np.zeros((H, n, 6)); self.lengths = []
        for h, (t, s) in enumerate(histories):
            s = np.asarray(s, float)
            if s.ndim == 1:
                s6 = np.zeros((len(t), 6)); s6[:, 2] = s; s = s6
            k = len(t); DT[h, :k - 1] = np.diff(t); SG[h, :k] = s; SG[h, k:] = s[-1]
            self.lengths.append(k)
        self.times = [np.asarray(t, float) for t, _ in histories]
        self.DT = torch.tensor(DT, dtype=dtype, device=device)
        self.SG = torch.tensor(SG, dtype=dtype, device=device)
        self.H, self.n = H, n
        self.device, self.dtype = device, dtype


def ve_modes(paths, lam):
    """Linear Kelvin modes y_k(t) (H, n, K, 6) under the prescribed stresses (Eq. (4), exact for piecewise-linear
    stress). Parameter-free: computed once per batch of paths."""
    lam = torch.as_tensor(lam, dtype=paths.dtype, device=paths.device)
    H, n = paths.H, paths.n; K = len(lam)
    Y = torch.zeros(H, n, K, 6, dtype=paths.dtype, device=paths.device)
    y = torch.zeros(H, K, 6, dtype=paths.dtype, device=paths.device)
    with torch.no_grad():
        for i in range(n - 1):
            e, phi = phi_e(lam, paths.DT[:, i])
            s1 = paths.SG[:, i + 1][:, None, :]; sn = paths.SG[:, i][:, None, :]
            y = e[..., None]*y + (1 - phi)[..., None]*s1 + (phi - e)[..., None]*sn
            Y[:, i + 1] = y
    return Y


def ve_strain(paths, Y, Jk, J0, nu=NU_POISSON):
    """Linear viscoelastic strain S_unit (J0 sigma + sum_k J_k y_k) (H, n, 6) with c_g = 1 and phi_k = 0."""
    dtype, device = paths.dtype, paths.device
    S = s_unit_matrix(nu, dtype, device)
    Jk = torch.as_tensor(Jk, dtype=dtype, device=device)[None, :].expand(1, -1)
    J0 = torch.full((1,), float(J0), dtype=dtype, device=device)
    stress_like = J0[:, None, None, None]*paths.SG[None] + torch.einsum("pk,hnkc->phnc", Jk, Y)
    return torch.einsum("ij,phnj->phni", S, stress_like)[0]


def backstress_weights(beta, r_x):
    """w_j proportional to r_j^(1 - beta), normalised; beta (P,) -> (P, J)."""
    lw = (1.0 - beta)[:, None]*torch.log(r_x)[None, :]
    return torch.softmax(lw, dim=1)


def corner_measure(s, a, b, delta=DELTA, delta_b=None):
    """Z = A B (Eq. (20)) and its factors for deviatoric Mandel vectors s, a, b (..., 6). delta_b: regularisation of
    |b| (default delta; eps_m when b is the unit-direction memory m)."""
    d2 = delta*delta
    db2 = d2 if delta_b is None else delta_b*delta_b
    P = (s*s).sum(-1); Qa = (a*a).sum(-1); Rb = (b*b).sum(-1)
    u = (s*a).sum(-1); w = (a*b).sum(-1)
    A = torch.clamp(P*Qa - u*u, min=0.0)/((P + d2)*(Qa + d2))
    B = 0.5*torch.clamp(torch.sqrt(Qa*Rb + 1e-60) - w, min=0.0)/torch.sqrt((Qa + d2)*(Rb + db2))
    return A*B, A, B


# ----------------------------------------------------------------------------------------------- the model
class ViscoplasticModel:
    """Viscoplastic strain of the theory under prescribed stress, with the state-based corner measure and the step
    average of the fluidity. Parameters are passed per call as a dict of tensors with one value per history
    ((H,) or (H, k)): Q, Kv, m, Qd, bd, C, B, beta (H,); Mw (H, 4); Nw (H, 3); tn = t_s, tf = t_f (H,)."""

    def __init__(self, nu=NU_POISSON, device="cpu", dtype=torch.float64, nq=NQ, delta=DELTA, eps_m=EPS_M):
        self.dtype, self.device = dtype, device
        self.nu = float(nu)
        self.S = s_unit_matrix(nu, dtype, device)
        self.r_x = torch.as_tensor(R_X, dtype=dtype, device=device)
        self.mem_p = torch.as_tensor(MEM_P, dtype=dtype, device=device)
        self.np_p = torch.as_tensor(NP_P, dtype=dtype, device=device)
        self.nq, self.delta, self.eps_m = int(nq), float(delta), float(eps_m)
        self.xq = ((torch.arange(self.nq, dtype=dtype, device=device) + 0.5)/self.nq)
        j = torch.arange(self.nq + 1, device=device)[:, None]; i = torch.arange(self.nq, device=device)[None, :]
        self.expo = torch.clamp(j - 1 - i, min=0).to(dtype)                # (nq+1, nq): powers of rho in M_j
        self.low = (i < j).to(dtype)
        self.jj = torch.arange(self.nq + 1, dtype=dtype, device=device)

    # ---- implicit viscoplastic return, vectorised over rows (Eq. (55))
    def _residual(self, d, s, Xt, W, Q, Kv, m, C, B, dt):
        th = 1.0/(1.0 + W*B*d)
        eta = s - th[:, None]*Xt
        sb = mises(eta)
        rate = torch.clamp(d/dt, min=0.0)
        R = sb - th*W*C*d - Q - Kv*rate**(1.0/m)
        N = 1.5*eta/torch.clamp(sb, min=1e-300)[:, None]
        dR = W*th**2*(B*(N*Xt).sum(-1) - C) - (Kv/(m*dt))*torch.clamp(rate, min=1e-300)**(1.0/m - 1.0)
        return R, dR, th, N, sb

    def _solve(self, s, Xt, W, Q, Kv, m, C, B, dt, f0, tol=1e-13, maxit=60):
        """Root of the flow equation by bracketed Newton iteration, outside the graph."""
        with torch.no_grad():
            lo = torch.zeros_like(f0)
            hi = dt*(f0/Kv)**m + f0/torch.clamp(W*C, min=1e-300)
            for _ in range(200):
                Rh = self._residual(hi, s, Xt, W, Q, Kv, m, C, B, dt)[0]
                bad = Rh > 0
                if not bool(bad.any()):
                    break
                hi = torch.where(bad, 2*hi, hi)
            d = torch.minimum(dt*(f0/Kv)**m, 0.5*hi)
            for it in range(maxit):
                R, dR = self._residual(d, s, Xt, W, Q, Kv, m, C, B, dt)[:2]
                lo = torch.where(R > 0, d, lo); hi = torch.where(R > 0, hi, d)
                dn = d - R/dR
                d = torch.where((dn > lo) & (dn < hi), dn, 0.5*(lo + hi))
                if it % 4 == 3 and bool((R.abs() <= tol*(Q + Kv*(d/dt)**(1.0/m))).all()):
                    break
        return d

    # ---- step average of the corner modulation (Eqs. (18)-(20), (47)-(48))
    def step_average(self, s_n, ds, a_n, m_n, dt, tf, ts, Nw, m):
        """L of one step (K_eff = K_v exp(-L)/M), the memories a, m at its end and Z at the mid-points (R, nq).
        a(tau) is exact for a stress linear in the step; m is advanced through the nq sub-intervals with the
        regularised direction a^ = a/sqrt(|a|^2 + delta^2) held at its mid-point value and the exact exponential,
            M_{j+1} = r M_j + (1 - r) a^_j,  r = exp(-h/t_s),  h = dt/nq,  M_0 = m_n,  m_{n+1} = M_nq,
        m at the mid-point of sub-interval q: exp(-h/(2 t_s)) M_q + (1 - exp(-h/(2 t_s))) a^_q (one matrix product)."""
        x = self.xq; nq = self.nq
        xf = (dt/tf)[:, None]*x[None, :]
        ef = torch.exp(-xf); cf = -torch.expm1(-xf)*(tf/dt)[:, None]
        sq = s_n[:, None, :] + x[None, :, None]*ds[:, None, :]
        aq = ef[..., None]*a_n[:, None, :] + cf[..., None]*ds[:, None, :]
        ah = aq/torch.sqrt((aq*aq).sum(-1, keepdim=True) + self.delta**2)
        hs = (dt/ts)/nq                                                     # (R,)
        W = (-torch.expm1(-hs))[:, None, None]*torch.exp(-self.expo[None]*hs[:, None, None])*self.low[None]
        M = torch.exp(-self.jj[None, :]*hs[:, None])[..., None]*m_n[:, None, :] + torch.einsum("rji,ric->rjc", W, ah)
        rh = torch.exp(-0.5*hs)[:, None, None]
        mq = rh*M[:, :nq] + (1.0 - rh)*ah
        Z = corner_measure(sq, aq, mq, self.delta, self.eps_m)[0]
        aN = torch.clamp((Z[..., None]**self.np_p*Nw[:, None, :]).sum(-1), max=50.0)
        L = (torch.logsumexp(m[:, None]*aN, dim=1) - math.log(nq))/m
        a1 = torch.exp(-dt/tf)[:, None]*a_n + (-torch.expm1(-dt/tf)*tf/dt)[:, None]*ds
        return L, a1, M[:, nq], Z

    def vp_strain(self, paths, p, record=True):
        """Sequential viscoplastic integration of all histories. p: one value per history (see the class).
        Returns eps_vp (H, n, 6) and the accumulated viscoplastic strain p (H, n)."""
        H, n = paths.H, paths.n
        R = H
        dt_ = self.dtype; dev_ = self.device
        Q0, Kv0, m, C, B0 = p["Q"], p["Kv"], p["m"], p["C"], p["B"]
        Qd = p["Qd"] if "Qd" in p else torch.zeros(R, dtype=dt_, device=dev_)
        bd = p["bd"] if "bd" in p else torch.ones(R, dtype=dt_, device=dev_)
        w = backstress_weights(p["beta"], self.r_x)
        Mw = p["Mw"] if "Mw" in p else None
        Nw = p["Nw"] if "Nw" in p else None
        SG = paths.SG.repeat_interleave(1, 0)
        DT = paths.DT.repeat_interleave(1, 0)
        SD = dev(SG)
        if Nw is not None:
            ts, tf = p["tn"], p["tf"]
            # Rows whose deviatoric stress stays on one line through the origin (uniaxial tests, the proportional
            # biaxial path): a is parallel to s, A = 0 and Z = 0 at every instant (Proposition 2, Z2), so the step
            # average is L = 0 and is not computed for them.
            with torch.no_grad():
                n2 = (SD*SD).sum(-1)
                n2max, iref = n2.max(1)
                sref = SD[torch.arange(R, device=dev_), iref]
                cross = n2*n2max[:, None] - (SD*sref[:, None, :]).sum(-1)**2
                nonprop = (cross > 1e-10*n2max[:, None]**2).any(1)
                kx = torch.nonzero(nonprop).squeeze(1)
            am = torch.zeros(len(kx), 6, dtype=dt_, device=dev_)           # fast memory a = s - s_f (rows kx only)
            bm = torch.zeros(len(kx), 6, dtype=dt_, device=dev_)           # slow memory m          (rows kx only)
            tsx, tfx, Nwx, mx = ts[kx], tf[kx], Nw[kx], m[kx]
        X = torch.zeros(R, len(self.r_x), 6, dtype=dt_, device=dev_)
        evp = torch.zeros(R, 6, dtype=dt_, device=dev_)
        pacc = torch.zeros(R, dtype=dt_, device=dev_)
        smax = torch.zeros(R, dtype=dt_, device=dev_)
        out_e = [evp] if record else None
        out_p = [pacc] if record else None
        for i in range(n - 1):
            dt = DT[:, i]
            act = dt > 0
            dts = torch.where(act, dt, torch.ones_like(dt))
            Q = torch.clamp(Q0 - Qd*(-torch.expm1(-bd*pacc)), min=0.0)
            rdt = self.r_x[None, :]*dts[:, None]
            ex = torch.exp(-rdt)
            phx = torch.where(rdt > 1e-3, -torch.expm1(-rdt)/torch.clamp(rdt, min=1e-300), 1 - rdt/2 + rdt**2/6)
            Xd = X*ex[..., None]
            Xt = Xd.sum(1)
            Wx = (phx*w).sum(1)
            s = SD[:, i + 1]
            sm = mises(s)
            Kv = Kv0
            if Mw is not None:
                r = torch.where(smax > 0, torch.clamp(sm/torch.clamp(smax, min=1e-300), max=1.0), torch.ones_like(sm))
                Kv = Kv*torch.exp(torch.clamp((((1.0 - r)[:, None])**self.mem_p[None, :]*Mw).sum(1), max=50.0))
            if Nw is not None and len(kx):
                L, a1, b1, _ = self.step_average(SD[kx, i], s[kx] - SD[kx, i], am, bm, dts[kx], tfx, tsx, Nwx, mx)
                Kv = Kv*torch.exp(-torch.zeros_like(sm).index_put((kx,), L))
                am = torch.where(act[kx][:, None], a1, am); bm = torch.where(act[kx][:, None], b1, bm)
            f0 = mises(s - Xt) - Q
            pl = (f0 > 0) & act
            d = torch.zeros_like(f0)
            if bool(pl.any()):
                k = torch.nonzero(pl).squeeze(1)
                args = (s[k], Xt[k], Wx[k], Q[k], Kv[k], m[k], C[k], B0[k], dts[k])
                dk = self._solve(*args, f0[k])
                R_, dR_ = self._residual(dk, *args)[:2]                 # one Newton step with the graph (Eq. (56))
                dk = dk - R_/dR_
                d = d.index_put((k,), dk)
            th = 1.0/(1.0 + Wx*B0*d)
            eta = s - th[:, None]*Xt
            sb = mises(eta)
            N = torch.where((d > 0)[:, None], 1.5*eta/torch.clamp(sb, min=1e-300)[:, None], torch.zeros_like(eta))
            Xn1 = th[:, None]*(Xt + (2.0/3.0)*(Wx*C*d)[:, None]*N)
            Xn = Xd + (phx*w)[..., None]*(((2.0/3.0)*C*d)[:, None]*N - (B0*d)[:, None]*Xn1)[:, None, :]
            X = torch.where(act[:, None, None], Xn, X)
            evp = evp + d[:, None]*N
            pacc = pacc + d
            smax = torch.maximum(smax, sm)
            if record:
                out_e.append(evp); out_p.append(pacc)
        E = torch.stack(out_e, 1).reshape(H, 1, n, 6).transpose(0, 1)[0]
        Pp = torch.stack(out_p, 1).reshape(H, 1, n).transpose(0, 1)[0]
        return E, Pp
