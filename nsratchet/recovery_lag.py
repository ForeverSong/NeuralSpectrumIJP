"""
Recovery-lag modes of the retardation spectrum (paper Sec. 3.3, Eqs. (10)-(13), Propositions 1 and 4).

Law of the modal variable z (stress-like Mandel 6-vector) of a mode with rate lam under the prescribed stress sigma:
        d = sigma - z,     n = z/|z|_S,     d_r = <d, n>_S,     d_t = d - d_r n,
        dz/dt = lam [ w(d_r) d_r n + d_t ],        w = 1 if d_r >= 0 (the mode is loaded),
                                                    w = rho if d_r < 0 (the mode recovers),
with the energy inner product <a, b>_S = a . S_unit b (S_unit: unit isotropic compliance, Eq. (1)), and the linear
law at z = 0. rho = 1 is the linear Kelvin mode, rho = 0 a mode that never recovers. Its dissipation is
J lam [ w d_r^2 + |d_t|_S^2 ] >= 0 for every rho >= 0 (Proposition 4, Eq. (26)).

Uniaxial or proportional histories: the law is scalar, dz/dt = lam' (s - z) with lam' = lam for s > z and rho*lam for
s < z (Eq. (11)); it is integrated exactly for piecewise-linear stress (D = s - z obeys D' = r - lam' D with constant
r in a step, so D changes sign at most once, at a time known in closed form). Non-proportional histories: each step
is cut into nsub sub-steps; in a sub-step the direction n is held, the radial coordinate is integrated exactly and
the tangential part with the linear exponential formula. This is exact for proportional histories for any nsub, and
for rho = 1 it is the linear mode for any history.

Under prescribed stress z_k depends on the stress history, lam_k and rho only, so the recovery-lag modes of a
calibration are computed once per history (Sec. 6.2 (ii)).

Functions: scalar_step, scalar_modes (uniaxial), tensor_modes (general), is_proportional; lag_rate and
lag_dissipation evaluate the right-hand side of Eq. (10) and the dissipation of Eq. (26) at a state.
"""
import numpy as np


def _adv(D0, r, l, tau):
    """D after a time tau of D' = r - l D (l = 0: D0 + r tau)."""
    x = l*tau
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(x > 1e-8, -np.expm1(-x)/np.where(x > 0, x, 1.0), 1.0 - x/2)
    return D0*np.exp(-x) + r*tau*g


def _cross(D0, r, l):
    """Time at which D reaches zero from D0 (D0 and r of opposite sign) with rate l."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.abs(D0)/np.abs(r)
        return np.where(l > 0, np.log1p(l*a)/np.where(l > 0, l, 1.0), a)


def scalar_step(z, s0, s1, dt, lam, lr):
    """One step of the scalar law for all modes: z (K,) radial coordinates, s0 -> s1 (scalars or (K,)) linear in the
    step, lam (K,) loading rates, lr (K,) recovery rates (rho*lam). Returns z at the end of the step."""
    r = (s1 - s0)/dt
    D0 = s0 - z
    pos = (D0 > 0) | ((D0 == 0) & (r > 0))                 # the mode is being loaded at the start of the step
    l0 = np.where(pos, lam, lr); l1 = np.where(pos, lr, lam)
    D1 = _adv(D0, r, l0, dt)
    sw = (pos & (r < 0)) | (~pos & (r > 0) & (D0 < 0))
    if np.any(sw):
        ts = _cross(D0, r, l0)
        sw = sw & (ts < dt)
        D1 = np.where(sw, _adv(0.0, r, l1, np.maximum(dt - np.where(sw, ts, 0.0), 0.0)), D1)
    return s1 - D1


def scalar_modes(t, s, lam, rho=0.0):
    """z_k(t) (n, K) under the uniaxial stress s(t) >= 0 (piecewise linear)."""
    t = np.asarray(t, float); s = np.asarray(s, float); lam = np.asarray(lam, float)
    Z = np.zeros((len(t), len(lam))); z = np.zeros(len(lam)); lr = rho*lam
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        if dt > 0:
            z = scalar_step(z, s[i], s[i + 1], dt, lam, lr)
        Z[i + 1] = z
    return Z


def is_proportional(SG, tol=1e-10):
    """True if every stress of the history is a multiple of one direction."""
    SG = np.asarray(SG, float)
    sv = np.linalg.svd(SG, compute_uv=False)
    return bool(len(sv) < 2 or sv[1] <= tol*max(sv[0], 1e-300))


def tensor_modes(t, SG, lam, S, rho=0.0, nsub=16):
    """z_k(t) (n, K, 6) under the stress history SG (n, 6), piecewise linear in t. S (6, 6): unit compliance.
    Proportional histories are integrated with one sub-step (exact); others with nsub sub-steps per step."""
    t = np.asarray(t, float); SG = np.asarray(SG, float); lam = np.asarray(lam, float)
    n, K = len(t), len(lam)
    M = 1 if (rho == 1.0 or is_proportional(SG)) else int(nsub)
    Z = np.zeros((n, K, 6)); z = np.zeros((K, 6)); lr = rho*lam
    tiny = 1e-14
    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        if dt <= 0:
            Z[i + 1] = z; continue
        h = dt/M
        x = lam*h; e = np.exp(-x)
        ph = np.where(x > 1e-8, -np.expm1(-x)/x, 1.0 - x/2)
        ds = SG[i + 1] - SG[i]
        for j in range(M):
            sa = SG[i] + ds*(j/M); sb = SG[i] + ds*((j + 1)/M)
            en = np.sqrt(np.maximum(((z @ S)*z).sum(1), 0.0))
            A = sb[None, :] - z
            An = np.sqrt(np.maximum(((A @ S)*A).sum(1), 0.0))
            use_z = en > tiny
            den = np.where(use_z, en, np.where(An > tiny, An, 1.0))
            nv = np.where(use_z[:, None], z, np.where((An > tiny)[:, None], A, 0.0))/den[:, None]
            Sn = nv @ S
            zr = (Sn*z).sum(1); sar = Sn @ sa; sbr = Sn @ sb
            zr1 = scalar_step(zr, sar, sbr, h, lam, lr)
            sat = sa[None, :] - sar[:, None]*nv; sbt = sb[None, :] - sbr[:, None]*nv
            z = zr1[:, None]*nv + (1.0 - ph)[:, None]*sbt + (ph - e)[:, None]*sat
        Z[i + 1] = z
    return Z


# ---------------------------------------------------------------------------------------------- law at a state
def _split(z, sigma, S, tiny=1e-14):
    """Driving force d = sigma - z, direction n of z (zero vector at z = 0), radial part d_r and tangential d_t."""
    d = sigma[None, :] - z
    en = np.sqrt(np.maximum(((z @ S)*z).sum(1), 0.0))
    nv = np.where((en > tiny)[:, None], z/np.where(en > tiny, en, 1.0)[:, None], 0.0)
    dr = ((nv @ S)*d).sum(1)
    return d, nv, dr, d - dr[:, None]*nv


def lag_rate(z, sigma, lam, rho, S):
    """Right-hand side dz/dt of Eq. (10) for the modes z (K, 6) under the stress sigma (6,) (linear law at z = 0)."""
    d, nv, dr, dt = _split(np.asarray(z, float), np.asarray(sigma, float), S)
    w = np.where(dr >= 0, 1.0, rho)
    rate = lam[:, None]*(w[:, None]*dr[:, None]*nv + dt)
    zero = ~np.any(nv != 0, axis=1)
    return np.where(zero[:, None], lam[:, None]*d, rate)


def lag_dissipation(z, sigma, lam, rho, S, J=None):
    """Dissipation of each mode, J <d, dz/dt>_S with dz/dt of Eq. (10), and the closed form
    J lam [max(d_r, 0)^2 + rho min(d_r, 0)^2 + |d_t|_S^2] of Eq. (26). Returns (direct, closed form), each (K,)."""
    z = np.asarray(z, float); sigma = np.asarray(sigma, float)
    J = np.ones(len(lam)) if J is None else np.asarray(J, float)
    d, nv, dr, dt = _split(z, sigma, S)
    direct = J*((lag_rate(z, sigma, lam, rho, S) @ S)*d).sum(1)
    zero = ~np.any(nv != 0, axis=1)
    closed = J*lam*(np.maximum(dr, 0.0)**2 + rho*np.minimum(dr, 0.0)**2 + ((dt @ S)*dt).sum(1))
    closed = np.where(zero, J*lam*((d @ S)*d).sum(1), closed)
    return direct, closed
