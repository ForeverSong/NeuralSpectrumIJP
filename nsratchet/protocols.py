"""
Loading histories of the test programme of Wang et al. (2026), Int. J. Plast. 196, 104571 (paper Sec. 2.2-2.3,
Table 2). Every test is stress-controlled, so every history is a prescribed stress sigma(t) on a time grid.

Uniaxial histories are returned as the axial stress s(t) (component 3 of the Mandel 6-vector
[s11, s22, s33, sqrt2 s23, sqrt2 s13, sqrt2 s12]); biaxial histories as Mandel 6-vectors (plane stress s11, s22).

Contents
    triangle_wave, ratchet_protocol, ratchet_history     uniaxial ratchetting mean +- amp at a stress rate, 100 cycles,
                                                         unloading, 3600 s at zero stress
    creep_history, CREEP_T, CREEP_STRESSES               creep: ramp in 0.6 s per MPa, hold to 1800 s
    multilevel_protocol, PEAKS, PEAKS_386                multi-level loading-unloading with 7200 s holds at zero stress
    tension_history, TEN_RATES, TEN_POINTS               monotonic tension in inverse (stress-driven) form
    biaxial_protocol, BIAXIAL_PATHS                      biaxial proportional, rhombic, inclined and circular paths
    SIG_* constants                                      reading uncertainties of the observations (paper Table 4)
"""
import numpy as np

# reading uncertainty assigned to each type of observation (% strain; paper Eq. (54) and Table 4)
SIG_RATCHET = 0.05          # 2+-2 MPa ratchetting and recovery of every dose
SIG_RATCHET_FIG9 = 0.10     # the four further load levels of 386 klx.s
SIG_CREEP = 0.02
SIG_MULTILEVEL = 0.05
SIG_TIP = 0.05              # largest strain of each multi-level stage
SIG_TEN = 0.10
SIG_BI = 0.05

CREEP_STRESSES = {"0.5 MPa": 0.5, "1.0 MPa": 1.0, "1.5 MPa": 1.5, "2.0 MPa": 2.0}
# creep strain is compared at 30 log-spaced times in 100-1800 s (the first ~100 s of the digitised traces overlap)
CREEP_T = np.geomspace(100.0, 1800.0, 30)

# peak stresses (MPa) of the five stages of the multi-level test of each dose
PEAKS = {"193 klx.s": (2, 3, 4, 5, 6), "386 klx.s": (3, 4, 5, 6, 7), "579 klx.s": (4, 5, 6, 7, 8),
         "965 klx.s": (5, 6, 7, 8, 9)}
PEAKS_386 = (3.0, 4.0, 5.0, 6.0, 7.0)

TEN_RATES = {"2 %/min": 2.0, "6 %/min": 6.0, "10 %/min": 10.0}
TEN_POINTS = np.arange(0.25, 5.0001, 0.25)

BIAXIAL_PATHS = ("proportional", "rhombic", "inclined", "circular")


# ---------------------------------------------------------------------------------------------- uniaxial ratchetting
def triangle_wave(mean, amp, rate):
    """Stress history mean +- amp starting from zero: ramp to mean + amp, then cycles between mean - amp and
    mean + amp at constant |rate|. Returns (f(t), t_up, period)."""
    smax, smin = mean + amp, mean - amp
    t_up = smax/rate; half = (smax - smin)/rate

    def f(t):
        t = np.asarray(t, float)
        out = np.where(t <= t_up, rate*t, 0.0)
        tc = np.maximum(t - t_up, 0.0); ph = np.mod(tc, 2*half)
        cyc = np.where(ph <= half, smax - rate*ph, smin + rate*(ph - half))
        return np.where(t <= t_up, out, cyc)
    return f, t_up, 2*half


def ratchet_protocol(mean, amp, rate, ncyc=100, t_rec=3600.0, dt_cyc=1.0):
    """Uniaxial stress-controlled cycles mean +- amp at |rate| starting from zero; after the last cycle, unloading at
    the same rate to zero, then zero-stress recovery for t_rec. The time grid contains every load reversal (sub-steps
    <= dt_cyc); the recovery grid is graded (0.5 s first).
    Returns dict(times, sigma (scalar function of t), T_cyc (end of the last cycle), T0 (start of recovery),
    cycle_ends (cycle 1 = first loading and unloading from zero, cycle N >= 2 = valley to valley))."""
    sig_fn, t_up, period = triangle_wave(mean, amp, rate)
    half = period/2
    T_cyc = t_up + (ncyc - 1)*period + half
    smin = mean - amp
    breaks = np.concatenate([[0.0], t_up + half*np.arange(0, 2*ncyc)])
    breaks = breaks[breaks <= T_cyc + 1e-9]
    if smin > 0:
        breaks = np.append(breaks, T_cyc + smin/rate)
    grid = [np.array([0.0])]
    for a_, b_ in zip(breaks[:-1], breaks[1:]):
        n = max(1, int(np.ceil((b_ - a_)/dt_cyc - 1e-9)))
        grid.append(np.linspace(a_, b_, n + 1)[1:])
    T0 = breaks[-1]
    trec = np.unique(np.concatenate([np.arange(0.5, 10.0, 0.5), np.geomspace(10.0, max(t_rec, 10.0), 60)]))
    trec = np.append(trec[trec < t_rec - 1e-9], t_rec) if t_rec > 0 else np.zeros(0)
    times = np.concatenate(grid + [T0 + trec])

    def sigma(t):
        if t <= T_cyc + 1e-9:
            return float(sig_fn(t))
        if t <= T0 + 1e-9:
            return smin - rate*(t - T_cyc)
        return 0.0
    ends = np.concatenate([[0.0], t_up + half + period*np.arange(ncyc)])
    return dict(times=times, sigma=sigma, T_cyc=T_cyc, T0=T0, cycle_ends=ends)


def ratchet_history(mean, amp, rate, ncyc=100, t_rec=3600.0, dt_cyc=1.0):
    """(t, s, protocol) of a uniaxial ratchetting test followed by recovery (paper Table 2)."""
    P = ratchet_protocol(mean, amp, rate, ncyc, t_rec, dt_cyc)
    t = P["times"]
    return t, np.array([P["sigma"](ti) for ti in t]), P


# ---------------------------------------------------------------------------------------------- creep
def creep_history(stress, t_end=1800.0, rate=1.0/0.6, n_ramp=20, n_hold=200):
    """Creep test: ramp at `rate` (1 MPa in 0.6 s) then constant stress up to t_end."""
    tr = stress/rate
    t = np.concatenate([np.linspace(0, tr, n_ramp + 1), tr + np.geomspace(1e-3, t_end - tr, n_hold)])
    return t, np.minimum(t/tr, 1.0)*stress


# ---------------------------------------------------------------------------------------------- multi-level
def multilevel_protocol(peaks, rate=0.1, hold=7200.0, dt=1.0):
    """Uniaxial multi-level loading-unloading-recovery: for each peak stress, loading and unloading at `rate`
    (MPa/s) followed by `hold` seconds at zero stress (graded grid). Returns dict(times, sigma (Mandel 6-vector
    function of t), holds (start time of each hold), hold, peaks)."""
    kt, ks, holds = [0.0], [0.0], []
    t = 0.0
    for sp in peaks:
        kt += [t + sp/rate, t + 2*sp/rate]; ks += [sp, 0.0]
        holds.append(t + 2*sp/rate)
        t = t + 2*sp/rate + hold
        kt.append(t); ks.append(0.0)
    kt, ks = np.array(kt), np.array(ks)
    grid = [np.array([0.0])]
    for a_, b_, s_ in zip(kt[:-1], kt[1:], ks[:-1]):
        if ks[np.searchsorted(kt, b_)] == 0.0 and s_ == 0.0:            # hold: graded grid
            tr = np.unique(np.concatenate([np.arange(0.5, 10.0, 0.5), np.geomspace(10.0, b_ - a_, 60)]))
            grid.append(a_ + tr)
        else:
            n = max(1, int(np.ceil((b_ - a_)/dt - 1e-9)))
            grid.append(np.linspace(a_, b_, n + 1)[1:])
    times = np.unique(np.concatenate(grid))
    return dict(times=times, sigma=lambda tt: np.array([0.0, 0.0, float(np.interp(tt, kt, ks)), 0.0, 0.0, 0.0]),
                holds=np.array(holds), hold=hold, peaks=np.array(peaks))


def multilevel_history(peaks):
    """(t, s, protocol) of the multi-level test with the given peak stresses (axial stress s)."""
    P = multilevel_protocol(peaks)
    t = P["times"]
    return t, np.array([P["sigma"](x)[2] for x in t]), P


# ---------------------------------------------------------------------------------------------- tension
def tension_history(curve, rate_pct_min, d_eps=0.02):
    """Stress-driven (inverse) form of one tension curve: the digitised stress-strain curve (a table with columns
    strain_pct and stress_MPa) is resampled on a uniform strain grid (d_eps %), smoothed by a 5-point running mean,
    made monotone with sigma(0) = 0, and mapped to time by t = strain / strain rate. Returns (t, sigma, strain grid)."""
    c = curve.sort_values("strain_pct")
    e_end = float(c.strain_pct.max())
    eg = np.arange(0.0, e_end + 1e-9, d_eps)
    sg = np.interp(eg, c.strain_pct.values, c.stress_MPa.values)
    sg = np.convolve(np.pad(sg, 2, mode="edge"), np.ones(5)/5, mode="valid")    # 5-point running mean
    sg[0] = 0.0
    sg = np.maximum.accumulate(sg)
    t = eg*60.0/rate_pct_min                                                       # s
    return t, sg, eg


# ---------------------------------------------------------------------------------------------- biaxial
def biaxial_protocol(path, M=2.67, A=2.67, rate=1.07, ncyc=50, t_rec=3600.0, dt=0.25):
    """Biaxial plane-stress test (paper Sec. 2.3): mean M = 2.67 MPa, amplitude A = 2.67 MPa, every stress component
    changes at 1.07 MPa/s (cycle period 4A/rate = 9.98 s), 50 cycles, unloading at the same rate, 3600 s at zero
    stress. Paths: proportional (0 <-> 2M on sigma_x = sigma_y), rhombic and circular (start at (M, 0), loop
    (M,0)->(2M,M)->(M,2M)->(0,M)), inclined (start at (M, M), loop (M,M)->(2M,0)->(0,2M)->(M,M)).
    Returns dict(times, sigma (Mandel 6-vector function of t), T0 (start of recovery), windows (time window of each
    cycle), T (period), t_s (start of the first cycle))."""
    tA = A/rate; T = 4*tA
    V = [(0.0, 0.0)]; tv = [0.0]

    def go(p, dur):
        V.append(tuple(p)); tv.append(tv[-1] + dur)
    if path == "proportional":
        loop = [((M + A, M + A), 2*tA), ((M - A, M - A), 2*tA)]
    elif path == "rhombic":
        go((M, 0.0), M/rate)
        loop = [((M + A, M), tA), ((M, M + A), tA), ((M - A, M), tA), ((M, M - A), tA)]
    elif path == "inclined":
        go((M, M), M/rate)
        loop = [((M + A, M - A), tA), ((M - A, M + A), 2*tA), ((M, M), tA)]
    elif path == "circular":
        go((M, 0.0), M/rate)
        loop = None
    else:
        raise ValueError(path)
    t_s = tv[-1]
    if loop is not None:
        for _ in range(ncyc):
            for p, dur in loop:
                go(p, dur)
    else:
        tv.append(t_s + ncyc*T); V.append((M, M - A))
    t_end = tv[-1]
    p_end = np.array(V[-1])
    dur_un = np.max(np.abs(p_end))/rate
    T0 = t_end + dur_un
    tv_arr = np.array(tv); Vx = np.array([v[0] for v in V]); Vy = np.array([v[1] for v in V])

    def sigma(t):
        if t <= t_s + 1e-12 or (loop is not None and t <= t_end + 1e-12):
            sx, sy = np.interp(t, tv_arr, Vx), np.interp(t, tv_arr, Vy)
        elif t <= t_end + 1e-12:                                   # circular loop
            w = 2*np.pi*(t - t_s)/T
            sx, sy = M + A*np.sin(w), M - A*np.cos(w)
        elif t <= T0 + 1e-12:
            f = (T0 - t)/dur_un
            sx, sy = f*p_end[0], f*p_end[1]
        else:
            sx = sy = 0.0
        return np.array([sx, sy, 0.0, 0.0, 0.0, 0.0])
    brk = np.unique(np.concatenate([tv_arr, [T0]]))
    grid = [np.array([0.0])]
    for a_, b_ in zip(brk[:-1], brk[1:]):
        n = max(1, int(np.ceil((b_ - a_)/dt - 1e-9)))
        grid.append(np.linspace(a_, b_, n + 1)[1:])
    trec = np.unique(np.concatenate([np.arange(0.5, 10.0, 0.5), np.geomspace(10.0, t_rec, 60)]))
    times = np.concatenate(grid + [T0 + trec])
    windows = [(t_s + k*T, t_s + (k + 1)*T) for k in range(ncyc)]
    return dict(times=times, sigma=sigma, T0=T0, windows=windows, T=T, t_s=t_s)


def biaxial_history(path, **kw):
    """(t, S (n, 6), protocol) of one biaxial path."""
    Pb = biaxial_protocol(path, **kw)
    t = Pb["times"]
    return t, np.array([Pb["sigma"](x) for x in t]), Pb
