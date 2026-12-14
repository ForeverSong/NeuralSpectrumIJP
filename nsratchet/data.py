"""
Test data and observation operators (paper Sec. 6.1, Eq. (54), Table 4).

The digitised test data of Wang et al. (2026) are NOT part of this repository. They are read from a user-supplied
folder with the six files of FILES (format: data/README.md). Every test is built as a prescribed stress history
(protocols.py) plus the observations to compare with:

    uniaxial (Observations):   ratchetting strain (eps_max + eps_valley)/2 per cycle and the recovery strain;
                               creep strain at 30 times (times the creep factor c_C); tension strain at the measured
                               stress; multi-level recovery strain and the largest strain of each stage
    biaxial (BiaxialObservations): (eps_x + eps_y)/2 per cycle ((max + min)/2 in the cycle; proportional path:
                               peak and the valley that ends the cycle) and during recovery

Residuals are (model - data)/sigma with the reading uncertainties of protocols.SIG_*; all operators are gathers,
maxima and linear interpolations, so the residuals are differentiable in the model strain.
"""
import pathlib
import types

import numpy as np
import pandas as pd
import torch

from . import protocols as pc

FILES = dict(markers="markers.csv", creep="creep_traces.csv", tension="tension_curves.csv",
             biaxial="biaxial_markers.csv", tips="multilevel_loop_tips.csv",
             multilevel="multilevel_recovery_markers.csv")
FIG4 = {"193 klx.s": "Fig4e", "386 klx.s": "Fig4f", "579 klx.s": "Fig4g", "965 klx.s": "Fig4h"}
# the five 0.5 MPa/s ratchetting tests of 386 klx.s: (figure, series, mean, amplitude, rate, sigma in % strain)
RATCHET_386 = [("Fig8", "386 klx.s", 2.0, 2.0, 0.5, pc.SIG_RATCHET), ("Fig9", "3+-1 MPa", 3.0, 1.0, 0.5, pc.SIG_RATCHET_FIG9),
               ("Fig9", "3+-2 MPa", 3.0, 2.0, 0.5, pc.SIG_RATCHET_FIG9), ("Fig9", "3+-3 MPa", 3.0, 3.0, 0.5, pc.SIG_RATCHET_FIG9),
               ("Fig9", "4+-2 MPa", 4.0, 2.0, 0.5, pc.SIG_RATCHET_FIG9)]


def data_file(data_dir, key):
    f = pathlib.Path(data_dir)/FILES[key]
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: the test data are not distributed with this code (see data/README.md)")
    return f


# ---------------------------------------------------------------------------------------------- readers
def load_series(markers_csv, fig, label):
    """Ratchetting (figure "<fig>a", strain per cycle) and recovery (figure "<fig>b", strain against time after
    unloading) markers of one series of markers.csv."""
    mk = pd.read_csv(markers_csv)
    a = mk[(mk.figure == fig + "a") & (mk.series == label)].sort_values("x_nominal")
    b = mk[(mk.figure == fig + "b") & (mk.series == label)].sort_values("x_nominal")
    return dict(N=a.x_nominal.values.astype(int), eps_r=a.y.values, t=b.x_nominal.values, eps_rec=b.y.values)


def load_creep_multistress(traces_csv, t=pc.CREEP_T):
    """Creep of 386 klx.s at 0.5, 1.0, 1.5, 2.0 MPa (figure "Fig5b" of creep_traces.csv) at the times t."""
    tr = pd.read_csv(traces_csv)
    out = {}
    for lab, s in pc.CREEP_STRESSES.items():
        g = tr[(tr.figure == "Fig5b") & (tr.series == lab)].sort_values("x")
        out[s] = np.interp(t, g.x.values, g.y.values)
    return out


def multilevel_tip_targets(tips_csv, dose="386"):
    """Largest strain of each multi-level stage of one dose and the time windows of the stages (loading start to
    start of the hold) of the 386 klx.s protocol."""
    d = pd.read_csv(tips_csv)
    d = d[d.dose_klxs.astype(str) == dose].sort_values("stage")
    P = pc.multilevel_protocol(pc.PEAKS_386)
    holds = np.asarray(P["holds"]); starts = np.concatenate([[0.0], holds[:-1] + P["hold"]])
    return d.tip_strain_pct.values, list(zip(starts, holds))


def _tension_cases(ten, hists, cases):
    for rname, r in pc.TEN_RATES.items():
        cur = ten[ten.rate == rname]
        t, s, eg = pc.tension_history(cur, r)
        pts = pc.TEN_POINTS[pc.TEN_POINTS <= eg[-1] + 0.05]
        hists.append((t, s))
        cases.append(dict(kind="tension", t=t, t_abs=np.minimum(pts, eg[-1])*60.0/r, y=pts, sig=pc.SIG_TEN,
                          name=f"tension {rname}"))


def _uniaxial_386_full(data_dir):
    """The 13 uniaxial tests of 386 klx.s: five ratchetting tests with recovery, creep at four stresses, the
    multi-level test with its stage tips, tension at three rates."""
    mk = str(data_file(data_dir, "markers"))
    hists, cases = [], []
    for fig, lab, mean, amp, rate, sig in RATCHET_386:
        t, s, P = pc.ratchet_history(mean, amp, rate, dt_cyc=1.0)
        hists.append((t, s))
        cases.append(dict(kind="ratchet", P=P, t=t, sig=sig, d=load_series(mk, fig, lab), name=f"{fig} {lab}"))
    creep = load_creep_multistress(str(data_file(data_dir, "creep")))
    for stress, y in sorted(creep.items()):
        t, s = pc.creep_history(stress)
        hists.append((t, s))
        cases.append(dict(kind="creep", t=t, y=y, sig=pc.SIG_CREEP, name=f"creep {stress} MPa"))
    t, s, P = pc.multilevel_history(pc.PEAKS_386)
    mlm = pd.read_csv(data_file(data_dir, "multilevel"))
    d = mlm[mlm.figure == "Fig4f"].copy()
    d["stage"] = d.series.str.extract(r"stage (\d)").astype(int)
    d = d.sort_values(["stage", "x"])
    t_abs = np.array([P["holds"][k - 1] for k in d.stage]) + np.clip(d.x.values, 0.0, None)
    hists.append((t, s))
    cases.append(dict(kind="multilevel", t=t, t_abs=t_abs, y=d.y.values, sig=pc.SIG_MULTILEVEL, name="multilevel 386",
                      stage=d.stage.values))
    ten = pd.read_csv(data_file(data_dir, "tension"))
    _tension_cases(ten[ten.dose_klxs.astype(str) == "386"], hists, cases)
    tips, windows = multilevel_tip_targets(data_file(data_dir, "tips"))
    return hists, types.SimpleNamespace(cases=cases, windows=windows, tips=tips, SIG_TIP=pc.SIG_TIP)


def build_dose(data_dir, dose, full386=False, np_train=pc.BIAXIAL_PATHS):
    """Histories, uniaxial cases (Observations format) and biaxial cases of one dose. Every dose has the 2+-2 MPa
    ratchetting test with recovery, creep at 1 MPa, the multi-level test with stage tips, tension at 2, 6 and
    10 %/min and the proportional biaxial path; 579 klx.s also the rhombic, inclined and circular paths. With
    full386, 386 klx.s has the 13 uniaxial tests of _uniaxial_386_full instead (the further ones are never trained
    on: calibration.EXTRA_386). np_train: biaxial paths used for training."""
    data_dir = pathlib.Path(data_dir)
    mk = str(data_file(data_dir, "markers"))
    if dose == "386 klx.s" and full386:
        hists, uni = _uniaxial_386_full(data_dir)
    else:
        hists, cases = [], []
        t, s, P = pc.ratchet_history(2.0, 2.0, 0.5)
        hists.append((t, s)); cases.append(dict(kind="ratchet", P=P, t=t, sig=pc.SIG_RATCHET,
                                                d=load_series(mk, "Fig8", dose), name="ratchet 2+-2"))
        tr = pd.read_csv(data_file(data_dir, "creep"))
        g = tr[(tr.figure == "Fig5a") & (tr.series == dose)].sort_values("x")
        t, s = pc.creep_history(1.0)
        hists.append((t, s)); cases.append(dict(kind="creep", t=t, y=np.interp(pc.CREEP_T, g.x.values, g.y.values),
                                                sig=pc.SIG_CREEP, name="creep 1 MPa"))
        t, s, Pm = pc.multilevel_history(pc.PEAKS[dose])
        mlm = pd.read_csv(data_file(data_dir, "multilevel"))
        d = mlm[mlm.figure == FIG4[dose]].copy(); d["stage"] = d.series.str.extract(r"stage (\d)").astype(int)
        # 579 klx.s: t >= 100 s (the panel of the source is shifted by about 45 s)
        d = d[d.x >= (100.0 if dose == "579 klx.s" else 0.0)].sort_values(["stage", "x"])
        hists.append((t, s))
        cases.append(dict(kind="multilevel", t=t, t_abs=np.array([Pm["holds"][k - 1] for k in d.stage]) + d.x.values,
                          y=d.y.values, sig=pc.SIG_MULTILEVEL, name="multilevel", stage=d.stage.values))
        tips = pd.read_csv(data_file(data_dir, "tips"))
        tips = tips[tips.dose_klxs.astype(str) == dose.split()[0]].sort_values("stage").tip_strain_pct.values
        starts = np.concatenate([[0.0], Pm["holds"][:-1] + Pm["hold"]])
        ten = pd.read_csv(data_file(data_dir, "tension"))
        _tension_cases(ten[ten.dose_klxs.astype(str) == dose.split()[0]], hists, cases)
        uni = types.SimpleNamespace(cases=cases, windows=list(zip(starts, Pm["holds"])), tips=tips, SIG_TIP=pc.SIG_TIP)
    bm = pd.read_csv(data_file(data_dir, "biaxial"))
    sel = lambda fig, ser: bm[(bm.figure == fig) & (bm.series == ser)]
    paths = pc.BIAXIAL_PATHS if dose == "579 klx.s" else ("proportional",)
    bi = []
    for path in paths:
        t, S, Pb = pc.biaxial_history(path)
        if path == "proportional" and dose == "579 klx.s":
            # in Fig. 11f/h of the source the 579 markers hide behind others; Fig. 13f/h has the y data of this test
            rx = sel("Fig11e", dose).groupby("x_nominal").y.mean(); ry = sel("Fig13f", path).groupby("x_nominal").y.mean()
            gx, gy = sel("Fig11g", dose), sel("Fig13h", path)
        elif path == "proportional":
            rx = sel("Fig11e", dose).groupby("x_nominal").y.mean(); ry = sel("Fig11f", dose).groupby("x_nominal").y.mean()
            gx, gy = sel("Fig11g", dose), sel("Fig11h", dose)
        else:
            rx = sel("Fig13e", path).groupby("x_nominal").y.mean(); ry = sel("Fig13f", path).groupby("x_nominal").y.mean()
            gx, gy = sel("Fig13g", path), sel("Fig13h", path)
        hists.append((t, S))
        bi.append(dict(path=path, P=Pb, t=t, train=path in np_train,
                       rx=(rx.index.values[rx.index.values >= 3].astype(int), rx.values[rx.index.values >= 3]),
                       ry=(ry.index.values[ry.index.values >= 3].astype(int), ry.values[ry.index.values >= 3]),
                       gx=(gx.sort_values("x").x.values, gx.sort_values("x").y.values),
                       gy=(gy.sort_values("x").x.values, gy.sort_values("x").y.values)))
    return hists, uni, bi


# ---------------------------------------------------------------------------------------------- observations
def interp_ops(t_model, t_query):
    """Indices and weights for linear interpolation of a model series on t_model at t_query (clamped)."""
    t_model = np.asarray(t_model); t_query = np.clip(np.asarray(t_query, float), t_model[0], t_model[-1])
    i1 = np.clip(np.searchsorted(t_model, t_query, side="right"), 1, len(t_model) - 1); i0 = i1 - 1
    span = t_model[i1] - t_model[i0]
    a = np.where(span > 0, (t_query - t_model[i0])/np.where(span > 0, span, 1.0), 0.0)
    return i0, i1, a


class Observations:
    """Differentiable observation operators of the uniaxial cases of one dose."""

    def __init__(self, pr, paths, device):
        self.cases = []
        T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        F = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
        for h, c in enumerate(pr.cases):
            t = paths.times[h]
            if c["kind"] == "ratchet":
                P = c["P"]; ends = P["cycle_ends"]
                wins = [np.where((t >= a - 1e-9) & (t <= b + 1e-9))[0] for a, b in zip(ends[:-1], ends[1:])]
                wmax = max(len(w) for w in wins)
                W = np.stack([np.pad(w, (0, wmax - len(w)), mode="edge") for w in wins])
                iv = np.array([int(np.argmin(np.abs(t - b))) for b in ends[1:]])
                d = c["d"]
                rec = np.where(t >= P["T0"] - 1e-9)[0]
                i0, i1, a = interp_ops(t[rec] - P["T0"], d["t"])
                self.cases.append(dict(kind="ratchet", h=h, W=T(W), iv=T(iv), N=T(d["N"] - 1), y1=F(d["eps_r"]),
                                       i0=T(rec[i0]), i1=T(rec[i1]), a=F(a), y2=F(d["eps_rec"]), sig=float(c["sig"]),
                                       name=c["name"]))
            elif c["kind"] == "creep":
                i0, i1, a = interp_ops(t, pc.CREEP_T)
                self.cases.append(dict(kind="creep", h=h, i0=T(i0), i1=T(i1), a=F(a), y=F(c["y"]), sig=float(c["sig"]),
                                       name=c["name"]))
            else:
                i0, i1, a = interp_ops(t, c["t_abs"])
                entry = dict(kind=c["kind"], h=h, i0=T(i0), i1=T(i1), a=F(a), y=F(c["y"]), sig=float(c["sig"]),
                             name=c["name"])
                if c["kind"] == "multilevel":
                    wins = [np.where((t >= a_ - 1e-9) & (t <= b_ + 1e-9))[0] for a_, b_ in pr.windows]
                    wmax = max(len(w) for w in wins)
                    entry["TW"] = T(np.stack([np.pad(w, (0, wmax - len(w)), mode="edge") for w in wins]))
                    entry["tips"] = F(pr.tips); entry["sig_tip"] = float(pr.SIG_TIP)
                self.cases.append(entry)

    def residuals(self, eps_pct, c_creep):
        """eps_pct (H, n) axial strain in %; returns one residual vector and the per-case slices."""
        out, parts = [], {}
        for e in self.cases:
            x = eps_pct[e["h"]]
            if e["kind"] == "ratchet":
                er = 0.5*(x[e["W"]].max(1).values + x[e["iv"]])
                r = torch.cat([(er[e["N"]] - e["y1"])/e["sig"],
                               ((1 - e["a"])*x[e["i0"]] + e["a"]*x[e["i1"]] - e["y2"])/e["sig"]])
            elif e["kind"] == "creep":
                r = (c_creep*((1 - e["a"])*x[e["i0"]] + e["a"]*x[e["i1"]]) - e["y"])/e["sig"]
            else:
                r = ((1 - e["a"])*x[e["i0"]] + e["a"]*x[e["i1"]] - e["y"])/e["sig"]
                if e["kind"] == "multilevel":
                    r = torch.cat([r, (x[e["TW"]].max(1).values - e["tips"])/e["sig_tip"]])
            parts[e["name"]] = r
            out.append(r)
        return torch.cat(out), parts


class BiaxialObservations:
    """Biaxial ratchetting strain eps_t = (eps_x + eps_y)/2 per cycle, at the cycles where both directions were read,
    and during recovery at the x recovery times (y data interpolated there). Per cycle: (max + min)/2 of the strain
    in the cycle; proportional path: the peak and the valley that ends the cycle."""

    def __init__(self, bi, h0, device):
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=device)
        F = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=device)
        self.items = []
        for j, b in enumerate(bi):
            t = b["t"]; Pb = b["P"]; h = h0 + j
            if b["path"] == "proportional":
                ends = np.array([w[0] for w in Pb["windows"]] + [Pb["windows"][-1][1]])
                wins = [np.where((t >= a - 1e-9) & (t <= c + 1e-9))[0] for a, c in zip(ends[:-1], ends[1:])]
                second = np.array([int(np.argmin(np.abs(t - c))) for c in ends[1:]])
            else:
                wins = [np.where((t >= a - 1e-9) & (t <= c + 1e-9))[0] for a, c in Pb["windows"]]
                second = None
            wmax = max(len(w) for w in wins)
            W = np.stack([np.pad(w, (0, wmax - len(w)), mode="edge") for w in wins])
            rec = np.where(t >= Pb["T0"] - 1e-9)[0]
            it = dict(path=b["path"], h=h, train=b["train"], W=T(W), second=None if second is None else T(second))
            (Nx, yx), (Ny, yy) = b["rx"], b["ry"]
            Nc = np.intersect1d(Nx, Ny)
            ym = 0.5*(np.interp(Nc, Nx, yx) + np.interp(Nc, Ny, yy))
            it["rm"] = (T(Nc - 1), F(ym))
            (tx, gx), (ty, gy) = b["gx"], b["gy"]
            tq = tx[(tx >= ty.min()) & (tx <= ty.max())]
            gm = 0.5*(np.interp(tq, tx, gx) + np.interp(tq, ty, gy))
            i0, i1, a = interp_ops(t[rec] - Pb["T0"], tq)
            it["gm"] = (T(rec[i0]), T(rec[i1]), F(a), F(gm))
            self.items.append(it)

    def per_cycle(self, it, x):
        mx = x[it["W"]].max(1).values
        lo = x[it["second"]] if it["second"] is not None else x[it["W"]].min(1).values
        return 0.5*(mx + lo)

    def residuals(self, E, train_only=True):
        """E (H, n, 6) strain in %; returns the residual vector and the per-path parts."""
        out, parts = [], {}
        for it in self.items:
            if train_only and not it["train"]:
                continue
            r = []
            idx, y = it["rm"]
            pm = 0.5*(self.per_cycle(it, E[it["h"], :, 0]) + self.per_cycle(it, E[it["h"], :, 1]))
            r.append((pm[idx] - y)/pc.SIG_BI)
            i0, i1, a, y = it["gm"]
            x = 0.5*(E[it["h"], :, 0] + E[it["h"], :, 1])
            r.append(((1 - a)*x[i0] + a*x[i1] - y)/pc.SIG_BI)
            r = torch.cat(r); parts[f"biaxial {it['path']}"] = r; out.append(r)
        return (torch.cat(out) if out else torch.zeros(0, dtype=E.dtype, device=E.device)), parts
