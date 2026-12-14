"""
Simulate stress histories with a calibrated model (no test data needed).

    python scripts/simulate_example.py [--model model_579] [--dose 579] [--out results/simulate_example.csv] [--plot]

Runs the uniaxial 2 +- 2 MPa ratchetting test (0.5 MPa/s, 100 cycles, 3600 s recovery) on a ratchetting specimen
(series factor c_R) and the biaxial rhombic path (series factor c_B), prints the ratchetting strain of a few cycles
and the strain after recovery, and writes the strain histories to a CSV file (optionally a figure).
"""
import argparse
import pathlib
import sys

import pandas as pd

from _common import np
from nsratchet import CalibratedModel, protocols as pc
from nsratchet.simulate import ratchet_per_cycle, biaxial_per_cycle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_579")
    ap.add_argument("--dose", default="579", help="dose in klx.s (193, 386, 579, 965) or a crosslink density in mol/m^3 "
                                                   "with --nu")
    ap.add_argument("--nu", action="store_true", help="--dose is a crosslink density")
    ap.add_argument("--out", default="results/simulate_example.csv")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)
    dose = float(a.dose) if a.nu else f"{a.dose} klx.s"
    model = CalibratedModel.load(a.model)
    t, s, P = pc.ratchet_history(2.0, 2.0, 0.5)
    u = model.simulate(t, s, dose=dose, series="ratchet")
    e = 100*u["strain"][:, 2]
    er = ratchet_per_cycle(t, e, P["cycle_ends"])
    print(f"{model.name} at {dose}: uniaxial 2 +- 2 MPa, ratchetting strain (%) of cycles 1, 10, 49, 100: "
          + ", ".join(f"{er[k - 1]:.4f}" for k in (1, 10, 49, 100))
          + f"; strain after 3600 s of recovery {e[-1]:.4f} %")
    tb, Sb, Pb = pc.biaxial_history("rhombic")
    b = model.simulate(tb, Sb, dose=dose, series="biaxial")
    em = 100*0.5*(b["strain"][:, 0] + b["strain"][:, 1])
    pm = 0.5*(biaxial_per_cycle(tb, 100*b["strain"][:, 0], Pb["windows"]) + biaxial_per_cycle(tb, 100*b["strain"][:, 1], Pb["windows"]))
    print(f"biaxial rhombic path: (x + y)/2 ratchetting strain of cycle 49 {pm[48]:.4f} %, after 3600 s of recovery {em[-1]:.4f} %")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = [pd.DataFrame(dict(test="uniaxial 2+-2 MPa", t_s=t, stress_MPa=s, strain_pct=e,
                              vp_strain_pct=100*u["eps_vp"][:, 2])),
            pd.DataFrame(dict(test="biaxial rhombic", t_s=tb, stress_MPa=0.5*(Sb[:, 0] + Sb[:, 1]), strain_pct=em,
                              vp_strain_pct=100*0.5*(b["eps_vp"][:, 0] + b["eps_vp"][:, 1])))]
    pd.concat(rows).to_csv(out, index=False)
    print(f"strain histories written to {out}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
        ax[0].plot(np.arange(1, len(er) + 1), er, lw=1)
        ax[0].set_xlabel("cycle"); ax[0].set_ylabel("ratchetting strain (%)"); ax[0].set_title("uniaxial 2 ± 2 MPa", fontsize=8)
        ax[1].plot(np.arange(1, len(pm) + 1), pm, lw=1)
        ax[1].set_xlabel("cycle"); ax[1].set_ylabel("(x + y)/2 ratchetting strain (%)"); ax[1].set_title("biaxial rhombic", fontsize=8)
        fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=200)
        print(f"figure written to {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
