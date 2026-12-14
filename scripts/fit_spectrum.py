"""
Stage 1: fit the dose-conditioned non-negative retardation spectrum network to the 1 MPa creep curves.

    python scripts/fit_spectrum.py --data <data folder> --train 193,579,965 --out results/spectrum_without_386.json \
                                   [--compare params/spectrum_without_386.json]

Prints chi2/n of the training doses, chi2/n of the backbone alone, the weight decay selected by the discrepancy
principle and the RMS creep error (% strain) of every dose; with --compare, the largest difference of the parameters
and of chi2/n against a stored spectrum file.
"""
import argparse
import json
import pathlib
import sys

from _common import doses, np
from nsratchet import spectrum as sp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", default="193,386,579,965")
    ap.add_argument("--out", required=True, help="spectrum file to write")
    ap.add_argument("--compare", help="stored spectrum file to compare with")
    a = ap.parse_args(argv)
    train = list(doses(a.train))
    data = sp.load_creep(pathlib.Path(a.data)/"creep_traces.csv")
    f = sp.fit(data, train)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sp.save_spectrum(a.out, f, train, note="scripts/fit_spectrum.py, default settings (seed 0, four starts per weight decay)")
    print(f"chi2/n (train {', '.join(train)}) {f['chi2n']:.10f}; backbone alone {f['chi2n_backbone']:.10f}; "
          f"threshold {f['tol']:.4f}; network {f['network']}, weight decay {f['wd']}")
    for d in sp.NU:
        print(f"  {d}: RMS creep error {sp.rms_error(f['th'], data, d):.5f} % strain{'' if d in train else ' (held out)'}")
    if a.compare:
        ref = json.loads(pathlib.Path(a.compare).read_text(encoding="utf-8"))
        dth = float(np.max(np.abs(np.array(ref["theta"]) - f["th"])))
        print(f"against {pathlib.Path(a.compare).name}: max |d theta| = {dth:.3e}, chi2/n {f['chi2n']:.10f} vs "
              f"{ref['chi2n']:.10f} (relative difference {abs(f['chi2n'] - ref['chi2n'])/ref['chi2n']:.3e}), "
              f"weight decay {f['wd']} vs {ref['wd']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
