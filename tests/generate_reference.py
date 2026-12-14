"""Write the regression reference of tests/test_regression.py: the 579 klx.s model under the uniaxial 2 +- 2 MPa
ratchetting test (0.5 MPa/s, 100 cycles, 3600 s recovery) on a ratchetting specimen (series factor c_R).

    python tests/generate_reference.py

Generated once with this code after the chi2 values of the three calibrated models had been reproduced (README).
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from nsratchet import CalibratedModel, protocols as pc  # noqa: E402
from nsratchet.simulate import ratchet_per_cycle  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent/"reference_579_ratchet_2pm2.npz"


def simulate():
    torch.set_num_threads(4)
    model = CalibratedModel.load("model_579")
    t, s, P = pc.ratchet_history(2.0, 2.0, 0.5)
    r = model.simulate(t, s, dose="579 klx.s", series="ratchet")
    return dict(t=t, stress=s, strain=r["strain"], eps_vp=r["eps_vp"], p=r["p"],
                ratchet_per_cycle=ratchet_per_cycle(t, 100*r["strain"][:, 2], P["cycle_ends"]))


if __name__ == "__main__":
    ref = simulate()
    np.savez_compressed(OUT, **ref)
    print(f"written {OUT.name}: {len(ref['t'])} times; ratchetting strain of cycles 1, 49, 100: "
          f"{ref['ratchet_per_cycle'][0]:.6f}, {ref['ratchet_per_cycle'][48]:.6f}, {ref['ratchet_per_cycle'][99]:.6f} %; "
          f"strain after recovery {100*ref['strain'][-1, 2]:.6f} %")
