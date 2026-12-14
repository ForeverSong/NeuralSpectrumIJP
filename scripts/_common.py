"""Helpers shared by the scripts: import path, model cards, building the joint problem of a card."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from nsratchet import calibration as cb  # noqa: E402
from nsratchet.simulate import load_model_card  # noqa: E402
from nsratchet.spectrum import load_spectrum  # noqa: E402


def doses(text):
    """"193,579,965" -> ("193 klx.s", "579 klx.s", "965 klx.s")."""
    return tuple(f"{d.strip()} klx.s" for d in text.split(",") if d.strip())


def build_problem(data_dir, build, spectrum_file, rho, nsub=16, nq=64, np_train=None, j0_scale_386=1.0, log=print):
    """The joint problem of the doses `build`; prints the setup time and the check of the linear modes."""
    import time
    t0 = time.time()
    kw = {} if np_train is None else dict(np_train=tuple(np_train))
    J = cb.JointProblem(data_dir, build, load_spectrum(spectrum_file), rho, nsub=nsub, nq=nq,
                        j0_scale_386=j0_scale_386, **kw)
    log(f"{J.paths.H} histories, longest {J.paths.n} steps, rho = {rho}, setup {time.time() - t0:.0f} s; "
        f"linear modes, numpy against torch: max |d eps| = {100*J.check:.2e} %")
    return J


def relative_differences(res, ref):
    """Relative differences of chi2n_train and of every entry of chi2_parts against a reference dict."""
    rel = lambda a, b: abs(a - b)/max(abs(b), 1e-300)
    out = {"chi2n_train": rel(res["chi2n_train"], ref["chi2n_train"])}
    missing = sorted(set(ref["chi2_parts"]) ^ set(res["chi2_parts"]))
    for k, v in ref["chi2_parts"].items():
        if k in res["chi2_parts"]:
            out[k] = rel(res["chi2_parts"][k], v)
    return out, missing


def write_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")


__all__ = ["ROOT", "np", "torch", "cb", "load_model_card", "load_spectrum", "doses", "build_problem",
           "relative_differences", "write_json"]
