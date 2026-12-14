"""
Stage 2: train the parameters of the viscoelastic-viscoplastic theory with L-BFGS through the time integration.

    python scripts/train.py --data <data folder> --model model_579 --tag my_579 [--out results]
    python scripts/train.py --data <data folder> --train 579 --build 579 --start <card or parameter file> \
                            --rho 0.25 --spectrum params/spectrum_four_doses.json --ablate nomem --tag my_579

--model takes every setting from a model card of params/ (start = the card's parameters); the other options override
it. --start may be a card or a JSON file with "theta" (22 entries: a vector without recovery lag, extended with
--phi0; 25 to 27 entries). Held during training: t_f, the dose slopes of the recovery lag, the entries of --fix
(phi_inf, tau_c, slope, ts) and of --ablate (nomem, nosoft, nonp), t_s with --fixtn, and every recovery-lag entry when
rho = 1. Writes <out>/<tag>_params.json (a model card with the trained parameters and their evaluation),
<tag>_params_running.json (best point so far), <tag>_result.json, <tag>_curves.csv and <tag>_per_test_errors.csv.
--maxiter 0 evaluates the start point only.
"""
import argparse
import json
import pathlib
import sys
import time

from _common import ROOT, cb, load_model_card, build_problem, doses, write_json, torch
from nsratchet.protocols import BIAXIAL_PATHS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", help="model card supplying the defaults below")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--train", help="training doses, e.g. 193,386,579,965")
    ap.add_argument("--build", help="doses built (default: the training doses)")
    ap.add_argument("--start", help="start: model card or parameter file")
    ap.add_argument("--spectrum", help="spectrum file (default params/spectrum_four_doses.json)")
    ap.add_argument("--rho", type=float)
    ap.add_argument("--np-train", help="biaxial paths of 579 klx.s trained (default: all four)")
    ap.add_argument("--ablate", help="comma list of nomem, nosoft, nonp")
    ap.add_argument("--fix", help="comma list of phi_inf, tau_c, slope, ts held at the start value")
    ap.add_argument("--fixtn", type=float, help="t_s held at this value (s)")
    ap.add_argument("--phi0", default="0.9,350,4", help="phi_inf, tau_c, gamma for a 22-entry start")
    ap.add_argument("--j0-scale-386", type=float, default=None)
    ap.add_argument("--nsub", type=int)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    card = load_model_card(a.model) if a.model else {}
    pick = lambda opt, key, conv, default: conv(opt) if opt is not None else card.get(key, default)
    train = pick(a.train, "train_doses", doses, None)
    if train is None:
        ap.error("--train or --model is needed")
    train = tuple(train)
    build = tuple(pick(a.build, "build_doses", doses, train))
    rho = pick(a.rho, "rho", float, None)
    if rho is None:
        ap.error("--rho or --model is needed")
    spectrum = a.spectrum or card.get("spectrum_path") or str(ROOT/"params"/"spectrum_four_doses.json")
    np_train = pick(a.np_train, "biaxial_paths_trained", lambda s: tuple(s.split(",")), BIAXIAL_PATHS)
    ablate = tuple(pick(a.ablate, "ablate", lambda s: tuple(s.split(",")), ()))
    fix = tuple(pick(a.fix, "fixed", lambda s: tuple(s.split(",")), ()))
    nsub = pick(a.nsub, "nsub", int, 16)
    j0s = pick(a.j0_scale_386, "j0_scale_386", float, 1.0)
    start = a.start or (card["card_path"] if card else None)
    if start is None:
        ap.error("--start or --model is needed")
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    J = build_problem(a.data, build, spectrum, rho, nsub, 64, np_train, j0s)
    th = cb.theta_from_file(start, tuple(float(v) for v in a.phi0.split(",")))
    th = cb.apply_settings(th, ablate=ablate, fixtn=a.fixtn)
    mask = cb.training_mask(rho, fix=fix, ablate=ablate, fixtn=a.fixtn)
    with torch.no_grad():
        r, _, _, _ = J.residuals(th, train)
    print(f"[{a.tag}] start: chi2/n {float((r**2).mean()):.4f} (n = {len(r)}), {time.time() - t0:.0f} s", flush=True)
    th, n_evals, best, held = cb.train(J, th, train, mask, out, a.tag, maxiter=a.maxiter, restarts=a.restarts,
                                       log=lambda s: print(s, flush=True))
    res, cv, pte = cb.evaluate(J, th, train, build)
    res.update(tag=a.tag, rho=rho, spectrum=str(spectrum), train=list(train), built=list(build),
               biaxial_paths_trained=list(np_train), ablate=list(ablate), fixed=list(fix), fixtn=a.fixtn,
               n_evals=n_evals, slope_held_at_bound=held, wall_s=time.time() - t0)
    write_json(out/f"{a.tag}_result.json", res)
    cv.to_csv(out/f"{a.tag}_curves.csv", index=False)
    pte.to_csv(out/f"{a.tag}_per_test_errors.csv", index=False)
    spec_rel = pathlib.Path(spectrum).name if pathlib.Path(spectrum).parent.resolve() == out.resolve() else str(spectrum)
    new_card = dict(name=a.tag, description=f"trained with scripts/train.py from {pathlib.Path(start).name}",
                    theta=th.tolist(), parameter_names=list(cb.PARAM_NAMES), rho=rho, spectrum=spec_rel,
                    train_doses=list(train), build_doses=list(build), biaxial_paths_trained=list(np_train),
                    ablate=list(ablate), fixed=list(fix), slope_held_at_bound=held, nsub=nsub, nq=64, bd_max=cb.BD_MAX,
                    j0_scale_386=j0s,
                    reference={k: res[k] for k in ("n_train", "chi2n_train", "chi2n_by_dose", "chi2_parts")})
    write_json(out/f"{a.tag}_params.json", new_card)
    print(f"[{a.tag}] end: chi2/n (train) {res['chi2n_train']:.4f}, {n_evals} evaluations, {res['wall_s']:.0f} s")
    for k, v in res["chi2n_by_dose"].items():
        print(f"  {k:22s} chi2/n {v['chi2n']:.4f} (n = {v['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
