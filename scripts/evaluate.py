"""
Evaluate a calibrated model on every test (no optimisation).

    python scripts/evaluate.py --model model_579 --data <data folder> [--out results] [--threads 4]

--model: a model card of params/ (four_dose_model, model_579, holdout_386_model) or a path to a card. The settings of
the card (doses built and trained, spectrum, rho, biaxial paths, ablations) define the problem. Writes
<out>/<name>_result.json (chi2/n of the training set, per dose and per test, parameters, lagging shares, biaxial
summary at 579 klx.s), <name>_curves.csv (model and data curves) and <name>_per_test_errors.csv, and compares
chi2n_train and every chi2 part with the reference stored in the card (PASS if the largest relative difference is at
most --tol).
"""
import argparse
import pathlib
import sys
import time

from _common import cb, load_model_card, build_problem, relative_differences, write_json, torch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_579")
    ap.add_argument("--data", required=True, help="folder with the test data files (data/README.md)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    card = load_model_card(a.model)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    J = build_problem(a.data, tuple(card["build_doses"]), card["spectrum_path"], card["rho"], card["nsub"], card["nq"],
                      card["biaxial_paths_trained"], card.get("j0_scale_386", 1.0))
    th = cb.apply_settings(torch.tensor(card["theta"], dtype=torch.float64), ablate=tuple(card.get("ablate", ())))
    res, cv, pte = cb.evaluate(J, th, tuple(card["train_doses"]), tuple(card["build_doses"]))
    res.update(model=card["name"], rho=card["rho"], spectrum=card["spectrum"], train=card["train_doses"],
               built=card["build_doses"], biaxial_paths_trained=card["biaxial_paths_trained"],
               ablate=card.get("ablate", []), wall_s=time.time() - t0)
    write_json(out/f"{card['name']}_result.json", res)
    cv.to_csv(out/f"{card['name']}_curves.csv", index=False)
    pte.to_csv(out/f"{card['name']}_per_test_errors.csv", index=False)
    print(f"[{card['name']}] chi2/n (train) {res['chi2n_train']:.6f} (n = {res['n_train']}), {res['wall_s']:.0f} s")
    for k, v in res["chi2n_by_dose"].items():
        print(f"  {k:22s} chi2/n {v['chi2n']:.4f} (n = {v['n']})")
    for path, v in res["biaxial_579"].items():
        pe = f", path effect {100*v['path_effect_model']:+.1f} %" if "path_effect_model" in v else ""
        print(f"  biaxial {path:13s} cycle 49: {v['model_N49']:.4f} %{pe}, residual after 3600 s {v['model_residual_3600']:.4f} %")
    ref = card.get("reference")
    if ref:
        rel, missing = relative_differences(res, ref)
        worst = max(rel, key=rel.get)
        ok = rel[worst] <= a.tol and not missing and res["n_train"] == ref["n_train"]
        print(f"against the card's reference: n_train {res['n_train']} / {ref['n_train']}, {len(rel) - 1} chi2 parts, "
              f"largest relative difference {rel[worst]:.3e} ({worst}){', missing ' + str(missing) if missing else ''}: "
              f"{'PASS' if ok else 'FAIL'}")
        write_json(out/f"{card['name']}_check.json", dict(relative_differences=rel, missing=missing, max=rel[worst],
                                                          worst=worst, tol=a.tol, passed=ok))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
