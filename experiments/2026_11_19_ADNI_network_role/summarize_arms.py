"""Per-arm summary of the network-role study, plus the 11_04 W0 k4 study (same data / folds).

    python experiments/2026_11_19_ADNI_network_role/summarize_arms.py
"""
import glob
import json
import os

import numpy as np

HERE = os.environ.get("STUDY", os.path.dirname(os.path.abspath(__file__)))
REF = os.environ.get("REF", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026_11_04_ADNI_zsym_cvic", "W0", "k4", "journal.log"))


def read(journal):
    params, attrs, state = {}, {}, {}
    for line in open(journal):
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = j.get("trial_id")
        if j["op_code"] == 5:
            params.setdefault(t, {})[j["param_name"]] = j["param_value_internal"]
        elif j["op_code"] == 8:
            attrs.setdefault(t, {}).update(j["user_attr"])
        elif j["op_code"] == 6:
            state[t] = j.get("state")
    done = [t for t in attrs if state.get(t) == 1 and "cv_cvic" in attrs[t]]
    return [(t, params.get(t, {}), attrs[t]) for t in done]


def best_loglik(journal, cvic):
    """Per-subject held-out log densities of the trial whose cv_cvic is ``cvic``."""
    for f in sorted(glob.glob(os.path.join(os.path.dirname(journal), "trials", "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "cv_loglik" in z and abs(-2.0 * z["cv_loglik"].sum() - cvic) < 1e-3:
            return z["cv_loglik"]
    return None


def row(name, trials, base=None, journal=None):
    if not trials:
        return f"{name:18s} (no finished trials)"
    t, p, a = min(trials, key=lambda x: x[2]["cv_cvic"])
    paired = ""
    ll = best_loglik(journal, a["cv_cvic"]) if journal else None
    if base is not None and ll is not None:
        d = -2.0 * (ll - base)  # paired per-subject difference vs baseline
        paired = f"d={d.sum():+7.0f}+-{np.sqrt(d.size) * d.std(ddof=1):4.0f} "
    k = a.get("f_kkt", {})
    lam = " ".join(f"{n[7:] if n.startswith('lambda_') else n}={v:.3g}" for n, v in sorted(p.items()))
    return (f"{name:18s} n={len(trials):2d} {paired}cvic={a['cv_cvic']:10.0f} cv_lse={a['cv_lse']:.4f} "
            f"val_lse={a['val_lse']:.4f} sK={a['final_scalar_K']:.3f} f>=.01={a['n_f_active']:3d} "
            f"f<1e-8={a['n_f_zero']:3d} kap_act={a.get('n_kappa_active', -1):3d} "
            f"kkt_ok={k.get('active_frac_ok', np.nan):.2f} | {lam}")


if __name__ == "__main__":
    bj = os.path.join(HERE, "baseline", "k4", "journal.log")
    bt = read(bj)
    base = best_loglik(bj, min(a["cv_cvic"] for _, _, a in bt)) if bt else None
    print("d = paired cv_cvic difference vs the best baseline trial, +- SE over subjects")
    print(row("11_04 W0 k4 (ref)", read(REF), base, REF))
    for j in sorted(glob.glob(os.path.join(HERE, "*", "k4", "journal.log"))):
        arm = j.split(os.sep)[-3]
        if arm != "_smoke":
            print(row(arm, read(j), base, j))
