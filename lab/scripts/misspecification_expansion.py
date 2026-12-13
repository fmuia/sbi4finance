"""Model expansion for the misspecification study: do richer models remove the structured SPX misfit?

The ablation found that the best Heston surface misses the SPX quotes by one smile-shaped curve in standardized
log-moneyness z = log(K/F)/sqrt(T), shared by all maturities. This script fits Heston and two expansions of it
to the 63 quotes by weighted least squares, with weights 1/b, and measures how much of that structure remains:

  rough Heston (El Euch and Rosenbaum, 2019). The variance has a fractional kernel with Hurst exponent H, and
      H = 1/2 is Heston. A rough variance makes the at-the-money skew grow like T^(H - 1/2) at short maturities.
      The characteristic function solves a fractional Riccati equation, here with the product-trapezoidal Adams
      rule (Diethelm, Ford and Freed, 2002); prices come from the Lewis formula, as in the 2609.31570
      reproduction.
  SVJ. Heston with Kou double-exponential jumps, the law of the known-truth benchmark, priced with the
      tutorial's control-variate Fourier pricer.

For each fit the script reports the residual diagnostics of the ablation (RMS in half-spreads, lag-1 correlation
along strikes, share of the residual in the 26 noise directions) and two likelihoods of the residual, with the
structural parameters held at the fit: i.i.d. noise c b eps, and the GP discrepancy model of
misspecification_discrepancy.py. The likelihood gap between the two measures the structure that remains.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  validate   compare the rough Heston pricer at H = 1/2 with the notebook's Heston pricer; convergence at H = 0.1
  fit        the fits, diagnostics and figures
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
from scipy.special import gamma as gamma_function

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402
from scripts import misspecification_benchmark as bench  # noqa: E402

HESTON_NAMES = ["initial_variance", "kappa", "theta", "vol_of_vol", "rho"]
HESTON_BOUNDS = np.array([[.005, .16], [.01, 10.], [.005, .2], [.05, 5.], [-.99, -.05]])
MODELS = {
    "heston": {"names": HESTON_NAMES, "bounds": HESTON_BOUNDS, "label": "Heston"},
    "rough": {"names": HESTON_NAMES + ["hurst"], "bounds": np.r_[HESTON_BOUNDS, [[.02, .5]]], "label": "rough Heston"},
    "svj": {"names": HESTON_NAMES + ["jump_intensity", "jump_up_probability", "jump_up_rate", "jump_down_rate"],
            "bounds": np.r_[HESTON_BOUNDS, [[.001, 20.], [.001, .999], [2., 500.], [.5, 500.]]],
            "label": "Heston + Kou jumps"},
    "svj2": {"names": HESTON_NAMES + [f"{name}_2" for name in HESTON_NAMES] + ["jump_intensity", "jump_up_probability",
                                                                              "jump_up_rate", "jump_down_rate"],
             "bounds": np.r_[HESTON_BOUNDS, [[1e-4, .16], [.01, 30.], [1e-4, .2], [.05, 5.], [-.99, .99]],
                             [[.001, 20.], [.001, .999], [2., 500.], [.5, 500.]]],
             "label": "two-factor Heston + jumps"},
}
N_STEPS, U_SCALE = 400, 80.
CASE_LABELS = {"market": "SPX quotes", "synthetic-market-like": "synthetic control (Heston data)"}
CASE_COLORS = {"market": "#1f4e79", "synthetic-market-like": "#b0b0b0"}


def _trap_weights(beta, n):
    j = np.arange(n + 1, dtype=float)
    w = np.empty(n + 1)
    w[0] = (n - 1) ** (beta + 1) - (n - 1 - beta) * n ** beta
    m = n - j[1:n]
    w[1:n] = (m + 1) ** (beta + 1) + (m - 1) ** (beta + 1) - 2 * m ** (beta + 1)
    w[n] = 1.0
    return w


def rough_heston_logcf(a, T, kappa, theta, nu, rho, v0, hurst, n):
    """log E[exp(i a log(S_T/F))] under the forward measure, for a complex array a, with n time steps."""
    a = np.asarray(a, dtype=complex)
    alpha = hurst + .5
    dt = T / n
    f0, f1, f2 = -.5 * (a * a + 1j * a), 1j * a * rho * nu - kappa, .5 * nu * nu
    F = lambda h: f0 + f1 * h + f2 * h * h  # noqa: E731
    c = dt ** alpha / gamma_function(alpha + 2)
    m = np.arange(1, n + 1, dtype=float)
    cm = (m + 1) ** (alpha + 1) + (m - 1) ** (alpha + 1) - 2 * m ** (alpha + 1)
    Fh = np.empty((n + 1, a.size), dtype=complex)
    Fh[0] = F(np.zeros(a.size, dtype=complex))
    b = 1.0 - c * f1
    for k in range(n):
        known = (k ** (alpha + 1) - (k - alpha) * (k + 1) ** alpha) * Fh[0]
        if k >= 1:
            known = known + cm[:k][::-1] @ Fh[1:k + 1]
        q = c * known + c * f0
        root = np.sqrt(b * b - 4.0 * c * f2 * q)
        root = np.where((b.real * root.real + b.imag * root.imag) < 0, -root, root)
        Fh[k + 1] = F(2.0 * q / (b + root))
    w1 = _trap_weights(1.0, n) * dt / 2.0
    wa = _trap_weights(1.0 + alpha, n) * dt ** (1 + alpha) / gamma_function(3 + alpha)
    return kappa * theta * (wa @ Fh) + v0 * (w1 @ Fh)


def gl_panels(u_max, nodes_per_panel=24, first=1.0):
    edges = [0.0, first]
    while edges[-1] < u_max:
        edges.append(min(2 * edges[-1], u_max))
    x, w = np.polynomial.legendre.leggauss(nodes_per_panel)
    nodes = [0.5 * (hi - lo) * x + 0.5 * (hi + lo) for lo, hi in zip(edges[:-1], edges[1:])]
    weights = [0.5 * (hi - lo) * w for lo, hi in zip(edges[:-1], edges[1:])]
    return np.concatenate(nodes), np.concatenate(weights)


def rough_prices(params, n_steps=N_STEPS, u_scale=U_SCALE):
    """Prices of the 63 SPX quotes. The cutoff u_scale / sqrt(T) keeps the truncation comparable across maturities."""
    records = base.read_task()["records"]
    F, K, D, T = (np.asarray(records[k], float) for k in ("forward", "strike", "discount", "maturity"))
    put = np.asarray(records["option_type"]) == "put"
    v0, kappa, theta, nu, rho, hurst = params
    out = np.empty(63)
    for t in np.unique(T):
        idx = np.flatnonzero(T == t)
        u, w = gl_panels(u_scale / np.sqrt(t))
        phi = np.exp(rough_heston_logcf(u - .5j, t, kappa, theta, nu, rho, v0, hurst, n_steps))
        f, k = F[idx], K[idx]
        integrand = (np.exp(1j * np.outer(np.log(f / k), u)) * phi[None, :]).real / (u * u + .25)[None, :]
        call = f - np.sqrt(f * k) / np.pi * (integrand @ w)
        out[idx] = D[idx] * np.where(put[idx], call - f + k, call)
    return out


def double_heston_prices(params, u_scale=U_SCALE):
    """Two independent Heston variance factors (Christoffersen, Heston and Jacobs, 2009) plus Kou jumps: the
    characteristic function is the product of the factors' functions; prices from the Lewis formula."""
    from sbi4f_tutorial.heston_options import model as heston_model
    records = base.read_task()["records"]
    F, K, D, T = (np.asarray(records[k], float) for k in ("forward", "strike", "discount", "maturity"))
    put = np.asarray(records["option_type"]) == "put"
    v1, k1, t1, n1, r1, v2, k2, t2, n2, r2, lam, p, up, down = params
    jumps = dict(jump_up_probability=p, jump_up_rate=up, jump_down_rate=down)
    first = dict(kappa=k1, theta=t1, vol_of_vol=n1, rho=r1, jump_intensity=lam, **jumps)
    second = dict(kappa=k2, theta=t2, vol_of_vol=n2, rho=r2, jump_intensity=0., **jumps)
    out = np.empty(len(F))
    for t in np.unique(T):
        idx = np.flatnonzero(T == t)
        u, w = gl_panels(u_scale / np.sqrt(t))
        phi = (heston_model.characteristic_function(u - .5j, t, first, v1)
               * heston_model.characteristic_function(u - .5j, t, second, v2))
        f, k = F[idx], K[idx]
        integrand = (np.exp(1j * np.outer(np.log(f / k), u)) * phi[None, :]).real / (u * u + .25)[None, :]
        call = f - np.sqrt(f * k) / np.pi * (integrand @ w)
        out[idx] = D[idx] * np.where(put[idx], call - f + k, call)
    return out


def model_prices(model, params, pilot):
    if model == "heston":
        return pilot.prices(np.r_[params, 1.0])
    if model == "rough":
        return rough_prices(params)
    if model == "svj2":
        return double_heston_prices(params)
    return bench.svj_prices(params[:5], params[5:])


def cmd_validate(args):
    pilot = base.make_pilot("wide")
    b = base.half_spread()
    theta = dict(np.load(Path(args.ablation_payload) / "least-squares-checks.npz"))["market_theta_ls"]
    reference = pilot.prices(np.r_[theta, 1.0])
    rows = []
    for n_steps in (100, 200, 400):
        for u_scale in (40., 80.):
            started = time.time()
            prices = rough_prices(np.r_[theta, .5], n_steps, u_scale)
            rows.append({"n_steps": n_steps, "u_scale": u_scale, "seconds": time.time() - started,
                         "max_abs_error_half_spreads": float(np.max(np.abs(prices - reference) / b))})
            print(rows[-1], flush=True)
    rough = np.r_[theta, .1]
    fine = rough_prices(rough, 800, 80.)
    convergence = [{"n_steps": n, "max_abs_change_vs_800_half_spreads":
                    float(np.max(np.abs(rough_prices(rough, n, 80.) - fine) / b))} for n in (100, 200, 400)]
    print(convergence, flush=True)
    base.write_json(Path(args.evidence) / "validation.json",
                    {"heston_limit": rows, "rough_convergence_at_H_0.1": convergence, "theta": theta,
                     "chosen": {"n_steps": N_STEPS, "u_scale": U_SCALE}, "versions": base.versions()})


def weighted_fit(price_fn, y, b, starts, bounds, max_nfev):
    from scipy.optimize import least_squares

    def residual(p):
        try:
            r = (y - price_fn(p)) / b
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return np.full(63, 1e3)
        return r if np.all(np.isfinite(r)) else np.full(63, 1e3)

    lower, upper = bounds[:, 0], bounds[:, 1]
    best, tried = None, []
    for start in starts:
        res = least_squares(residual, np.clip(start, lower + 1e-6, upper - 1e-6), bounds=(lower, upper),
                            x_scale=upper - lower, max_nfev=max_nfev)
        tried.append({"start": np.asarray(start, float), "end": res.x, "rms": float(np.sqrt(np.mean(res.fun ** 2))),
                      "nfev": int(res.nfev), "status": int(res.status)})
        print("  start", np.round(start, 3).tolist(), "->", np.round(res.x, 4).tolist(), "rms", round(tried[-1]["rms"], 3),
              flush=True)
        best = res if best is None or res.cost < best.cost else best
    return best, tried


def residual_likelihoods(residual_price):
    """Log-likelihoods of a price residual under i.i.d. noise c b eps and under the GP discrepancy model, each at its
    maximum over the noise parameters, with the structural parameters held fixed."""
    from scipy import optimize
    d = disc.design()
    b = d["half_spread"]
    c_iid = float(np.sqrt(np.mean((residual_price / b) ** 2)))
    iid = disc.gaussian_loglik(residual_price, 0., np.diag((c_iid * b) ** 2))

    def nll(x):
        try:
            cov = disc.covariance(np.exp(x[0]), np.exp(x[1]), np.exp(x[2]), 1 / (1 + np.exp(-x[3])))
            return -disc.gaussian_loglik(residual_price, 0., cov)
        except np.linalg.LinAlgError:
            return 1e12

    best = None
    for start in ([np.log(c_iid), np.log(50.), np.log(.3), 0.], [0., np.log(50.), np.log(.15), 2.],
                  [0., np.log(200.), np.log(1.), -2.], [0., np.log(5.), np.log(.5), 0.]):
        res = optimize.minimize(nll, start, method="Powell", options={"maxfev": 6000, "xtol": 1e-6, "ftol": 1e-9})
        best = res if best is None or res.fun < best.fun else best
    x = best.x
    return {"iid": {"log_lik": iid, "c": c_iid},
            "discrepancy": {"log_lik": -best.fun, "c": float(np.exp(x[0])), "a_bp": float(np.exp(x[1])),
                            "ell": float(np.exp(x[2])), "omega": float(1 / (1 + np.exp(-x[3])))},
            "gain": -best.fun - iid}


def joint_discrepancy(model, fit_x, likelihood, y, pilot, bounds, maxfev):
    """Maximum of the GP-discrepancy log-likelihood over the structural and the noise parameters together, started
    from the least-squares fit and the residual-only maximum."""
    from scipy import optimize
    n = len(fit_x)

    def nll(x):
        theta = x[:n]
        if np.any(theta <= bounds[:, 0]) or np.any(theta >= bounds[:, 1]):
            return 1e12
        try:
            cov = disc.covariance(np.exp(x[n]), np.exp(x[n + 1]), np.exp(x[n + 2]), 1 / (1 + np.exp(-x[n + 3])))
            return -disc.gaussian_loglik(y, model_prices(model, theta, pilot), cov)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e12

    g = likelihood["discrepancy"]
    omega = min(max(g["omega"], 1e-4), 1 - 1e-4)
    start = np.r_[np.clip(fit_x, bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6), np.log(g["c"]), np.log(g["a_bp"]),
                  np.log(g["ell"]), np.log(omega / (1 - omega))]
    res = optimize.minimize(nll, start, method="Powell", options={"maxfev": maxfev, "xtol": 1e-6, "ftol": 1e-9})
    x = res.x
    return {"log_lik": float(-res.fun), "params": x[:n].tolist(), "c": float(np.exp(x[n])), "a_bp": float(np.exp(x[n + 1])),
            "ell": float(np.exp(x[n + 2])), "omega": float(1 / (1 + np.exp(-x[n + 3]))), "nfev": int(res.nfev),
            "stopped_at_maxfev": bool(res.nfev >= maxfev)}


def cmd_fit(args):
    pilot = base.make_pilot("wide")
    b = base.half_spread()
    d = disc.design()
    observations = base.panel_observations()
    ls = dict(np.load(Path(args.ablation_payload) / "least-squares-checks.npz"))
    noise_dirs = disc._noise_directions(args.ablation_payload)
    order = [np.flatnonzero(d["maturity"] == t)[np.argsort(d["z"][d["maturity"] == t])] for t in np.unique(d["maturity"])]
    out = Path(args.evidence)
    previous = json.loads((out / "fits.json").read_text()) if (out / "fits.json").exists() else None
    results = {"format": "misspecification_model_expansion_v1", "model_note": __doc__.split("Run from")[0].strip(),
               "rough_pricer": {"n_steps": N_STEPS, "u_scale": U_SCALE}, "svj_pricer": {"nodes": bench.NODES,
               "cutoff": bench.CUTOFF}, "bounds": {m: dict(zip(spec["names"], spec["bounds"].tolist()))
                                                 for m, spec in MODELS.items()}, "fits": {}}
    if previous is not None:
        results["fits"] = previous["fits"]

    def diagnostics(residual):
        projection = residual @ noise_dirs
        return {"rms_half_spreads": float(np.sqrt(np.mean(residual ** 2))),
                "lag1": float(np.mean([np.corrcoef(residual[idx][:-1], residual[idx][1:])[0, 1] for idx in order])),
                "share_in_noise_directions": float(np.sum(projection ** 2) / np.sum(residual ** 2))}

    for case in args.cases:
        y = observations[case]
        theta_h = ls[f"{case}_theta_ls"]
        starts = {
            "heston": [theta_h, [.02, 1., .04, .6, -.7]],
            "rough": [np.r_[theta_h, .5], np.r_[theta_h, .1], [.02, .3, .05, .3, -.7, .1], [.02, 1., .04, .6, -.7, .05]],
            "svj": [np.r_[theta_h, .5, .2, 30., 10.], np.r_[theta_h, 2., .3, 40., 20.], [.02, 2., .04, 1., -.7, .2, .1, 25., 5.],
                    [.03, 4., .05, 1.5, -.6, 5., .4, 60., 30.], [.02, 1., .04, .6, -.7, 1., .2, 50., 8.]],
        }
        svj = results["fits"][case].get("svj", {}).get("params")
        svj = np.array(list(svj.values())) if svj else np.r_[theta_h, .5, .2, 30., 10.]
        starts["svj2"] = [np.r_[svj[:5] * [.6, 1, .6, 1, 1], .01, 10., .01, 1., -.9, svj[5:]],
                          np.r_[svj[:5] * [.5, 1, .5, 1, 1], .012, .5, .02, .5, -.5, svj[5:]],
                          np.r_[.015, 3., .02, 1.2, -.7, .01, .3, .03, .4, -.3, .5, .3, 30., 8.]]
        results["fits"].setdefault(case, {})
        for model in args.models:
            spec = MODELS[model]
            print(case, model, flush=True)
            started = time.time()
            fit, tried = weighted_fit(lambda p: model_prices(model, p, pilot), y, b, starts[model], spec["bounds"],
                                      args.max_nfev)
            residual = fit.fun
            at_bound = [name for name, value, (lo, hi) in zip(spec["names"], fit.x, spec["bounds"])
                        if min(value - lo, hi - value) < 1e-4 * (hi - lo)]
            likelihood = residual_likelihoods(residual * b)
            joint = joint_discrepancy(model, fit.x, likelihood, y, pilot, spec["bounds"], args.joint_maxfev)
            entry = {"params": dict(zip(spec["names"], fit.x.tolist())), "at_bound": at_bound, **diagnostics(residual),
                     "likelihood": likelihood,
                     "maximum_log_likelihood": {"iid": likelihood["iid"]["log_lik"], "discrepancy": joint["log_lik"],
                                                "parameters_iid": len(spec["names"]) + 1,
                                                "parameters_discrepancy": len(spec["names"]) + 4},
                     "joint_discrepancy_fit": joint, "starts": tried, "seconds": time.time() - started,
                     "residual_half_spreads": residual, "residual_bp": residual * b / d["vega_per_bp"]}
            results["fits"][case][model] = entry
            print(case, model, {k: entry[k] for k in ("rms_half_spreads", "lag1", "share_in_noise_directions")},
                  "gain", round(entry["likelihood"]["gain"], 2), "joint", round(joint["log_lik"], 2), "iid",
                  round(likelihood["iid"]["log_lik"], 2), "at bound", at_bound, f"({time.time() - started:.0f}s)", flush=True)
            base.write_json(out / "fits.json", results)
    figures(results, out, d)


def figures(results, out, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out / "expansion-figures"
    folder.mkdir(exist_ok=True)
    cmap = plt.get_cmap("viridis")
    unique_t = np.unique(d["maturity"])
    market = results["fits"].get("market", {})
    models = [m for m in MODELS if m in market]
    if models:
        fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.3), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, model in zip(axes, models):
            fit = market[model]
            residual = np.asarray(fit["residual_bp"])
            for k, t in enumerate(unique_t):
                idx = np.flatnonzero(d["maturity"] == t)
                idx = idx[np.argsort(d["z"][idx])]
                ax.plot(d["z"][idx], residual[idx], "o-", ms=3, lw=1, color=cmap(k / (len(unique_t) - 1)),
                        label=f"T = {t:.3f}")
            ax.axhline(0, color="black", lw=.8)
            extra = f", H = {fit['params']['hurst']:.2f}" if model == "rough" else ""
            ax.set(xlabel="standardized log-moneyness $z$",
                   title=f"{MODELS[model]['label']}{extra}\nRMS {fit['rms_half_spreads']:.1f} half-spreads, "
                         f"lag-1 {fit['lag1']:.2f}")
        axes[0].set_ylabel("residual (bp of implied volatility)")
        axes[0].legend(fontsize=7, ncol=2)
        fig.suptitle("SPX residuals after weighted least squares", y=1.0)
        fig.tight_layout()
        fig.savefig(folder / "spx-residuals-by-model.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    cases = list(results["fits"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = .8 / max(len(cases), 1)
    for j, case in enumerate(cases):
        fits = results["fits"][case]
        present = [m for m in MODELS if m in fits]
        x = np.arange(len(present)) + (j - (len(cases) - 1) / 2) * width
        style = {"label": CASE_LABELS.get(case, case), "color": CASE_COLORS.get(case, "#888888")}
        axes[0].bar(x, [fits[m]["rms_half_spreads"] for m in present], width, **style)
        bars = axes[1].bar(x, [fits[m]["likelihood"]["gain"] for m in present], width, **style)
        if case == "market":
            for bar, m in zip(bars, present):
                g = fits[m]["likelihood"]["discrepancy"]
                axes[1].annotate(f"a = {g['a_bp']:.0f} bp\n$\\omega$ = {g['omega']:.2f}",
                                 (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=8)
    for ax in axes:
        ax.set_xticks(np.arange(len(MODELS)), [spec["label"] for spec in MODELS.values()])
    axes[0].set(ylabel="RMS residual (half-spreads)", title="Misfit after weighted least squares")
    top = max(f["likelihood"]["gain"] for fits in results["fits"].values() for f in fits.values())
    axes[1].set(ylabel="log-likelihood gain over i.i.d. noise", ylim=(0, 1.3 * top),
                title="Structure left in the residual: gain of the GP discrepancy\n(model parameters held at the fit)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "expansion-summary.png", dpi=130)
    plt.close(fig)


def cmd_holdout(args):
    """Leave one maturity out: fit each model to the other six maturities and price the held-out one."""
    pilot = base.make_pilot("wide")
    b = base.half_spread()
    out = Path(args.evidence)
    fits = json.loads((out / "fits.json").read_text())["fits"]
    T = np.asarray(base.read_task()["records"]["maturity"], float)
    maturities = np.unique(T)
    results = {"format": "misspecification_holdout_v1", "maturities": maturities, "models": {}}
    for case in args.cases:
        y = base.panel_observations()[case]
        results["models"][case] = {}
        for model in args.models:
            spec = MODELS[model]
            full = np.array(list(fits[case][model]["params"].values()))
            others = [np.array(start["start"]) for start in fits[case][model]["starts"]]
            folds = []
            started = time.time()
            for t in maturities:
                train = T != t
                best = None
                for start in [full] + others[:args.extra_starts]:
                    from scipy.optimize import least_squares
                    lower, upper = spec["bounds"][:, 0], spec["bounds"][:, 1]

                    def residual(params):
                        try:
                            r = (y - model_prices(model, params, pilot)) / b
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                            return np.full(int(train.sum()), 1e3)
                        return r[train] if np.all(np.isfinite(r)) else np.full(int(train.sum()), 1e3)

                    res = least_squares(residual, np.clip(start, lower + 1e-6, upper - 1e-6), bounds=(lower, upper),
                                        x_scale=upper - lower, max_nfev=args.max_nfev)
                    best = res if best is None or res.cost < best.cost else best
                held = ((y - model_prices(model, best.x, pilot)) / b)[~train]
                folds.append({"maturity": float(t), "train_rms_half_spreads": float(np.sqrt(np.mean(best.fun ** 2))),
                              "heldout_rms_half_spreads": float(np.sqrt(np.mean(held ** 2))), "heldout_residual": held})
                print(case, model, f"T={t:.3f}", "train", round(folds[-1]["train_rms_half_spreads"], 2), "held out",
                      round(folds[-1]["heldout_rms_half_spreads"], 2), flush=True)
            pooled = np.concatenate([f["heldout_residual"] for f in folds])
            results["models"][case][model] = {"folds": folds, "pooled_heldout_rms_half_spreads": float(np.sqrt(np.mean(pooled ** 2))),
                                              "parameters": len(spec["names"]), "seconds": time.time() - started}
            print(case, model, "pooled held-out RMS", round(results["models"][case][model]["pooled_heldout_rms_half_spreads"], 2), flush=True)
            base.write_json(out / "holdout.json", results)
    holdout_figure(out)


def holdout_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    results = json.loads((out / "holdout.json").read_text())
    fits = json.loads((out / "fits.json").read_text())["fits"]
    market = dict(results["models"]["market"])
    models = [m for m in ("heston", "svj", "svj2") if m in market]
    maturities = np.asarray(results["maturities"], float)
    colors = {"heston": "#b0b0b0", "svj": "#6baed6", "svj2": "#1f4e79", "rbergomi-jumps": "#c55a11"}
    labels = {m: MODELS[m]["label"] for m in models}
    counts = {m: len(MODELS[m]["names"]) for m in models}
    in_sample = {m: fits["market"][m]["rms_half_spreads"] for m in models}
    rough = out / "rbergomi-holdout.json"   # written by misspecification_rbergomi.py holdout
    if rough.exists():
        rb = json.loads(rough.read_text())
        if len(rb["folds"]) == len(maturities):
            market["rbergomi-jumps"] = {"folds": [rb["folds"][str(k)] for k in range(len(maturities))],
                                        "pooled_heldout_rms_half_spreads": rb["pooled_heldout_rms_half_spreads"]}
            models.append("rbergomi-jumps")
            labels["rbergomi-jumps"] = "rough Bergomi + jumps"
            counts["rbergomi-jumps"] = len(rb["folds"]["0"]["params"])
            in_sample["rbergomi-jumps"] = json.loads((out / "rbergomi-fits.json").read_text())["fits"]["market"]["rbergomi-jumps"]["rms_half_spreads"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    width = .8 / len(models)
    for j, model in enumerate(models):
        held = [f["heldout_rms_half_spreads"] for f in market[model]["folds"]]
        axes[0].bar(np.arange(len(maturities)) + (j - (len(models) - 1) / 2) * width, held, width, color=colors[model],
                    label=labels[model])
    axes[0].set_xticks(np.arange(len(maturities)), [f"{t:.3f}" for t in maturities])
    axes[0].set(xlabel="held-out maturity (years)", ylabel="RMS error on the held-out quotes (half-spreads)",
                title="Leave one maturity out: fit on six maturities, price the seventh")
    axes[0].legend(fontsize=8, ncol=2, loc="upper center")
    x = np.arange(len(models))
    axes[1].bar(x - .2, [in_sample[m] for m in models], .4, color="#b0b0b0", label="in sample (all quotes)")
    axes[1].bar(x + .2, [market[m]["pooled_heldout_rms_half_spreads"] for m in models], .4, color="#1f4e79",
                label="held out, pooled over the seven folds")
    axes[1].set_xticks(x, [labels[m].replace(" + ", "\n+ ") + f"\n({counts[m]} parameters)" for m in models], fontsize=7)
    axes[1].set(ylabel="RMS error (half-spreads)", title="In sample against held out")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    (out / "expansion-figures").mkdir(exist_ok=True)
    fig.savefig(out / "expansion-figures" / "holdout-by-maturity.png", dpi=130)
    plt.close(fig)


def cmd_figures(args):
    figures(json.loads((Path(args.evidence) / "fits.json").read_text()), Path(args.evidence), disc.design())
    if (Path(args.evidence) / "holdout.json").exists():
        holdout_figure(args.evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "fit", "figures", "holdout"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", required=True)
        p.add_argument("--ablation-payload", default="/home/claude/payloads/misspec-2026-11-29")
        if name == "fit":
            p.add_argument("--cases", nargs="+", default=["market", "synthetic-market-like"])
            p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
            p.add_argument("--max-nfev", type=int, default=200)
            p.add_argument("--joint-maxfev", type=int, default=4000)
        if name == "holdout":
            p.add_argument("--cases", nargs="+", default=["market"])
            p.add_argument("--models", nargs="+", default=["heston", "svj", "svj2"], choices=list(MODELS))
            p.add_argument("--extra-starts", type=int, default=1)
            p.add_argument("--max-nfev", type=int, default=200)
    args = parser.parse_args()
    Path(args.evidence).mkdir(parents=True, exist_ok=True)
    {"validate": cmd_validate, "fit": cmd_fit, "figures": cmd_figures, "holdout": cmd_holdout}[args.command](args)


if __name__ == "__main__":
    main()
