"""Discrepancy kernels: squared exponential against heavier-tailed and rougher alternatives on the SPX surface.

The discrepancy delta = a * s (vega per basis point) * g(z, maturity) has covariance a^2 (s s^T) * K, with
K = k(|z_i - z_j|) * (omega + (1 - omega) * 1[same maturity]). Until now k was the squared exponential. This script
compares five choices of k, for two mean models (Heston, and two-factor Heston with Kou jumps):
  se        exp(-r^2 / (2 l^2))
  rq        (1 + r^2 / (2 alpha l^2))^(-alpha), alpha estimated (a scale mixture of squared exponentials)
  matern52  (1 + sqrt5 r/l + 5 r^2 / (3 l^2)) exp(-sqrt5 r/l)
  matern32  (1 + sqrt3 r/l) exp(-sqrt3 r/l)
  exp       exp(-r/l)
For each pair it reports the joint maximum likelihood over the model and noise parameters (with AIC and BIC), the
leave-one-quote-out log predictive density at that optimum (Rasmussen and Williams, 2006, section 5.4.2), and a
leave-one-maturity-out comparison in which everything is refitted without the maturity and its nine quotes are predicted
from the model plus the Gaussian-process conditional mean. Likelihoods and gradients come from the JAX pricers of
misspecification_nuts.py; optimization is L-BFGS-B from several starts.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  fit       all kernels and both mean models (writes kernels.json)
  figures   comparison figures
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402
from scripts import misspecification_nuts as nuts  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.scipy.linalg import solve_triangular  # noqa: E402

EVIDENCE = nuts.ROOT / "2026-12-13" / "misspecification-kernels"
KERNELS = ("se", "rq", "matern52", "matern32", "exp")
KERNEL_LABELS = {"se": "squared exponential", "rq": "rational quadratic", "matern52": "Matern 5/2",
                 "matern32": "Matern 3/2", "exp": "exponential (Matern 1/2)"}
# Noise and discrepancy coordinates for maximum likelihood: log c, log a (bp), log ell, omega, log alpha (rq only).
NOISE_BOX = np.array([[np.log(.25), np.log(30.)], [np.log(1.), np.log(1000.)], [np.log(.02), np.log(5.)], [0., 1.]])
ALPHA_BOX = np.array([[np.log(.05), np.log(100.)]])


def correlation(kind, r, ell, alpha):
    x = r / ell
    if kind == "se":
        return jnp.exp(-.5 * x * x)
    if kind == "rq":
        return (1 + .5 * x * x / alpha) ** (-alpha)
    if kind == "matern52":
        return (1 + jnp.sqrt(5.) * x + 5. * x * x / 3) * jnp.exp(-jnp.sqrt(5.) * x)
    if kind == "matern32":
        return (1 + jnp.sqrt(3.) * x) * jnp.exp(-jnp.sqrt(3.) * x)
    if kind == "exp":
        return jnp.exp(-x)
    raise ValueError(kind)


class Problem:
    """Mean model, kernel and a subset of quotes; coordinates x = (model, log c, log a, log ell, omega[, log alpha])."""

    def __init__(self, mean_model, kind):
        self.mean_model, self.kind = mean_model, kind
        self.grid, d = nuts.Grid(), disc.design()
        self.s, self.b = jnp.asarray(d["vega_per_bp"]), jnp.asarray(d["half_spread"])
        self.r = jnp.asarray(np.abs(d["z"][:, None] - d["z"][None, :]))
        self.same = jnp.asarray((d["maturity_index"][:, None] == d["maturity_index"][None, :]).astype(float))
        self.maturity = d["maturity_index"]
        if mean_model == "heston":
            self.model_box = nuts.HESTON_BOX
            self.prices = lambda p: nuts.heston_prices(self.grid, p)
        else:
            self.model_box = nuts.TWOFACTOR_BOX[:14]
            self.prices = lambda p: nuts.twofactor_prices(self.grid, nuts.twofactor_physical(jnp.concatenate([p, jnp.zeros(4)])))
        self.m = len(self.model_box)
        self.box = np.vstack([self.model_box, NOISE_BOX] + ([ALPHA_BOX] if kind == "rq" else []))

    def covariance(self, x):
        m = self.m
        c, a, ell, omega = jnp.exp(x[m]), jnp.exp(x[m + 1]), jnp.exp(x[m + 2]), x[m + 3]
        alpha = jnp.exp(x[m + 4]) if self.kind == "rq" else 1.
        k = correlation(self.kind, self.r, ell, alpha) * (omega + (1 - omega) * self.same)
        return jnp.diag((c * self.b) ** 2) + a ** 2 * jnp.outer(self.s, self.s) * k + disc.JITTER * jnp.diag(self.b ** 2)

    def loglik(self, x, y, mask):
        """Log density of the quotes with mask 1. Masked-out quotes get unit variance and zero residual, so the
        determinant and quadratic form are those of the kept block; one compiled function serves every subset."""
        cov = self.covariance(x)
        cov = mask[:, None] * mask[None, :] * cov + jnp.diag(1. - mask)
        chol = jnp.linalg.cholesky(cov)
        w = solve_triangular(chol, mask * (y - self.prices(x[:self.m])), lower=True)
        return -.5 * w @ w - jnp.sum(jnp.log(jnp.diag(chol))) - .5 * jnp.sum(mask) * jnp.log(2 * jnp.pi)

    def fit(self, y, keep, starts):
        from scipy.optimize import minimize
        lo, hi = self.box[:, 0], self.box[:, 1]
        width = hi - lo
        unconstrained = bool(ARGS and ARGS.unconstrained)
        if not hasattr(self, "_value_and_grad"):
            if unconstrained:
                # x = lo + (hi - lo) * sigmoid(u): an alternative to the bounded search, with no active bounds.
                def loglik_u(u, y_, mask_):
                    return self.loglik(jnp.asarray(lo) + jnp.asarray(width) * jax.nn.sigmoid(u), y_, mask_)
                self._value_and_grad = jax.jit(jax.value_and_grad(loglik_u))
            else:
                self._value_and_grad = jax.jit(jax.value_and_grad(self.loglik))
        mask = np.zeros(63)
        mask[np.asarray(keep)] = 1.
        y, mask = jnp.asarray(y), jnp.asarray(mask)

        def objective(x):
            value, grad = self._value_and_grad(jnp.asarray(x), y, mask)
            value, grad = float(value), np.asarray(grad, float)
            if not np.isfinite(value) or not np.all(np.isfinite(grad)):
                return 1e10, np.zeros_like(x)
            return -value, -grad

        best = None
        options = {"maxiter": 3000, "maxfun": ARGS.maxfun if ARGS else 6000, "ftol": 1e-12, "gtol": 1e-6}
        for x0 in starts:
            if unconstrained:
                q = np.clip((x0 - lo) / width, 1e-4, 1 - 1e-4)
                res = minimize(objective, np.log(q) - np.log1p(-q), jac=True, method="L-BFGS-B", options=options)
                res.x = lo + width / (1 + np.exp(-res.x))
            else:
                x0 = np.clip(x0, lo + 1e-6 * width, hi - 1e-6 * width)
                res = minimize(objective, x0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=options)
            if best is None or res.fun < best.fun:
                best = res
        return best


def gp_predict(problem, x, y, train, test):
    """Predictive mean and covariance of y[test] given y[train]: model prices plus the GP conditional."""
    cov = np.asarray(problem.covariance(jnp.asarray(x)))
    mean = np.asarray(problem.prices(jnp.asarray(x[:problem.m])))
    s_tt, s_ht, s_hh = cov[np.ix_(train, train)], cov[np.ix_(test, train)], cov[np.ix_(test, test)]
    gain = np.linalg.solve(s_tt, s_ht.T).T
    return mean[test] + gain @ (y[train] - mean[train]), s_hh - gain @ s_ht.T, mean[test]


def loo_quotes(problem, x, y):
    cov = np.asarray(problem.covariance(jnp.asarray(x)))
    resid = y - np.asarray(problem.prices(jnp.asarray(x[:problem.m])))
    inv = np.linalg.inv(cov)
    var = 1 / np.diag(inv)
    err = (inv @ resid) * var       # y_i minus its leave-one-out predictive mean
    return float(np.sum(-.5 * np.log(2 * np.pi * var) - .5 * err ** 2 / var)), err


def gaussian_logpdf(y, mean, cov):
    chol = np.linalg.cholesky(cov)
    w = np.linalg.solve(chol, y - mean)
    return float(-.5 * w @ w - np.log(np.diag(chol)).sum() - .5 * len(y) * np.log(2 * np.pi))


def starting_points(problem, rng, previous=None):
    """The D2 maximum-likelihood region for Heston, the expansion fit for the two-factor model, plus random starts."""
    noise = np.array([np.log(1.), np.log(150.), np.log(.3), .9])
    if problem.mean_model == "heston":
        ls = dict(np.load(Path(ARGS.ablation_payload) / "least-squares-checks.npz"))
        model = [ls["market_theta_ls"]]
    else:
        fit = json.loads((nuts.ROOT / "2026-11-30" / "misspecification-expansion" / "fits.json").read_text())["fits"]["market"]["svj2"]["params"]
        model = [nuts.twofactor_sampled(list(fit.values()))]
        noise = np.array([np.log(.9), np.log(30.), np.log(.3), .4])
    starts = [np.r_[mm, noise, [np.log(1.)] if problem.kind == "rq" else []] for mm in model]
    if previous is not None:
        starts.append(np.r_[previous[:problem.m + 4], [np.log(1.)] if problem.kind == "rq" else []])
    for _ in range(ARGS.random_starts):
        x = starts[0].copy()
        x[problem.m:problem.m + 4] = rng.uniform(NOISE_BOX[:, 0], NOISE_BOX[:, 1])
        starts.append(x)
    for x in starts:   # move the starts inside capped noise and amplitude ranges
        x[problem.m] = np.clip(x[problem.m], NOISE_BOX[0, 0] + 1e-3, NOISE_BOX[0, 1] - 1e-3)
        x[problem.m + 1] = min(x[problem.m + 1], NOISE_BOX[1, 1] - 1e-3)
    return starts


def cmd_fit(args):
    out = Path(args.evidence)
    out.mkdir(parents=True, exist_ok=True)
    y = base.panel_observations()[args.case]
    b = disc.design()["half_spread"]
    results = {"format": "misspecification_kernels_v1", "case": args.case, "kernels": KERNEL_LABELS, "fits": {},
               "code_revision": base.git_revision(), "versions": base.versions()}
    path = out / f"kernels-{args.case}.json"
    if path.exists():
        results["fits"] = json.loads(path.read_text())["fits"]
    rng = np.random.default_rng(nuts.SEED + 5)
    if args.a_max:
        NOISE_BOX[1, 1] = np.log(args.a_max)
    if args.c_range:
        NOISE_BOX[0] = np.log(args.c_range)
    suffix = (f"/a<={args.a_max:g}" if args.a_max else "") + (f",c in [{args.c_range[0]:g},{args.c_range[1]:g}]" if args.c_range else "")
    for mean_model in args.models:
        se_full = None
        for kind in args.kernels:
            key = f"{mean_model}/{kind}{suffix}"
            if key in results["fits"] and not args.refit:
                se_full = np.asarray(results["fits"][key]["x"]) if kind == "se" else se_full
                continue
            started = time.time()
            problem = Problem(mean_model, kind)
            everything = np.arange(63)
            res = problem.fit(y, everything, starting_points(problem, rng, se_full))
            x = res.x
            se_full = x if kind == "se" else se_full
            n_params = len(x)
            loglik = -float(res.fun)
            loo, loo_err = loo_quotes(problem, x, y)
            prices = np.asarray(problem.prices(jnp.asarray(x[:problem.m])))
            folds = {}
            for j in range(7):
                test = np.flatnonzero(problem.maturity == j)
                train = np.flatnonzero(problem.maturity != j)
                fold = problem.fit(y, train, [x] + starting_points(problem, rng)[:1])
                mean, cov, model_only = gp_predict(problem, fold.x, y, train, test)
                folds[str(j)] = {"x": fold.x, "train_loglik": -float(fold.fun),
                                 "heldout_logpdf": gaussian_logpdf(y[test], mean, cov),
                                 "heldout_rms_gp_half_spreads": float(np.sqrt(np.mean(((y[test] - mean) / b[test]) ** 2))),
                                 "heldout_rms_model_only_half_spreads": float(np.sqrt(np.mean(((y[test] - model_only) / b[test]) ** 2)))}
            entry = {"x": x, "names": [*(disc.PHYSICAL if mean_model == "heston" else nuts.TWOFACTOR_NAMES[:14]),
                                       "log_c", "log_a", "log_ell", "omega"] + (["log_alpha"] if kind == "rq" else []),
                     "at_bound": [bool(v <= lo + 1e-3 * (hi - lo) or v >= hi - 1e-3 * (hi - lo)) for v, (lo, hi) in zip(x, problem.box)],
                     "optimizer": "L-BFGS-B on logit coordinates" if args.unconstrained else "bounded L-BFGS-B",
                     "noise_bounds": np.exp(NOISE_BOX[:2]),
                     "loglik": loglik, "n_params": n_params, "aic": 2 * n_params - 2 * loglik,
                     "bic": n_params * np.log(63) - 2 * loglik, "converged": bool(res.success), "message": str(res.message),
                     "c": float(np.exp(x[problem.m])), "a_bp": float(np.exp(x[problem.m + 1])), "ell": float(np.exp(x[problem.m + 2])),
                     "omega": float(x[problem.m + 3]), "alpha": float(np.exp(x[problem.m + 4])) if kind == "rq" else None,
                     "model_rms_half_spreads": float(np.sqrt(np.mean(((y - prices) / b) ** 2))),
                     "loo_quote_logpdf": loo, "loo_quote_rms_half_spreads": float(np.sqrt(np.mean((loo_err / b) ** 2))),
                     "lomo_logpdf": float(sum(f["heldout_logpdf"] for f in folds.values())),
                     "lomo_rms_gp_half_spreads": float(np.sqrt(np.mean([f["heldout_rms_gp_half_spreads"] ** 2 for f in folds.values()]))),
                     "lomo_rms_model_only_half_spreads": float(np.sqrt(np.mean([f["heldout_rms_model_only_half_spreads"] ** 2 for f in folds.values()]))),
                     "folds": folds, "seconds": time.time() - started}
            results["fits"][key] = entry
            base.write_json(path, results)
            print(key, {k: round(entry[k], 3) if isinstance(entry[k], float) else entry[k] for k in
                        ("loglik", "aic", "bic", "loo_quote_logpdf", "lomo_logpdf", "lomo_rms_gp_half_spreads", "a_bp", "ell", "omega", "alpha", "seconds")},
                  flush=True)


def cmd_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.evidence)
    fits = json.loads((out / f"kernels-{args.case}.json").read_text())["fits"]
    figures = out / "kernel-figures"
    figures.mkdir(parents=True, exist_ok=True)
    models = [m for m in ("heston", "twofactor") if f"{m}/se" in fits]
    metrics = (("loglik", "joint max log-likelihood"), ("loo_quote_logpdf", "leave-one-quote-out log density"),
               ("lomo_logpdf", "leave-one-maturity-out log density"))
    fig, axes = plt.subplots(len(models), 3, figsize=(13, 3.6 * len(models)), squeeze=False)
    colors = {"se": "#1f4e79", "rq": "#2e75b6", "matern52": "#9dc3e6", "matern32": "#c55a11", "exp": "#f4b183"}
    for i, model in enumerate(models):
        kinds = [k for k in KERNELS if f"{model}/{k}" in fits]
        for ax, (key, title) in zip(axes[i], metrics):
            ref = fits[f"{model}/se"][key]
            values = [fits[f"{model}/{k}"][key] - ref for k in kinds]
            ax.bar(range(len(kinds)), values, color=[colors[k] for k in kinds])
            ax.axhline(0, color="k", lw=.8)
            ax.set_xticks(range(len(kinds)), [KERNEL_LABELS[k].replace(" (Matern 1/2)", "") for k in kinds], rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{'Heston' if model == 'heston' else 'two-factor + jumps'}: {title}\n(difference from squared exponential)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / f"kernel-comparison-{args.case}.png", dpi=130)
    plt.close(fig)
    # Held-out maturities: RMS of the model-only and of the GP-conditional predictions, per maturity.
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4), squeeze=False)
    maturities = np.unique(disc.design()["maturity"])
    for ax, model in zip(axes[0], models):
        for kind in [k for k in KERNELS if f"{model}/{k}" in fits]:
            folds = fits[f"{model}/{kind}"]["folds"]
            ax.plot(maturities, [folds[str(j)]["heldout_rms_gp_half_spreads"] for j in range(7)], "o-", color=colors[kind],
                    label=f"{KERNEL_LABELS[kind]} (model + GP)")
        folds = fits[f"{model}/se"]["folds"]
        ax.plot(maturities, [folds[str(j)]["heldout_rms_model_only_half_spreads"] for j in range(7)], "k--",
                label="model part of the SE fit, without the GP")
        earlier = nuts.ROOT / "2026-11-30" / "misspecification-expansion" / "holdout.json"
        if earlier.exists():
            ls_folds = json.loads(earlier.read_text())["models"]["market"].get("heston" if model == "heston" else "svj2")
            if ls_folds:
                ax.plot(maturities, [f["heldout_rms_half_spreads"] for f in ls_folds["folds"]], ":", color="#7f7f7f", lw=2,
                        label="model alone, least squares (1 December)")
        ax.set_xscale("log")
        ax.set_xlabel("held-out maturity (years)")
        ax.set_ylabel("RMS error of held-out quotes (half-spreads)")
        ax.set_title("Heston" if model == "heston" else "two-factor Heston + jumps", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / f"heldout-maturities-{args.case}.png", dpi=130)
    plt.close(fig)


ARGS = None


def main():
    global ARGS
    nuts.enable_x64()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "figures"):
        p = sub.add_parser(name)
        p.set_defaults(maxfun=6000, unconstrained=False)
        p.add_argument("--evidence", default=str(EVIDENCE))
        p.add_argument("--case", default="market")
        p.add_argument("--ablation-payload", default="/home/claude/payloads/misspec-2026-11-29")
        if name == "fit":
            p.add_argument("--models", nargs="+", default=["heston", "twofactor"])
            p.add_argument("--kernels", nargs="+", default=list(KERNELS))
            p.add_argument("--random-starts", type=int, default=3)
            p.add_argument("--refit", action="store_true")
            p.add_argument("--a-max", type=float, default=0., help="cap on the discrepancy amplitude a (basis points)")
            p.add_argument("--maxfun", type=int, default=6000, help="evaluation limit of each L-BFGS-B run")
            p.add_argument("--c-range", type=float, nargs=2, default=None, help="bounds of the noise multiplier c")
            p.add_argument("--unconstrained", action="store_true", help="optimize logit coordinates instead of a bounded search")
    ARGS = parser.parse_args()
    {"fit": cmd_fit, "figures": cmd_figures}[ARGS.command](ARGS)


if __name__ == "__main__":
    main()
