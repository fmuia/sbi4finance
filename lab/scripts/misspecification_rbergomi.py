"""Rough Bergomi for the misspecification study: does it remove the structured SPX misfit?

The model expansion (misspecification_expansion.py) found that rough Heston leaves the SPX misfit almost intact,
while Heston with Kou jumps removes most of it. Rough Bergomi (Bayer, Friz and Gatheral, 2016) is the other
standard rough-volatility model. It differs from rough Heston in two ways: the variance is lognormal in the
driving Volterra process, which gives more curvature in the wings, and its forward-variance curve fits the term
structure of the variance level.

    v_t = xi_0(t) exp(eta Y_t - eta^2 t^{2H} / 2),   Y_t = sqrt(2H) int_0^t (t - s)^{H - 1/2} dW_s,
    dS_t / S_t = sqrt(v_t) (rho dW_t + sqrt(1 - rho^2) dW_t^perp)   (+ independent Kou jumps, compensated).

Y is simulated with the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017) with kappa = 1, on 200 steps per
maturity. Prices use conditional Monte Carlo (Romano and Touzi, 1997): given the path of W, log S_T is Gaussian
with variance (1 - rho^2) int v dt, so each path contributes a Black-Scholes price. With jumps, the path average
of the conditional characteristic function is inverted with the Lewis formula. The standard normals are fixed
(common random numbers, antithetic pairs), so the prices are smooth in the parameters and least squares works.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  validate   checks of the pricer: Var(Y_t) = t^{2H}, eta = 0 against Black-Scholes, the martingale, the two pricing
             routes against each other, step and path convergence, and the jump factor against the tutorial pricer
  fit        weighted least squares of rough Bergomi (flat and curve forward variance, and with jumps) to the
             SPX quotes and the synthetic control, with the residual diagnostics of the model expansion
  figures    redraw the figures from rbergomi-fits.json and fits.json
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
from scipy.signal import fftconvolve
from scipy.special import ndtr

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402
from scripts import misspecification_expansion as ex  # noqa: E402

SEED = base.SEED + 11
N_PATHS, STEPS = 2 ** 14, 200
XI_BOUNDS = [.002, .2]
ROUGH = {"names": ["hurst", "eta", "rho"], "bounds": [[.02, .5], [.1, 6.], [-.999, -.05]]}
JUMPS = {"names": ["jump_intensity", "jump_up_probability", "jump_up_rate", "jump_down_rate"],
         "bounds": [[.001, 20.], [.001, .999], [2., 500.], [.5, 500.]]}


def model_spec(model, n_maturities=7):
    names, bounds = list(ROUGH["names"]), list(ROUGH["bounds"])
    if model == "rbergomi-flat":
        names, bounds = names + ["xi"], bounds + [XI_BOUNDS]
    else:
        names += [f"xi_{j + 1}" for j in range(n_maturities)]
        bounds += [XI_BOUNDS] * n_maturities
    if model == "rbergomi-jumps":
        names, bounds = names + JUMPS["names"], bounds + JUMPS["bounds"]
    return {"names": names, "bounds": np.array(bounds, float)}


LABELS = {"heston": "Heston", "rough": "rough Heston", "svj": "Heston + jumps", "svj2": "two-factor Heston + jumps", "rbergomi-flat": "rough Bergomi, flat $\\xi_0$",
          "rbergomi": "rough Bergomi, $\\xi_0$ curve", "rbergomi-jumps": "rough Bergomi + jumps"}


QMC_BLOCKS = 8
CHECK_PATHS, CHECK_STEPS = 2 ** 15, 400


def qmc_normals(n_paths, steps, seed, blocks=None):
    """Standard normals from independently scrambled Sobol points: `blocks` randomizations of n_paths / blocks
    points each, stacked, in 2 * steps dimensions (path coordinates first, then the hybrid-scheme coordinates)."""
    from scipy.stats import norm, qmc
    blocks = blocks or QMC_BLOCKS
    per_block = n_paths // blocks
    out = []
    for r in range(blocks):
        points = qmc.Sobol(d=2 * steps, scramble=True, seed=seed + r).random(per_block)
        out.append(norm.ppf(np.clip(points, 1e-12, 1 - 1e-12)))
    z = np.concatenate(out)
    return np.stack([z[:, :steps], z[:, steps:]])


_PCA = {}


def pca_matrix(steps):
    """A with A A^T = min(i, j) on 1..steps, columns ordered by decreasing variance."""
    if steps not in _PCA:
        grid = np.arange(1, steps + 1, dtype=float)
        values, vectors = np.linalg.eigh(np.minimum.outer(grid, grid))
        order = np.argsort(values)[::-1]
        _PCA[steps] = vectors[:, order] * np.sqrt(values[order])[None, :]
    return _PCA[steps]


def _b(k, a):
    return ((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a)


class RoughBergomi:
    """Prices of the 63 SPX quotes under rough Bergomi, with fixed random numbers."""

    def __init__(self, n_paths=N_PATHS, steps=STEPS, seed=SEED, u_scale=80., nodes_per_panel=24, control_variate=True,
                 cache=True):
        self.control_variate, self.cache, self.n_paths, self.seed = control_variate, cache, n_paths, seed
        records = base.read_task()["records"]
        self.F, self.K, self.D, self.T = (np.asarray(records[k], float) for k in ("forward", "strike", "discount", "maturity"))
        self.put = np.asarray(records["option_type"]) == "put"
        self.maturities = np.unique(self.T)
        self.steps = steps
        self.blocks = QMC_BLOCKS
        self.subset = None
        self.nodes = [ex.gl_panels(u_scale / np.sqrt(t), nodes_per_panel) for t in self.maturities]
        self._volterra = {}

    def volterra(self, j, hurst):
        """Increments dW and the Volterra process Y on the grid of maturity j (antithetic pairs stacked)."""
        t, s = self.maturities[j], self.steps
        dt = t / s
        if not self.cache:
            self._volterra = {k: v for k, v in self._volterra.items() if (k[0] in ("dw", "z") and k[1] == j) or k[0] == j}
        if ("dw", j) not in self._volterra:
            # Brownian increments from the principal-component construction of the path, so that the leading
            # quasi-random coordinates carry most of the variance.
            zp, z2 = qmc_normals(self.n_paths, s, seed=self.seed + 1000 * j)
            if self.subset is not None:
                zp, z2 = zp[self.subset], z2[self.subset]
            z1 = np.diff(zp @ pca_matrix(s).T, axis=1, prepend=0.)
            self._volterra[("z", j)] = (np.concatenate([z1, -z1]), np.concatenate([z2, -z2]))
            self._volterra[("dw", j)] = np.sqrt(dt) * self._volterra[("z", j)][0]
        dw = self._volterra[("dw", j)]
        z1, z2 = self._volterra[("z", j)]
        key = (j, float(hurst))
        if key not in self._volterra:
            stale = [k for k in self._volterra if k[0] not in ("dw", "z") and k[0] == j]
            if len(stale) >= 2:
                del self._volterra[stale[0]]
            a = hurst - .5
            c00, c01, c11 = dt, dt ** (a + 1) / (a + 1), dt ** (2 * a + 1) / (2 * a + 1)
            exact = (c01 / np.sqrt(c00)) * z1 + np.sqrt(max(c11 - c01 ** 2 / c00, 0.)) * z2
            kernel = np.zeros(s + 1)
            k = np.arange(2, s + 1, dtype=float)
            kernel[2:] = 1. if abs(a) < 1e-6 else (_b(k, a) * dt) ** a
            conv = np.concatenate([fftconvolve(dw[rows], kernel[None, :], axes=1)[:, :s + 1]
                                   for rows in np.array_split(np.arange(dw.shape[0]), max(1, dw.shape[0] // 16384))])
            y = np.zeros((dw.shape[0], s + 1))
            y[:, 1:] = exact
            y = np.sqrt(2 * hurst) * (y + conv)
            # Exact variance of the discretized Y on the grid, so that E[v_t] = xi_0(t) holds for the scheme itself.
            variance = np.zeros(s + 1)
            variance[1:] = 2 * hurst * (c11 + dt * np.cumsum(kernel[1:] ** 2))
            self._volterra[key] = (y, variance)
        return dw, self._volterra[key]

    def xi_on_grid(self, j, xi):
        t = np.linspace(0, self.maturities[j], self.steps + 1)
        xi = np.atleast_1d(np.asarray(xi, float))
        if xi.size == 1:
            return np.full_like(t, xi[0])
        return xi[np.minimum(np.searchsorted(self.maturities, t - 1e-12, side="left"), xi.size - 1)]

    def path_quantities(self, j, hurst, eta, rho, xi, normalize=True):
        """Per path: X = rho int sqrt(v) dW - rho^2 V / 2 (log of the conditional forward factor) and V = int v dt."""
        dw, (y, variance) = self.volterra(j, hurst)
        v = self.xi_on_grid(j, xi)[None, :] * np.exp(eta * y - .5 * eta ** 2 * variance[None, :])
        dt = self.maturities[j] / self.steps
        total = v[:, :-1].sum(axis=1) * dt
        stoch = (np.sqrt(v[:, :-1]) * dw).sum(axis=1)
        x = rho * stoch - .5 * rho ** 2 * total
        drift = float(np.log(np.mean(np.exp(x))))
        if normalize:
            x = x - drift
        return x, total, drift

    def prices(self, params, model="rbergomi", route=None):
        params = np.asarray(params, float)
        hurst, eta, rho = params[:3]
        n_xi = 1 if model == "rbergomi-flat" else len(self.maturities)
        xi = params[3:3 + n_xi]
        jumps = params[3 + n_xi:] if model == "rbergomi-jumps" else None
        if len(params) != len(model_spec(model, len(self.maturities))["names"]):
            raise TypeError(f"{model} takes {len(model_spec(model, len(self.maturities))['names'])} parameters, got {len(params)}")
        route = route or ("fourier" if jumps is not None else "black-scholes")
        out = np.empty(len(self.F))
        for j, t in enumerate(self.maturities):
            idx = np.flatnonzero(self.T == t)
            f, k = self.F[idx], self.K[idx]
            x, total, _ = self.path_quantities(j, hurst, eta, rho, xi)
            w = (1 - rho ** 2) * total
            if route == "black-scholes":
                forward = f[None, :] * np.exp(x)[:, None]
                conditional = black_scholes_forward(forward, k[None, :], w[:, None])
                call = conditional.mean(axis=0)
                if self.control_variate:
                    # Timer-option control (McCrickerd and Pakkanen, 2018): with Q >= int v dt on every path,
                    # Z = BS(F e^X, K, rho^2 (Q - int v dt)) has mean BS(F, K, rho^2 Q).
                    budget = total.max()
                    control = black_scholes_forward(forward, k[None, :], (rho ** 2 * (budget - total))[:, None])
                    mean_control = black_scholes_forward(f, k, np.full_like(f, rho ** 2 * budget))
                    centred = control - control.mean(axis=0)
                    beta = (centred * (conditional - call)).mean(axis=0) / np.maximum((centred ** 2).mean(axis=0), 1e-300)
                    call = call - beta * (control.mean(axis=0) - mean_control)
            else:
                u, wq = self.nodes[j]
                budget = total.max()
                residual_budget = rho ** 2 * (budget - total)
                sums = np.zeros((5, u.size), dtype=complex)
                for chunk in np.array_split(np.arange(x.size), 8):
                    xc, wc, rc = x[chunk], w[chunk], residual_budget[chunk]
                    phase = 1j * np.outer(xc, u) + (.5 * xc)[:, None]
                    a = np.exp(phase - (.5 * np.outer(wc, u * u) + .125 * wc[:, None]))
                    z = np.exp(phase - (.5 * np.outer(rc, u * u) + .125 * rc[:, None]))
                    sums += np.stack([a.sum(0), z.sum(0), (a * z.conj()).sum(0), (np.abs(z) ** 2).sum(0), np.zeros(u.size)])
                n_paths = x.size
                phi, mean_z = sums[0] / n_paths, sums[1] / n_paths
                if self.control_variate:
                    cov = sums[2] / n_paths - phi * mean_z.conj()
                    var = sums[3].real / n_paths - np.abs(mean_z) ** 2
                    beta = cov / np.maximum(var, 1e-300)
                    phi = phi - beta * (mean_z - np.exp(-.5 * rho ** 2 * budget * (u * u + .25)))
                if jumps is not None:
                    phi = phi * np.exp(t * kou_exponent(u, *jumps))
                integrand = (np.exp(1j * np.outer(np.log(f / k), u)) * phi[None, :]).real / (u * u + .25)[None, :]
                call = f - np.sqrt(f * k) / np.pi * (integrand @ wq)
            out[idx] = self.D[idx] * np.where(self.put[idx], call - f + k, call)
        return out

    def batch_standard_errors(self, params, model="rbergomi"):
        """Standard error of each price, from the independent randomizations of the quasi-random points."""
        estimates = []
        saved = self._volterra
        for chunk in np.array_split(np.arange(self.n_paths), self.blocks):
            self._volterra, self.subset = {}, chunk
            estimates.append(self.prices(params, model))
        self._volterra, self.subset = saved, None
        estimates = np.array(estimates)
        return estimates.std(axis=0, ddof=1) / np.sqrt(self.blocks)


def kou_exponent(u, intensity, up_probability, up_rate, down_rate):
    """Log characteristic exponent per unit time of compensated Kou jumps, evaluated at u - i/2."""
    iz = 1j * u + .5
    mgf = up_probability * up_rate / (up_rate - iz) + (1 - up_probability) * down_rate / (down_rate + iz)
    zeta = up_probability * up_rate / (up_rate - 1) + (1 - up_probability) * down_rate / (down_rate + 1) - 1
    return intensity * (mgf - 1) - iz * intensity * zeta


def black_scholes_forward(f, k, w):
    """Undiscounted Black-Scholes call on a forward f with total variance w; w = 0 gives the intrinsic value."""
    f, k, w = np.broadcast_arrays(np.asarray(f, float), np.asarray(k, float), np.asarray(w, float))
    sd = np.sqrt(np.maximum(w, 0.))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(f / k) + .5 * sd ** 2) / sd
        price = f * ndtr(d1) - k * ndtr(d1 - sd)
    return np.where(sd > 0, price, np.maximum(f - k, 0.))


def kou_black_scholes_by_integration(pricer, variance, jumps, n_max=12):
    """Black-Scholes with Kou jumps as a Poisson mixture: the density of the sum of n jumps by repeated numerical
    convolution on a grid, integrated against Black-Scholes prices. Independent of any Fourier inversion."""
    from scipy.stats import poisson
    intensity, up_probability, up_rate, down_rate = jumps
    zeta = up_probability * up_rate / (up_rate - 1) + (1 - up_probability) * down_rate / (down_rate + 1) - 1
    x = np.linspace(-4, 4, 160001)
    dx = x[1] - x[0]
    single = np.where(x >= 0, up_probability * up_rate * np.exp(-up_rate * np.clip(x, 0, None)),
                      (1 - up_probability) * down_rate * np.exp(down_rate * np.clip(x, None, 0)))
    densities, current = [], None
    for n in range(1, n_max):
        current = single if n == 1 else fftconvolve(current, single, mode="same") * dx
        densities.append(current)
    out = np.empty(len(pricer.F))
    for i in range(len(pricer.F)):
        t, f, k = pricer.T[i], pricer.F[i], pricer.K[i]
        total = poisson.pmf(0, intensity * t) * black_scholes_forward(f * np.exp(-intensity * zeta * t), k, variance * t)
        values = black_scholes_forward(f * np.exp(x - intensity * zeta * t), k, variance * t)
        for n, density in enumerate(densities, start=1):
            total += poisson.pmf(n, intensity * t) * np.sum(density * values) * dx
        out[i] = pricer.D[i] * (total - f + k if pricer.put[i] else total)
    return out


def cmd_validate(args):
    b = base.half_spread()
    out = Path(args.evidence)
    pricer = RoughBergomi()
    typical = np.r_[.1, 1.9, -.9, np.full(7, .025)]
    report = {"settings": {"paths": 2 * N_PATHS, "steps_per_maturity": STEPS, "seed": SEED}}

    # 1. Variance of the Volterra process at each maturity: Var(Y_T) = T^{2H}.
    rows = []
    for hurst in (.05, .1, .3, .5):
        ratios = [float(np.var(pricer.volterra(j, hurst)[1][0][:, -1]) / t ** (2 * hurst)) for j, t in enumerate(pricer.maturities)]
        rows.append({"hurst": hurst, "var_ratio_min": min(ratios), "var_ratio_max": max(ratios)})
    report["volterra_variance_ratio"] = rows
    print("Var(Y_T)/T^2H", rows, flush=True)

    # 2. eta = 0: the variance is deterministic, so the price is Black-Scholes with variance int xi dt.
    flat = np.r_[.1, 0., 0., np.full(7, .03)]
    exact = pricer.D * np.where(pricer.put, black_scholes_forward(pricer.F, pricer.K, .03 * pricer.T) - pricer.F + pricer.K,
                                black_scholes_forward(pricer.F, pricer.K, .03 * pricer.T))
    report["eta_zero_max_error_half_spreads"] = {route: float(np.max(np.abs(pricer.prices(flat, route=route) - exact) / b))
                                                 for route in ("black-scholes", "fourier")}
    print("eta = 0", report["eta_zero_max_error_half_spreads"], flush=True)

    # 3. Martingale before the moment correction, and the two pricing routes on the same paths.
    drifts = [abs(pricer.path_quantities(j, .1, 1.9, -.9, .025, normalize=False)[2]) for j in range(len(pricer.maturities))]
    report["martingale_max_abs_log_mean_before_correction"] = float(max(drifts))
    plain = RoughBergomi(control_variate=False)
    routes = {route: plain.prices(typical, route=route) for route in ("black-scholes", "fourier")}
    del plain
    report["routes_max_difference_half_spreads"] = float(np.max(np.abs(routes["black-scholes"] - routes["fourier"]) / b))
    with_cv = {route: pricer.prices(typical, route=route) for route in ("black-scholes", "fourier")}
    report["routes_with_control_variates_max_difference_half_spreads"] = float(np.max(np.abs(with_cv["black-scholes"] - with_cv["fourier"]) / b))
    print("martingale", report["martingale_max_abs_log_mean_before_correction"], "routes", report["routes_max_difference_half_spreads"], flush=True)

    # 4. Paths and steps. Different step counts draw different random numbers, so their difference includes
    # Monte Carlo noise; it is reported in units of the standard error of a difference of two independent runs.
    import gc
    gc.collect()
    se = pricer.batch_standard_errors(typical)
    pricer._volterra.clear()
    gc.collect()
    report["monte_carlo_standard_error_half_spreads"] = {"max": float(np.max(se / b)), "median": float(np.median(se / b))}
    reference = with_cv["black-scholes"]
    steps = {}
    for count in (100, 400):
        other = RoughBergomi(steps=count, cache=False)
        change = other.prices(typical) - reference
        del other
        gc.collect()
        steps[str(count)] = {"max_abs_change_half_spreads": float(np.max(np.abs(change) / b)),
                             "max_abs_change_over_se_of_difference": float(np.max(np.abs(change) / (np.sqrt(2) * se)))}
    report["steps_change_vs_200"] = steps
    print("MC SE", report["monte_carlo_standard_error_half_spreads"], "steps", steps, flush=True)

    pricer._volterra.clear()
    gc.collect()
    # 5. The jump factor: eta = 0, rho = 0 and Kou jumps against the tutorial pricer with a tiny vol-of-vol.
    from scripts import misspecification_benchmark as bench
    jumps = np.array([1.5, .3, 25., 10.])
    mine = pricer.prices(np.r_[.1, 0., 0., np.full(7, .03), jumps], model="rbergomi-jumps")
    tutorial = bench.svj_prices(np.array([.03, 1., .03, 1e-3, -.5]), jumps)
    integration = kou_black_scholes_by_integration(pricer, .03, jumps)
    report["jumps_vs_tutorial_max_difference_half_spreads"] = {"puts": float(np.max(np.abs(mine - tutorial)[pricer.put] / b[pricer.put])),
                                                               "calls": float(np.max(np.abs(mine - tutorial)[~pricer.put] / b[~pricer.put]))}
    report["jumps_vs_integration_max_difference_half_spreads"] = {"puts": float(np.max(np.abs(mine - integration)[pricer.put] / b[pricer.put])),
                                                                  "calls": float(np.max(np.abs(mine - integration)[~pricer.put] / b[~pricer.put]))}
    print("jumps vs tutorial", report["jumps_vs_tutorial_max_difference_half_spreads"], "vs integration",
          report["jumps_vs_integration_max_difference_half_spreads"], flush=True)
    report["versions"] = base.versions()
    base.write_json(out / "rbergomi-validation.json", report)


def cmd_fit(args):
    b = base.half_spread()
    d = disc.design()
    observations = base.panel_observations()
    noise_dirs = disc._noise_directions(args.ablation_payload)
    order = [np.flatnonzero(d["maturity"] == t)[np.argsort(d["z"][d["maturity"] == t])] for t in np.unique(d["maturity"])]
    out = Path(args.evidence)
    path = out / args.output
    results = json.loads(path.read_text()) if path.exists() else {"format": "misspecification_rbergomi_fits_v1", "fits": {}}
    results["settings"] = {"fit": {"paths": 2 * N_PATHS, "steps_per_maturity": STEPS, "seed": SEED},
                           "check": {"paths": 2 * CHECK_PATHS, "steps_per_maturity": CHECK_STEPS, "seed": SEED + 7}}
    pricer = RoughBergomi()

    def diagnostics(residual):
        projection = residual @ noise_dirs
        return {"rms_half_spreads": float(np.sqrt(np.mean(residual ** 2))),
                "lag1": float(np.mean([np.corrcoef(residual[idx][:-1], residual[idx][1:])[0, 1] for idx in order])),
                "share_in_noise_directions": float(np.sum(projection ** 2) / np.sum(residual ** 2))}

    for case in args.cases:
        y = observations[case]
        results["fits"].setdefault(case, {})
        for model in args.models:
            spec = model_spec(model)
            xi_start = [.02, .025, .03, .035, .04, .045, .05]
            flat_or_curve = [.03] if model == "rbergomi-flat" else xi_start
            starts = [np.r_[.1, 1.9, -.9, flat_or_curve], np.r_[.05, 2.5, -.95, flat_or_curve], np.r_[.3, 1.2, -.7, flat_or_curve]]
            if model == "rbergomi-jumps":
                previous = results["fits"][case].get("rbergomi", {}).get("params")
                base_start = np.array(list(previous.values())) if previous else starts[0]
                starts = [np.r_[base_start, .11, .74, 21., 1.2], np.r_[base_start, .5, .3, 30., 8.], np.r_[base_start, 2., .3, 40., 20.]]
            print(case, model, flush=True)
            started = time.time()
            fit, tried = ex.weighted_fit(lambda p: pricer.prices(p, model), y, b, starts[:args.starts], spec["bounds"], args.max_nfev)
            residual = fit.fun
            se = pricer.batch_standard_errors(fit.x, model)
            # The same parameters priced with independent random numbers, twice the steps and twice the paths:
            # the residual diagnostics below are reported from this check pricing.
            pricer._volterra.clear()
            check = RoughBergomi(n_paths=CHECK_PATHS, steps=CHECK_STEPS, seed=SEED + 7, cache=False)
            check_residual = (y - check.prices(fit.x, model)) / b
            check_se = check.batch_standard_errors(fit.x, model)
            del check
            at_bound = [name for name, value, (lo, hi) in zip(spec["names"], fit.x, spec["bounds"])
                        if min(value - lo, hi - value) < 1e-4 * (hi - lo)]
            likelihood = ex.residual_likelihoods(check_residual * b)
            entry = {"params": dict(zip(spec["names"], fit.x.tolist())), "parameters": len(spec["names"]), "at_bound": at_bound,
                     **diagnostics(check_residual), "likelihood": likelihood, "starts": tried, "seconds": time.time() - started,
                     "fit_pricer": {**diagnostics(residual),
                                    "standard_error_half_spreads": {"max": float(np.max(se / b)), "median": float(np.median(se / b))}},
                     "monte_carlo_standard_error_half_spreads": {"max": float(np.max(check_se / b)), "median": float(np.median(check_se / b))},
                     "fit_minus_check_half_spreads": {"max": float(np.max(np.abs(residual - check_residual))),
                                                      "median": float(np.median(np.abs(residual - check_residual)))},
                     "residual_half_spreads": check_residual, "residual_bp": check_residual * b / d["vega_per_bp"]}
            results["fits"][case][model] = entry
            print(case, model, {k: round(entry[k], 3) for k in ("rms_half_spreads", "lag1", "share_in_noise_directions")},
                  "fit pricer RMS", round(entry["fit_pricer"]["rms_half_spreads"], 3),
                  "iid", round(likelihood["iid"]["log_lik"], 2), "gain", round(likelihood["gain"], 2),
                  "GP a", round(likelihood["discrepancy"]["a_bp"], 1), "omega", round(likelihood["discrepancy"]["omega"], 2),
                  "MC SE max", round(entry["monte_carlo_standard_error_half_spreads"]["max"], 3), "at bound", at_bound,
                  f"({time.time() - started:.0f}s)", flush=True)
            base.write_json(path, results)
    figures(out)


def cmd_holdout(args):
    """Leave one maturity out for one rough Bergomi model, as in misspecification_expansion.py holdout. The forward-
    variance level of the held-out maturity's own segment is constrained by the remaining quotes only through its sum with
    the next segment, so it is tied to the next level (to the previous level for the longest maturity). Without the tie,
    the first fold (shortest maturity held out) missed its quotes by 55 half-spreads."""
    from scipy.optimize import least_squares
    b = base.half_spread()
    out = Path(args.evidence)
    y = base.panel_observations()["market"]
    fits = {}
    for path in sorted(out.glob("rbergomi-fits*.json")):
        fits.update(json.loads(path.read_text())["fits"].get("market", {}))
    model = args.model
    spec = model_spec(model)
    full = np.array(list(fits[model]["params"].values()))
    pricer = RoughBergomi(n_paths=args.paths)
    T = pricer.T
    last = len(pricer.maturities) - 1
    path = out / "rbergomi-holdout.json"
    results = json.loads(path.read_text()) if path.exists() else {"format": "misspecification_rbergomi_holdout_v1", "folds": {}}
    results["model"], results["settings"] = model, {"paths": 2 * args.paths, "steps_per_maturity": STEPS, "max_nfev": args.max_nfev,
                                                    "start": "the full-data fit", "forward_variance_tie": "held-out segment tied to the next "
                                                    "segment (to the previous one for the longest maturity)"}
    for j, t in enumerate(pricer.maturities):
        if str(j) in results["folds"]:
            continue
        train = T != t
        tied = model != "rbergomi-flat"
        xi_index, neighbour = 3 + j, 3 + (j + 1 if j < last else j - 1)   # forward-variance levels start at index 3
        free = np.ones(len(full), bool)
        if tied:
            free[xi_index] = False

        def expand(x):
            params = full.copy()
            params[free] = x
            if tied:
                params[xi_index] = params[neighbour]
            return params

        def residual(x):
            try:
                r = (y - pricer.prices(expand(x), model)) / b
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, TypeError):
                return np.full(int(train.sum()), 1e3)
            return r[train] if np.all(np.isfinite(r)) else np.full(int(train.sum()), 1e3)

        lower, upper = spec["bounds"][free, 0], spec["bounds"][free, 1]
        started = time.time()
        res = least_squares(residual, np.clip(full[free], lower + 1e-6, upper - 1e-6), bounds=(lower, upper),
                            x_scale=upper - lower, max_nfev=args.max_nfev)
        params = expand(res.x)
        held = ((y - pricer.prices(params, model)) / b)[~train]
        results["folds"][str(j)] = {"maturity": float(t), "train_rms_half_spreads": float(np.sqrt(np.mean(res.fun ** 2))),
                                    "heldout_rms_half_spreads": float(np.sqrt(np.mean(held ** 2))), "heldout_residual": held,
                                    "params": dict(zip(spec["names"], params.tolist())), "tied_level": bool(tied),
                                    "tied_to": spec["names"][neighbour] if tied else None,
                                    "seconds": time.time() - started}
        print(model, f"T={t:.3f}", "train", round(results["folds"][str(j)]["train_rms_half_spreads"], 2), "held out",
              round(results["folds"][str(j)]["heldout_rms_half_spreads"], 2), f"({time.time() - started:.0f}s)", flush=True)
        if len(results["folds"]) == len(pricer.maturities):
            pooled = np.concatenate([np.asarray(results["folds"][str(k)]["heldout_residual"]) for k in range(len(pricer.maturities))])
            results["pooled_heldout_rms_half_spreads"] = float(np.sqrt(np.mean(pooled ** 2)))
        base.write_json(path, results)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    folder = out / "expansion-figures"
    folder.mkdir(exist_ok=True)
    d = disc.design()
    rough = {}
    for path in sorted(out.glob("rbergomi-fits*.json")):
        for case, entries in json.loads(path.read_text())["fits"].items():
            rough.setdefault(case, {}).update(entries)
    earlier = json.loads((out / "fits.json").read_text())["fits"]
    fits = {case: {**earlier.get(case, {}), **rough.get(case, {})} for case in set(earlier) | set(rough)}
    unique_t = np.unique(d["maturity"])
    cmap = plt.get_cmap("viridis")
    market = fits.get("market", {})
    panels = [m for m in ("heston", "rbergomi", "svj", "svj2", "rbergomi-jumps") if m in market]
    fig, grid = plt.subplots(2, 3, figsize=(15.5, 8.6), sharey=True)
    axes = grid.ravel()
    for ax, model in zip(axes, panels):
        fit = market[model]
        residual = np.asarray(fit["residual_bp"])
        for k, t in enumerate(unique_t):
            idx = np.flatnonzero(d["maturity"] == t)
            idx = idx[np.argsort(d["z"][idx])]
            ax.plot(d["z"][idx], residual[idx], "o-", ms=3, lw=1, color=cmap(k / (len(unique_t) - 1)), label=f"T = {t:.3f}")
        ax.axhline(0, color="black", lw=.8)
        extra = f", H = {fit['params']['hurst']:.2f}" if "hurst" in fit["params"] else ""
        ax.set(xlabel="standardized log-moneyness $z$",
               title=f"{LABELS[model]}{extra}\nRMS {fit['rms_half_spreads']:.1f} half-spreads, lag-1 {fit['lag1']:.2f}")
    for ax in grid[:, 0]:
        ax.set_ylabel("residual (bp of implied volatility)")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[len(panels):]:
        ax.axis("off")
    axes[-1].legend(handles, labels, loc="center", fontsize=10, title="maturity (years)")
    fig.suptitle("SPX residuals after weighted least squares", y=1.0)
    fig.tight_layout()
    fig.savefig(folder / "spx-residuals-rbergomi.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    order = [m for m in ("heston", "rough", "rbergomi-flat", "rbergomi", "svj", "svj2", "rbergomi-jumps") if m in market]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))
    x = np.arange(len(order))
    colors = {"market": "#1f4e79", "synthetic-market-like": "#b0b0b0"}
    names = {"market": "SPX quotes", "synthetic-market-like": "synthetic control (Heston data)"}
    width = .38
    for j, case in enumerate(("market", "synthetic-market-like")):
        if case not in fits:
            continue
        present = [m for m in order if m in fits[case]]
        pos = np.array([order.index(m) for m in present]) + (j - .5) * width
        axes[0].bar(pos, [fits[case][m]["rms_half_spreads"] for m in present], width, color=colors[case], label=names[case])
        bars = axes[1].bar(pos, [fits[case][m]["likelihood"]["gain"] for m in present], width, color=colors[case], label=names[case])
        if case == "market":
            for bar, m in zip(bars, present):
                g = fits[case][m]["likelihood"]["discrepancy"]
                axes[1].annotate(f"{g['a_bp']:.0f} bp\n$\\omega$ {g['omega']:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                 ha="center", va="bottom", fontsize=7)
    axes[0].axhline(1, color="black", lw=.8, ls=":")
    axes[0].annotate("quote noise, c = 1", (len(order) - .5, 1), ha="right", va="bottom", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [LABELS[m].replace(", ", "\n").replace(" + ", "\n+ ").replace("two-factor ", "two-factor\n")
                          for m in order], fontsize=8)
    top = max(fits["market"][m]["likelihood"]["gain"] for m in order)
    axes[0].set(ylabel="RMS residual (half-spreads)", title="Misfit after weighted least squares")
    axes[1].set(ylabel="log-likelihood gain over i.i.d. noise", ylim=(0, 1.3 * top),
                title="Structure left in the residual: gain of the GP discrepancy\n(model parameters held at the fit)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "expansion-summary-all.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "fit", "figures", "holdout"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", required=True)
        p.add_argument("--ablation-payload", default="/home/claude/payloads/misspec-2026-11-29")
        if name == "fit":
            p.add_argument("--cases", nargs="+", default=["market", "synthetic-market-like"])
            p.add_argument("--models", nargs="+", default=["rbergomi-flat", "rbergomi", "rbergomi-jumps"],
                           choices=["rbergomi-flat", "rbergomi", "rbergomi-jumps"])
            p.add_argument("--starts", type=int, default=3)
            p.add_argument("--max-nfev", type=int, default=100)
            p.add_argument("--output", default="rbergomi-fits.json")
        if name == "holdout":
            p.add_argument("--model", default="rbergomi-jumps", choices=["rbergomi-flat", "rbergomi", "rbergomi-jumps"])
            p.add_argument("--max-nfev", type=int, default=20)
            p.add_argument("--paths", type=int, default=2 ** 13, help="Sobol base points per randomization block")
    args = parser.parse_args()
    Path(args.evidence).mkdir(parents=True, exist_ok=True)
    {"validate": cmd_validate, "fit": cmd_fit, "figures": lambda a: figures(a.evidence), "holdout": cmd_holdout}[args.command](args)


if __name__ == "__main__":
    main()
