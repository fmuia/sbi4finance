"""NUTS references for the misspecification study, with differentiable pricers in JAX.

The nine-parameter references of the discrepancy models (D1, D2) were sampled with PyMC's DEMetropolisZ and miss
the repository's convergence gates on SPX. This script writes the Heston pricer, Heston with Kou jumps and the
two-factor Heston with jumps in JAX (Lewis formula on fixed Gauss-Legendre panels, as in misspecification_expansion.py),
builds the Gaussian log-likelihood of each model, and samples it with PyMC's NUTS. PyMC declares the priors and runs
the sampler; the log-likelihood and its gradient come from JAX through a PyTensor operation (PyMC's documented
black-box likelihood pattern), so no package beyond the locked environment is needed. lab/plans/mcmc-policy.md asks
for validated values and gradients and a tractable sampling test; `validate` does both.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  validate    JAX prices against the notebook pricer; JAX log-likelihood against the numpy one; gradients against
              finite differences; NUTS through the same operation on a Gaussian target with a known answer
  reference   NUTS reference for --model D1|D2|twofactor and --case market|synthetic-market-like
  compare     NUTS against the DEMetropolisZ references, and the full-scale networks against both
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
from scripts import misspecification_expansion as ex  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.scipy.linalg import solve_triangular  # noqa: E402


def enable_x64():
    """Double precision for the pricers. It is switched on where a pricer is built, not at import, because the
    networks' ODE sampler (BayesFlow on JAX) fails with double precision enabled."""
    jax.config.update("jax_enable_x64", True)

ROOT = LAB / "evidence" / "pilot-results"
EVIDENCE = ROOT / "2026-12-13" / "misspecification-nuts"
SEED = base.SEED + 13
HESTON_BOX = np.asarray(base.prior_bounds("narrow")[:5], float)
U_SCALE, WIDTH_SCALE = 240., 16.


def lewis_nodes(t, u_scale=U_SCALE, width_scale=WIDTH_SCALE, nodes_per_panel=24):
    """Gauss-Legendre nodes on [0, u_scale / sqrt(T)]: panels double in width up to width_scale / sqrt(T), then keep
    that width. With log-moneyness |k| <= 0.8 sqrt(T) on this grid, a panel holds at most about two oscillations of
    exp(iuk). The cutoff is three times that of misspecification_expansion.py, because the Heston characteristic function
    decays slowly when the vol-of-vol is large relative to the variance level."""
    scale = 1 / np.sqrt(t)
    edges = [0., 1.]
    while edges[-1] < width_scale * scale:
        edges.append(min(2 * edges[-1], width_scale * scale))
    while edges[-1] < u_scale * scale:
        edges.append(min(edges[-1] + width_scale * scale, u_scale * scale))
    x, w = np.polynomial.legendre.leggauss(nodes_per_panel)
    u = np.concatenate([.5 * (hi - lo) * x + .5 * (hi + lo) for lo, hi in zip(edges[:-1], edges[1:])])
    weights = np.concatenate([.5 * (hi - lo) * w for lo, hi in zip(edges[:-1], edges[1:])])
    return u, weights


class Grid:
    """The 63 SPX quotes and fixed quadrature nodes per maturity."""

    def __init__(self, u_scale=U_SCALE, width_scale=WIDTH_SCALE):
        enable_x64()
        records = base.read_task()["records"]
        self.F, self.K, self.D, self.T = (np.asarray(records[k], float) for k in ("forward", "strike", "discount", "maturity"))
        self.put = np.asarray(records["option_type"]) == "put"
        self.maturities = np.unique(self.T)
        self.blocks = []
        for t in self.maturities:
            idx = np.flatnonzero(self.T == t)
            u, w = lewis_nodes(t, u_scale, width_scale)
            self.blocks.append({"t": float(t), "idx": idx, "u": jnp.asarray(u), "w": jnp.asarray(w),
                                "k": jnp.asarray(np.log(self.F[idx] / self.K[idx])), "f": jnp.asarray(self.F[idx]),
                                "strike": jnp.asarray(self.K[idx]), "disc": jnp.asarray(self.D[idx]),
                                "put": jnp.asarray(self.put[idx])})


def heston_logcf(z, t, v0, kappa, theta, nu, rho):
    """log E[exp(i z log(S_T/F))] for Heston, in the form of Albrecher et al. (2007) without the branch problem."""
    iz = 1j * z
    beta = kappa - rho * nu * iz
    d = jnp.sqrt(beta * beta + nu * nu * (iz + z * z))
    g = (beta - d) / (beta + d)
    e = jnp.exp(-d * t)
    c = kappa * theta / nu ** 2 * ((beta - d) * t - 2. * jnp.log((1. - g * e) / (1. - g)))
    dd = (beta - d) / nu ** 2 * (1. - e) / (1. - g * e)
    return c + dd * v0


def kou_logcf(z, t, intensity, up_probability, up_rate, down_rate):
    iz = 1j * z
    mgf = up_probability * up_rate / (up_rate - iz) + (1 - up_probability) * down_rate / (down_rate + iz)
    zeta = up_probability * up_rate / (up_rate - 1) + (1 - up_probability) * down_rate / (down_rate + 1) - 1
    return t * (intensity * (mgf - 1) - iz * intensity * zeta)


def lewis_prices(grid, logcf):
    out = jnp.zeros(len(grid.F))
    for block in grid.blocks:
        u = block["u"]
        phi = jnp.exp(logcf(u - .5j, block["t"]))
        integrand = jnp.real(jnp.exp(1j * jnp.outer(block["k"], u)) * phi[None, :]) / (u * u + .25)[None, :]
        call = block["f"] - jnp.sqrt(block["f"] * block["strike"]) / jnp.pi * (integrand @ block["w"])
        out = out.at[block["idx"]].set(block["disc"] * jnp.where(block["put"], call - block["f"] + block["strike"], call))
    return out


def heston_prices(grid, p):
    return lewis_prices(grid, lambda z, t: heston_logcf(z, t, p[0], p[1], p[2], p[3], p[4]))


def svj_prices(grid, p):
    return lewis_prices(grid, lambda z, t: heston_logcf(z, t, *p[:5]) + kou_logcf(z, t, *p[5:9]))


def twofactor_prices(grid, p):
    """Two independent Heston factors and Kou jumps: v01, kappa1, theta1, nu1, rho1, v02, kappa2, theta2, nu2,
    rho2, intensity, up probability, up rate, down rate."""
    return lewis_prices(grid, lambda z, t: heston_logcf(z, t, *p[:5]) + heston_logcf(z, t, *p[5:10]) + kou_logcf(z, t, *p[10:14]))


# ------------------------------------------------------------------------------------------- likelihoods

class GPPart:
    """The discrepancy covariance of misspecification_discrepancy.py in JAX."""

    def __init__(self):
        enable_x64()
        d = disc.design()
        self.s, self.b = jnp.asarray(d["vega_per_bp"]), jnp.asarray(d["half_spread"])
        self.dz2 = jnp.asarray((d["z"][:, None] - d["z"][None, :]) ** 2)
        self.same = jnp.asarray((d["maturity_index"][:, None] == d["maturity_index"][None, :]).astype(float))

    def loglik(self, residual, c, a, ell, omega):
        k = jnp.exp(-.5 * self.dz2 / ell ** 2) * (omega + (1 - omega) * self.same)
        cov = jnp.diag((c * self.b) ** 2) + a ** 2 * jnp.outer(self.s, self.s) * k + disc.JITTER * jnp.diag(self.b ** 2)
        chol = jnp.linalg.cholesky(cov)
        w = solve_triangular(chol, residual, lower=True)
        return -.5 * w @ w - jnp.sum(jnp.log(jnp.diag(chol))) - 31.5 * jnp.log(2 * jnp.pi)


TWOFACTOR_NAMES = (["log_initial_variance", "log_kappa", "log_theta", "log_vol_of_vol", "rho", "log_initial_variance_2",
                    "kappa_ratio", "log_theta_2", "log_vol_of_vol_2", "rho_2", "log_jump_intensity", "jump_up_probability",
                    "log_mean_up_jump", "log_mean_down_jump"] + disc.EXTRA)
# Sampled coordinates of the two-factor model, with a uniform prior on this box. Scale parameters are sampled on the log
# scale, so that the prior predictive volatility is centred near 15-20% rather than near 35%. The second factor reverts
# more slowly: kappa_2 = kappa_ratio * kappa, kappa_ratio in (0.01, 1), which removes the label switching between the
# factors. Jump sizes are sampled as log mean sizes. The noise and discrepancy coordinates are those of D2, with the
# amplitude capped at 300 basis points.
TWOFACTOR_BOX = np.array([[np.log(.001), np.log(.1)], [np.log(.5), np.log(30.)], [np.log(.001), np.log(.1)],
                          [np.log(.1), np.log(6.)], [-.99, 0.], [np.log(.001), np.log(.1)], [.01, 1.],
                          [np.log(.001), np.log(.1)], [np.log(.1), np.log(6.)], [-.99, .5], [np.log(.01), np.log(10.)],
                          [0., 1.], [np.log(.002), np.log(.1)], [np.log(.005), np.log(.25)], [np.log(.25), np.log(30.)],
                          [np.log(1.), np.log(300.)], [np.log(.1), np.log(2.)], [0., 1.]])


# Informative variant (13 December, afternoon): the discrepancy amplitude is capped at 50 bp and the noise multiplier
# at 3, so that the discrepancy can only be a small correction and the simulated quotes are as informative as real ones.
TWOFACTOR_BOX_INFORMATIVE = TWOFACTOR_BOX.copy()
TWOFACTOR_BOX_INFORMATIVE[14] = [np.log(.25), np.log(3.)]
TWOFACTOR_BOX_INFORMATIVE[15] = [np.log(1.), np.log(50.)]
TWOFACTOR_BOX_CAP25 = TWOFACTOR_BOX_INFORMATIVE.copy()
TWOFACTOR_BOX_CAP25[15] = [np.log(1.), np.log(25.)]
TWOFACTOR_PRIORS = {"wide": TWOFACTOR_BOX, "informative": TWOFACTOR_BOX_INFORMATIVE, "cap25": TWOFACTOR_BOX_CAP25}


def twofactor_physical(x):
    """Sampled coordinates -> the 14 pricing parameters of twofactor_prices."""
    e = jnp.exp
    return jnp.stack([e(x[0]), e(x[1]), e(x[2]), e(x[3]), x[4], e(x[5]), x[6] * e(x[1]), e(x[7]), e(x[8]), x[9],
                      e(x[10]), x[11], e(-x[12]), e(-x[13])])


def twofactor_sampled(p):
    """The 14 pricing parameters (v01, kappa1, theta1, nu1, rho1, v02, kappa2, theta2, nu2, rho2, intensity, up
    probability, up rate, down rate) -> sampled coordinates; the factors are swapped if needed so that kappa2 < kappa1."""
    p = np.asarray(p, float)
    if p[6] > p[1]:
        p = np.r_[p[5:10], p[:5], p[10:]]
    return np.r_[np.log(p[0]), np.log(p[1]), np.log(p[2]), np.log(p[3]), p[4], np.log(p[5]), p[6] / p[1], np.log(p[7]),
                 np.log(p[8]), p[9], np.log(p[10]), p[11], -np.log(p[12]), -np.log(p[13])]


def make_loglik(model, y):
    grid, gp = Grid(), GPPart()
    y = jnp.asarray(y)
    if model in ("D1", "D2"):
        def loglik(x):
            return gp.loglik(y - heston_prices(grid, x[:5]), jnp.exp(x[5]), jnp.exp(x[6]), jnp.exp(x[7]), x[8])
        names = disc.PHYSICAL + disc.EXTRA
        extra = np.array([[np.log(.25), np.log(30.)], list(disc.VARIANTS[model]["log_a"]), [np.log(.1), np.log(2.)], [0., 1.]])
        box = np.vstack([HESTON_BOX, extra])
    elif model == "twofactor" or model.startswith("twofactor-"):
        def loglik(x):
            return gp.loglik(y - twofactor_prices(grid, twofactor_physical(x)), jnp.exp(x[14]), jnp.exp(x[15]),
                             jnp.exp(x[16]), x[17])
        names, box = TWOFACTOR_NAMES, TWOFACTOR_PRIORS[model.split("-", 1)[1] if "-" in model else "wide"]
    else:
        raise ValueError(model)
    return loglik, names, np.asarray(box, float)


class JaxPotential:
    """A PyTensor operation for a JAX log-density and its gradient, evaluated together and cached."""

    def __init__(self, loglik):
        value_and_grad = jax.jit(jax.value_and_grad(loglik))
        self.calls = 0
        self._key, self._value, self._grad = None, None, None

        def evaluate(x):
            key = x.tobytes()
            if key != self._key:
                value, grad = value_and_grad(jnp.asarray(x))
                value, grad = float(value), np.asarray(grad, float)
                if not np.isfinite(value) or not np.all(np.isfinite(grad)):
                    value, grad = -np.inf, np.zeros_like(x)
                self._key, self._value, self._grad = key, value, grad
                self.calls += 1
            return self._value, self._grad

        self.evaluate = evaluate

    def ops(self):
        import pytensor.tensor as pt
        from pytensor.graph.op import Op
        evaluate = self.evaluate

        class Grad(Op):
            itypes, otypes = [pt.dvector], [pt.dvector]

            def perform(self, node, inputs, outputs):
                outputs[0][0] = evaluate(np.asarray(inputs[0], float))[1]

        grad_op = Grad()

        class Value(Op):
            itypes, otypes = [pt.dvector], [pt.dscalar]

            def perform(self, node, inputs, outputs):
                outputs[0][0] = np.asarray(evaluate(np.asarray(inputs[0], float))[0])

            def grad(self, inputs, output_grads):
                return [output_grads[0] * grad_op(inputs[0])]

        return Value()


def sample(loglik, names, box, draws, tune, chains, seed, initvals, target_accept=.9, scaling=None, init="adapt_diag"):
    import pymc as pm
    import pytensor.tensor as pt
    potential = JaxPotential(loglik)
    started = time.time()

    def progress(trace, draw):
        if draw.draw_idx % 250 == 0:
            print(f"chain {draw.chain} draw {draw.draw_idx} tuning {draw.tuning} {time.time() - started:.0f}s "
                  f"{potential.calls} gradient evaluations", flush=True)

    with pm.Model(coords={"parameter": names}) as model:
        values = [pm.Uniform(name, lower=lo, upper=hi) for name, (lo, hi) in zip(names, box)]
        pm.Deterministic("parameters", pt.stack(values), dims="parameter")
        pm.Potential("likelihood", potential.ops()(pt.stack(values)))
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed, target_accept=target_accept,
                          initvals=[dict(zip(names, v)) for v in initvals], init=init, progressbar=False,
                          compute_convergence_checks=False, callback=progress,
                          **({"nuts": {"scaling": scaling, "is_cov": True}} if scaling is not None else {}))
    return idata, potential.calls, model


GATE_RULE = ("rank-normalized split R-hat <= 1.01 and bulk and tail ESS >= 400 for every parameter (the repository "
             "protocol); divergences are recorded separately")


def gates(idata, names):
    import arviz as az
    summary = az.summary(idata, var_names=names, kind="diagnostics", round_to="none")   # None would round to 2 digits
    stats = idata["sample_stats"]
    out = {"r_hat_max": float(summary["r_hat"].max()), "ess_bulk_min": float(summary["ess_bulk"].min()),
           "ess_tail_min": float(summary["ess_tail"].min()), "divergences": int(stats["diverging"].values.sum()),
           "mean_acceptance": float(stats["acceptance_rate"].values.mean()),
           "mean_tree_depth": float(stats["tree_depth"].values.mean()) if "tree_depth" in stats else None,
           "max_tree_depth_hits": int(stats["reached_max_treedepth"].values.sum()) if "reached_max_treedepth" in stats else None,
           "mean_steps_per_draw": float(stats["n_steps"].values.mean()) if "n_steps" in stats else None,
           "per_parameter": {name: {k: float(summary.loc[name, k]) for k in ("r_hat", "ess_bulk", "ess_tail")} for name in names}}
    out["passed"] = bool(out["r_hat_max"] <= 1.01 and out["ess_bulk_min"] >= 400 and out["ess_tail_min"] >= 400)
    out["divergence_free"] = out["divergences"] == 0
    out["gate_rule"] = GATE_RULE
    return out


# ------------------------------------------------------------------------------------------- validate

def cmd_validate(args):
    out = Path(args.evidence)
    out.mkdir(parents=True, exist_ok=True)
    pilot = base.make_pilot("wide")
    grid = Grid()
    b = base.half_spread()
    rng = np.random.default_rng(SEED)
    report = {"versions": base.versions()}

    # 1. Prices: JAX Heston against the notebook pricer (whose quadrature ladder refines until the change is a small
    # fraction of the noise), at the least-squares fit, at 300 prior draws and at draws of the DEMetropolisZ references.
    ls = dict(np.load(Path(args.ablation_payload) / "least-squares-checks.npz"))
    jax_heston = jax.jit(lambda p: heston_prices(grid, p))

    def worst(p):
        return float(np.max(np.abs(np.asarray(jax_heston(p)) - pilot.prices(np.r_[p, 1.])) / b))

    prior = np.array([worst(p) for p in rng.uniform(HESTON_BOX[:, 0], HESTON_BOX[:, 1], (300, 5))])
    report["quadrature"] = {"u_max": f"{U_SCALE:g} / sqrt(T)", "panel_width_max": f"{WIDTH_SCALE:g} / sqrt(T)",
                            "nodes_total": int(sum(len(block["u"]) for block in grid.blocks))}
    report["heston_vs_notebook_max_half_spreads"] = {
        "least_squares_fit": worst(ls["market_theta_ls"]),
        "prior_draws": {"n": 300, "median": float(np.median(prior)), "q95": float(np.quantile(prior, .95)),
                        "q99": float(np.quantile(prior, .99)), "max": float(prior.max())}}
    for model, evidence in (("D1", "2026-11-29/misspecification-discrepancy"), ("D2", "2026-11-30/misspecification-d2")):
        disc.set_variant(model)
        for case in ("market", "synthetic-market-like"):
            draws = disc.reference_draws(case, ROOT / evidence)
            picks = draws[rng.choice(len(draws), 150, replace=False)]
            report["heston_vs_notebook_max_half_spreads"][f"{model}-{case}_reference_draws_max"] = max(worst(x[:5]) for x in picks)
    # Heston with jumps and the two-factor model against the numpy implementations.
    fits = json.loads((ROOT / "2026-11-30" / "misspecification-expansion" / "fits.json").read_text())["fits"]["market"]
    svj = np.array(list(fits["svj"]["params"].values()))
    two = np.array(list(fits["svj2"]["params"].values()))
    report["svj_vs_tutorial_max_half_spreads"] = float(np.max(np.abs(np.asarray(svj_prices(grid, svj)) - ex.bench.svj_prices(svj[:5], svj[5:])) / b))
    report["twofactor_vs_numpy_max_half_spreads"] = float(np.max(np.abs(np.asarray(twofactor_prices(grid, two)) - ex.double_heston_prices(two)) / b))
    print("prices", report, flush=True)

    # 2. Log-likelihood and gradient of D2 on SPX, at draws of the DEMetropolisZ reference.
    disc.set_variant("D2")
    y = base.panel_observations()["market"]
    loglik, names, box = make_loglik("D2", y)
    value_and_grad = jax.jit(jax.value_and_grad(loglik))
    draws = disc.reference_draws("market", ROOT / "2026-11-30" / "misspecification-d2")
    picks = draws[rng.choice(len(draws), 10, replace=False)]
    rows = []
    for x in picks:
        value, grad = value_and_grad(jnp.asarray(x))
        cov = disc.covariance(np.exp(x[5]), np.exp(x[6]), np.exp(x[7]), x[8])
        numpy_value = disc.gaussian_loglik(y, pilot.prices(np.r_[x[:5], 1.]), cov)
        fd = np.zeros(9)
        for i in range(9):
            h = 1e-6 * max(1., abs(x[i]))
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            fd[i] = (float(loglik(jnp.asarray(up))) - float(loglik(jnp.asarray(down)))) / (2 * h)
        rows.append({"jax_minus_numpy": float(value) - numpy_value,
                     "grad_relative_error": float(np.max(np.abs(np.asarray(grad) - fd) / np.maximum(np.abs(fd), 1e-3)))})
    report["d2_loglik"] = {"max_abs_jax_minus_numpy": float(max(abs(r["jax_minus_numpy"]) for r in rows)),
                           "max_gradient_relative_error": float(max(r["grad_relative_error"] for r in rows))}
    started = time.time()
    for x in picks:
        value_and_grad(jnp.asarray(x))[0].block_until_ready()
    report["d2_seconds_per_value_and_gradient"] = (time.time() - started) / len(picks)
    print("loglik", report["d2_loglik"], "seconds", report["d2_seconds_per_value_and_gradient"], flush=True)

    # 3. NUTS through the same operation on a correlated Gaussian with a known answer, three seeds.
    import arviz as az
    mean = np.array([.3, -1., 2.])
    cov = np.array([[1., .6, .2], [.6, 2., -.5], [.2, -.5, .5]])
    precision = jnp.asarray(np.linalg.inv(cov))
    report["gaussian_test"] = []
    for k in range(3):
        idata, calls, _ = sample(lambda x: -.5 * (x - mean) @ precision @ (x - mean), ["x0", "x1", "x2"],
                                 np.array([[-20., 20.]] * 3), draws=5000, tune=1000, chains=4, seed=SEED + k,
                                 initvals=[np.zeros(3)] * 4)
        flat = idata["posterior"]["parameters"].values.reshape(-1, 3)
        mcse = az.summary(idata, var_names=["x0", "x1", "x2"], kind="all", round_to="none")["mcse_mean"].to_numpy(float)
        report["gaussian_test"].append({
            "seed": SEED + k, "draws_per_chain": 5000, "chains": 4,
            "mean_error_over_mcse": ((flat.mean(0) - mean) / mcse).tolist(),
            "sd_ratio": (flat.std(0) / np.sqrt(np.diag(cov))).tolist(),
            "correlation_error": float(np.max(np.abs(np.corrcoef(flat.T) - cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))))),
            "gates": {key: v for key, v in gates(idata, ["x0", "x1", "x2"]).items() if key not in ("per_parameter", "gate_rule")}})
        print("gaussian test", report["gaussian_test"][-1]["mean_error_over_mcse"], report["gaussian_test"][-1]["sd_ratio"], flush=True)
    base.write_json(out / "validation.json", report)


# ------------------------------------------------------------------------------------------- reference

def cmd_reference(args):
    out = Path(args.evidence) / "references" / f"{args.model}-{args.case}{args.tag}"
    payload = Path(args.payload) / f"{args.model}-{args.case}{args.tag}"
    payload.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    y = base.panel_observations()[args.case]
    if args.model in ("D1", "D2"):
        disc.set_variant(args.model)
    loglik, names, box = make_loglik(args.model, y)
    rng = np.random.default_rng(args.seed)
    if args.model in ("D1", "D2"):
        evidence = (ROOT / "2026-11-29" / "misspecification-discrepancy") if args.model == "D1" else (ROOT / "2026-11-30" / "misspecification-d2")
        previous = disc.reference_draws(args.case, evidence)
        initvals = previous[rng.choice(len(previous), args.chains, replace=False)]
        if args.init_network:
            # The last init_network chains start from draws of the full-scale network, most of which lie in the
            # long length-scale region that the DEMetropolisZ chains never visited.
            with np.load(NETWORK[args.model] / "draws-best.npz") as stored:
                network = stored[args.case]   # already in the sampled coordinates
            initvals[-args.init_network:] = network[rng.choice(len(network), args.init_network, replace=False)]
    else:
        given = json.loads(Path(args.start).read_text())
        if "starts" in given:    # one starting point per chain
            initvals = np.asarray(given["starts"], float)[:args.chains]
        else:
            start = np.asarray(given["start"], float)
            initvals = start[None, :] + rng.normal(0, .01, (args.chains, len(start))) * (box[:, 1] - box[:, 0])
        initvals = np.clip(initvals, box[:, 0] + 1e-6 * (box[:, 1] - box[:, 0]), box[:, 1] - 1e-6 * (box[:, 1] - box[:, 0]))
    initvals = np.clip(initvals, box[:, 0] + 1e-9, box[:, 1] - 1e-9)
    run = {"format": "misspecification_nuts_reference_v1", "model": args.model, "case": args.case, "names": names,
           "bounds": box, "sampler": "PyMC NUTS; log-likelihood and gradient from JAX through a PyTensor operation; "
           "uniform priors in the sampled coordinates", "draws": args.draws, "tune": args.tune, "chains": args.chains,
           "target_accept": args.target_accept, "seed": args.seed, "initial_values": initvals,
           "chains_started_from_network_draws": args.init_network, "adaptation": args.init,
           "code_revision": base.git_revision(), "versions": base.versions(), "status": "started"}
    base.write_json(out / "run.json", run)
    started = time.time()
    idata, calls, _ = sample(loglik, names, box, args.draws, args.tune, args.chains, args.seed, initvals, args.target_accept,
                             init=args.init)
    diagnostics = gates(idata, names)
    draws = idata["posterior"]["parameters"].transpose("chain", "draw", "parameter").values
    stats = idata["sample_stats"]
    # The locked environment has no NetCDF backend, so the trace is stored as arrays.
    np.savez_compressed(payload / "trace.npz", parameters=draws, names=np.array(names),
                        **{k: stats[k].values for k in ("diverging", "tree_depth", "energy", "acceptance_rate", "step_size",
                                                         "n_steps", "lp", "reached_max_treedepth") if k in stats})
    thin = max(1, args.draws // 500)
    np.savez_compressed(out / "display-draws.npz", parameters=draws[:, ::thin], names=np.array(names))
    run.update(status="complete", seconds=time.time() - started, gradient_evaluations=calls, trace_path=str(payload / "trace.npz"),
               trace_sha256=base.digest(payload / "trace.npz"), display_thinning=thin, mcmc_diagnostics_passed=diagnostics["passed"],
               summary_sampled_coordinates={"mean": draws.reshape(-1, len(names)).mean(0), "sd": draws.reshape(-1, len(names)).std(0, ddof=1),
                                            "q05_50_95": np.quantile(draws.reshape(-1, len(names)), [.05, .5, .95], axis=0)})
    base.write_json(out / "diagnostics.json", diagnostics)
    base.write_json(out / "run.json", run)
    print(json.dumps({k: diagnostics[k] for k in ("r_hat_max", "ess_bulk_min", "ess_tail_min", "divergences", "passed")}),
          f"{time.time() - started:.0f}s", calls, "gradient evaluations", flush=True)


# ------------------------------------------------------------------------------------------- compare

DEMZ = {"D1": ROOT / "2026-11-29" / "misspecification-discrepancy", "D2": ROOT / "2026-11-30" / "misspecification-d2"}
NETWORK = {"D1": ROOT / "2026-11-29" / "misspecification-full-scale" / "runs" / "D1-discrepancy-full",
           "D2": ROOT / "2026-11-30" / "misspecification-d2" / "runs" / "D2-discrepancy-full"}
LABELS = ["v0", "kappa", "theta", "nu", "rho", "log c", "log a (bp)", "log ell", "omega"]
CASES = ("market", "synthetic-market-like")


def demz_gates(path):
    stored = json.loads((path / "diagnostics.json").read_text())["parameters"]
    rows = [stored[k] for k in stored]
    return {"r_hat_max": max(r["r_hat"] for r in rows), "ess_bulk_min": min(r["ess_bulk"] for r in rows),
            "ess_tail_min": min(r["ess_tail"] for r in rows)}


def comparison_rows(model, case, evidence, tag=""):
    folder = Path(evidence) / "references" / f"{model}-{case}{tag}"
    if not (folder / "display-draws.npz").exists():
        return None
    disc.set_variant(model)
    nuts = np.load(folder / "display-draws.npz")["parameters"].reshape(-1, 9)
    demz_path = disc.reference_name(case, DEMZ[model])
    demz = disc.reference_draws(case, DEMZ[model])
    with np.load(NETWORK[model] / "draws-best.npz") as stored:
        network = stored[case]   # stored draws are already in the sampled coordinates (cmd_evaluate applies from_network)
    centre, spread = np.median(nuts, 0), nuts.std(0, ddof=1)
    width = np.diff(np.quantile(nuts, [.05, .95], axis=0), axis=0)[0]

    def against(draws):
        q = np.quantile(draws, [.05, .5, .95], axis=0)
        return {"median_minus_nuts_over_nuts_sd": ((q[1] - centre) / spread).tolist(),
                "sd_ratio_to_nuts": (draws.std(0, ddof=1) / spread).tolist(),
                "width90_ratio_to_nuts": ((q[2] - q[0]) / width).tolist()}

    gates_nuts = json.loads((folder / "diagnostics.json").read_text())
    run = json.loads((folder / "run.json").read_text())
    return {"names": LABELS, "nuts": {"median": centre.tolist(), "sd": spread.tolist(),
                                       "q05": np.quantile(nuts, .05, 0).tolist(), "q95": np.quantile(nuts, .95, 0).tolist(),
                                       "gates": {k: gates_nuts[k] for k in ("r_hat_max", "ess_bulk_min", "ess_tail_min", "divergences", "mean_acceptance", "passed")},
                                       "seconds": run["seconds"], "gradient_evaluations": run["gradient_evaluations"]},
            "demetropolisz": {"reference": demz_path.name, "gates": demz_gates(demz_path), **against(demz)},
            "network": {"run": NETWORK[model].name, **against(network)}}, (nuts, demz, network)


def cmd_compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.evidence)
    figures = out / "nuts-figures"
    figures.mkdir(parents=True, exist_ok=True)
    results, samples = {}, {}
    for model in ("D1", "D2"):
        for case in CASES:
            for tag in ("", "-mixed"):
                got = comparison_rows(model, case, out, tag)
                if got is not None:
                    results[f"{model}-{case}{tag}"], samples[(model, case, tag)] = got
    base.write_json(out / "comparison.json", {"format": "misspecification_nuts_comparison_v1", "results": results})
    colors = {"nuts": "#1f4e79", "demz": "#c55a11", "network": "#7f7f7f"}
    for (model, case, tag), (nuts, demz, network) in samples.items():
        fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
        for j, ax in enumerate(axes.flat):
            lo, hi = np.quantile(np.r_[nuts[:, j], demz[:, j]], [.001, .999])
            pad = .15 * (hi - lo)
            bins = np.linspace(lo - pad, hi + pad, 50)
            ax.hist(nuts[:, j], bins=bins, density=True, color=colors["nuts"], alpha=.35, label="NUTS (this run)")
            ax.hist(demz[:, j], bins=bins, density=True, histtype="step", lw=1.6, color=colors["demz"], label="DEMetropolisZ")
            ax.hist(np.clip(network[:, j], bins[0], bins[-1]), bins=bins, density=True, histtype="step", lw=1.2, ls="--",
                    color=colors["network"], label="network (full scale)")
            ax.set_title(LABELS[j], fontsize=10)
            ax.set_yticks([])
        axes.flat[0].legend(fontsize=8, frameon=False)
        g = results[f"{model}-{case}{tag}"]["nuts"]["gates"]
        chains = " (8 chains, 4 started from network draws)" if tag == "-mixed" else ""
        fig.suptitle(f"{model} posterior, {ex.CASE_LABELS[case]}{chains}: NUTS R-hat max {g['r_hat_max']:.3f}, "
                     f"ESS bulk min {g['ess_bulk_min']:.0f}, divergences {g['divergences']}", fontsize=11)
        fig.tight_layout()
        fig.savefig(figures / f"marginals-{model}-{case}{tag}.png", dpi=130)
        plt.close(fig)
    if results:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        keys = list(results)
        x = np.arange(9)
        for ax, which, title in ((axes[0], "demetropolisz", "DEMetropolisZ reference minus NUTS"),
                                 (axes[1], "network", "full-scale network minus NUTS")):
            for i, key in enumerate(keys):
                ax.plot(x + (i - len(keys) / 2) * .12, results[key][which]["median_minus_nuts_over_nuts_sd"], "o",
                        ms=5, label=key)
            ax.axhline(0, color="k", lw=.8)
            ax.axhspan(-.25, .25, color="#e6e6e6", zorder=0)
            ax.set_xticks(x, LABELS, rotation=45, ha="right", fontsize=9)
            ax.set_title(title + " (median difference / NUTS sd)", fontsize=10)
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(figures / "median-differences.png", dpi=130)
        plt.close(fig)
    print(json.dumps({k: {"nuts_gates": v["nuts"]["gates"], "demz_gates": v["demetropolisz"]["gates"],
                          "demz_max_abs_median_diff": max(map(abs, v["demetropolisz"]["median_minus_nuts_over_nuts_sd"])),
                          "network_max_abs_median_diff": max(map(abs, v["network"]["median_minus_nuts_over_nuts_sd"]))}
                      for k, v in results.items()}, indent=1))


def cmd_regate(args):
    """Recompute diagnostics.json of finished references from their stored traces, without rounding."""
    import arviz as az
    for folder in sorted((Path(args.evidence) / "references").iterdir()):
        trace = Path(args.payload) / folder.name / "trace.npz"
        if not trace.exists():
            continue
        z = np.load(trace)
        names = [str(n) for n in z["names"]]
        posterior = {n: z["parameters"][:, :, j] for j, n in enumerate(names)}
        stats = {k: z[k] for k in ("diverging", "tree_depth", "acceptance_rate", "n_steps", "reached_max_treedepth", "energy",
                                   "step_size", "lp") if k in z.files}
        idata = az.from_dict({"posterior": posterior, "sample_stats": stats})
        diagnostics = gates(idata, names)
        base.write_json(folder / "diagnostics.json", diagnostics)
        run = json.loads((folder / "run.json").read_text())
        run["mcmc_diagnostics_passed"] = diagnostics["passed"]
        base.write_json(folder / "run.json", run)
        print(folder.name, {k: diagnostics[k] for k in ("r_hat_max", "ess_bulk_min", "ess_tail_min", "divergences", "passed")})


def main():
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "reference", "compare", "regate"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", default=str(EVIDENCE))
        p.add_argument("--ablation-payload", default="/home/claude/payloads/misspec-2026-11-29")
        if name == "regate":
            p.add_argument("--payload", default="/home/claude/payloads/nuts-2026-12-13")
        if name == "reference":
            p.add_argument("--model", required=True, choices=["D1", "D2", "twofactor", "twofactor-informative", "twofactor-cap25"])
            p.add_argument("--case", default="market")
            p.add_argument("--payload", default="/home/claude/payloads/nuts-2026-12-13")
            p.add_argument("--draws", type=int, default=2000)
            p.add_argument("--tune", type=int, default=1500)
            p.add_argument("--chains", type=int, default=4)
            p.add_argument("--target-accept", type=float, default=.9)
            p.add_argument("--seed", type=int, default=SEED)
            p.add_argument("--start", help="JSON file with a 'start' list in sampled coordinates (two-factor model)")
            p.add_argument("--init-network", type=int, default=0, help="chains started from network draws (D1, D2)")
            p.add_argument("--tag", default="", help="suffix of the reference folder, for a distinct run identity")
            p.add_argument("--init", default="adapt_diag", choices=["adapt_diag", "adapt_full"],
                           help="mass-matrix adaptation: diagonal, or dense for strongly correlated posteriors")
    args = parser.parse_args()
    {"validate": cmd_validate, "reference": cmd_reference, "compare": cmd_compare, "regate": cmd_regate}[args.command](args)


if __name__ == "__main__":
    main()
