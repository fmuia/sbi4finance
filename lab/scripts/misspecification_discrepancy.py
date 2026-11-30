"""Structured discrepancy for the Heston SPX notebook (step 3 of lab/plans/MISSPECIFICATION-PLAN.md).

Observation model, with theta the five Heston parameters:

    y = P(theta) + delta + eps,   eps_i ~ N(0, (c b_i)^2),   delta = a * s * g,
    g ~ GP(0, k),  k(i, j) = exp(-(z_i - z_j)^2 / (2 ell^2)) * (omega + (1 - omega) [T_i == T_j]),

where z = log(K/F)/sqrt(T) is standardized log-moneyness, b_i the half-spread and s_i the Black vega of
quote i per basis point of volatility, at the SPX implied volatility. a is then the discrepancy amplitude in
basis points of implied volatility, ell its length scale in z, and omega the share of the discrepancy that has
the same shape at every maturity. b and s are fixed design constants. The likelihood stays Gaussian:

    y ~ N(P(theta), c^2 diag(b^2) + a^2 (s s^T) * K(ell, omega)),

so PyMC gives an exact reference. Priors: the notebook's Heston bounds; log c, log a, log ell uniform on
[log 0.25, log 30], [log 10, log 1000], [log 0.1, log 2]; omega uniform on [0, 1].

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  design      design constants; maximum-likelihood fits of the i.i.d. and discrepancy models to the panel cases
  reference   PyMC DEMetropolisZ reference under the discrepancy model
  train       fit the network with fresh noise and discrepancy draws in every batch
  evaluate    holdout coverage, and the panel cases against PyMC
  report      predictive checks, figures and results.json
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402

SEED = base.SEED
PHYSICAL = base.PHYSICAL
EXTRA = ["log_c", "log_a", "log_ell", "omega"]
NAMES = PHYSICAL + EXTRA
EXTRA_BOUNDS = np.array([[np.log(.25), np.log(30.)], [np.log(10.), np.log(1000.)], [np.log(.1), np.log(2.)], [0., 1.]])
C_BOUNDS = (.25, 30.)
ELL_GRID = np.exp(np.linspace(EXTRA_BOUNDS[2, 0], EXTRA_BOUNDS[2, 1], 512))
# Model variants. D1: the first round. D2: the prior floor of a falls to 1 basis point, so data without a
# discrepancy are representable, and the network infers logit(omega), so its draws respect [0, 1].
VARIANTS = {"D1": {"log_a": (np.log(10.), np.log(1000.)), "omega_target": "omega", "reference_prefix": ""},
            "D2": {"log_a": (np.log(1.), np.log(1000.)), "omega_target": "logit_omega", "reference_prefix": "D2-"}}
VARIANT = "D1"
NET_NAMES = list(NAMES)


def set_variant(name):
    global VARIANT, NET_NAMES
    VARIANT = name
    EXTRA_BOUNDS[1] = VARIANTS[name]["log_a"]
    NET_NAMES = PHYSICAL + ["log_c", "log_a", "log_ell", VARIANTS[name]["omega_target"]]


def to_network(values):
    values = np.array(values, dtype=float, copy=True)
    if VARIANTS[VARIANT]["omega_target"] == "logit_omega":
        omega = np.clip(values[..., 8], 1e-6, 1 - 1e-6)
        values[..., 8] = np.log(omega) - np.log1p(-omega)
    return values


def from_network(values):
    values = np.array(values, dtype=float, copy=True)
    if VARIANTS[VARIANT]["omega_target"] == "logit_omega":
        values[..., 8] = 1 / (1 + np.exp(-values[..., 8]))
    return values
JITTER = 1e-6
ABLATION = LAB / "evidence" / "pilot-results" / "2026-11-29" / "misspecification-ablation"


def bounds():
    """Uniform bounds in the network's and PyMC's coordinates."""
    return np.vstack([base.prior_bounds("narrow")[:5], EXTRA_BOUNDS])


def natural(values):
    """theta, log c, log a, log ell, rho -> theta, c, a, ell, rho."""
    values = np.array(values, dtype=float, copy=True)
    values[..., 5:8] = np.exp(values[..., 5:8])
    return values


NATURAL_LABELS = ["$v_0$", r"$\kappa$", r"$\theta$", r"$\nu$", r"$\rho$", "$c$", "$a$ (bp vol)", r"$\ell$", r"$\omega$"]


def design_constants():
    from scipy import optimize, stats
    records = base.read_task()["records"]
    F, K, T, D = (np.asarray(records[k], float) for k in ("forward", "strike", "maturity", "discount"))
    put = np.asarray(records["option_type"]) == "put"
    y = base.panel_observations()["market"]

    def black(sigma, i):
        d1 = (np.log(F[i] / K[i]) + .5 * sigma ** 2 * T[i]) / (sigma * np.sqrt(T[i]))
        d2 = d1 - sigma * np.sqrt(T[i])
        call = D[i] * (F[i] * stats.norm.cdf(d1) - K[i] * stats.norm.cdf(d2))
        return call - D[i] * (F[i] - K[i]) if put[i] else call

    vol = np.array([optimize.brentq(lambda s: black(s, i) - y[i], 1e-4, 5.) for i in range(63)])
    d1 = (np.log(F / K) + .5 * vol ** 2 * T) / (vol * np.sqrt(T))
    vega_bp = D * F * stats.norm.pdf(d1) * np.sqrt(T) * 1e-4
    z = np.log(K / F) / np.sqrt(T)
    maturity = np.unique(T, return_inverse=True)[1]
    return {"z": z, "maturity_index": maturity, "half_spread": np.asarray(records["half_spread"], float),
            "vega_per_bp": vega_bp, "spx_implied_vol": vol, "log_moneyness": np.log(K / F), "maturity": T}


DESIGN = None


def design():
    global DESIGN
    if DESIGN is None:
        DESIGN = design_constants()
    return DESIGN


def kernel(ell, rho):
    d = design()
    dz2 = (d["z"][:, None] - d["z"][None, :]) ** 2
    same = (d["maturity_index"][:, None] == d["maturity_index"][None, :]).astype(float)
    ell, rho = np.asarray(ell, float), np.asarray(rho, float)
    return (np.exp(-.5 * dz2 / ell[..., None, None] ** 2)
            * (rho[..., None, None] + (1 - rho[..., None, None]) * same))


def covariance(c, a, ell, rho):
    d = design()
    s, b = d["vega_per_bp"], d["half_spread"]
    return np.diag((c * b) ** 2) + a ** 2 * np.outer(s, s) * kernel(ell, rho) + JITTER * np.diag(b ** 2)


def gaussian_loglik(y, mean, cov):
    L = np.linalg.cholesky(cov)
    w = np.linalg.solve(L, y - mean)
    return float(-.5 * w @ w - np.log(np.diag(L)).sum() - 31.5 * np.log(2 * np.pi))


class GridFactors:
    """Cholesky factors of the shared and per-maturity kernels on a fine grid of ell.

    delta = a s * (sqrt(rho) L_shared(ell) xi_1 + sqrt(1 - rho) L_maturity(ell) xi_2) has covariance
    a^2 (s s^T) * K(ell, rho). ell is drawn on 512 log-spaced values; neighbours differ by 0.6%.
    """

    def __init__(self):
        eye = np.eye(63)
        self.shared = np.linalg.cholesky(kernel(ELL_GRID, np.ones_like(ELL_GRID)) + JITTER * eye)
        self.maturity = np.linalg.cholesky(kernel(ELL_GRID, np.zeros_like(ELL_GRID)) + JITTER * eye)

    def draw(self, u, xi_1, xi_2):
        """u: (n, 3) uniforms for a, ell, rho; returns log a, log ell (grid), rho and delta in price units."""
        log_a = EXTRA_BOUNDS[1, 0] + u[:, 0] * (EXTRA_BOUNDS[1, 1] - EXTRA_BOUNDS[1, 0])
        index = np.minimum((u[:, 1] * len(ELL_GRID)).astype(int), len(ELL_GRID) - 1)
        rho = u[:, 2]
        g = np.empty_like(xi_1)
        for start in range(0, len(u), 2048):
            sl = slice(start, start + 2048)
            g[sl] = (np.sqrt(rho[sl])[:, None] * np.einsum("nij,nj->ni", self.shared[index[sl]], xi_1[sl])
                     + np.sqrt(1 - rho[sl])[:, None] * np.einsum("nij,nj->ni", self.maturity[index[sl]], xi_2[sl]))
        delta = np.exp(log_a)[:, None] * design()["vega_per_bp"] * g
        return log_a, np.log(ELL_GRID[index]), rho, delta


def latents(bank, split, rows=None):
    """Common random numbers: the bank's c and noise draws, plus seeded discrepancy draws per split."""
    n = len(bank[f"u_{split}"])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 30, ["train", "validation", "test"].index(split)]))
    u, xi_1, xi_2 = rng.uniform(size=(n, 3)), rng.standard_normal((n, 63)), rng.standard_normal((n, 63))
    sl = slice(None) if rows is None else slice(0, rows)
    return bank[f"u_{split}"][sl], bank[f"eps_{split}"][sl], u[sl], xi_1[sl], xi_2[sl]


def log_c_from_u(u):
    return EXTRA_BOUNDS[0, 0] + u * (EXTRA_BOUNDS[0, 1] - EXTRA_BOUNDS[0, 0])


def simulate_split(bank, split, factors, rows=None):
    sl = slice(None) if rows is None else slice(0, rows)
    theta, clean = bank[f"theta_{split}"][sl], bank[f"prices_{split}"][sl]
    u_c, eps, u, xi_1, xi_2 = latents(bank, split, rows)
    log_c = log_c_from_u(u_c)
    log_a, log_ell, rho, delta = factors.draw(u, xi_1, xi_2)
    raw = clean + delta + np.exp(log_c)[:, None] * design()["half_spread"] * eps
    return np.c_[theta, log_c, log_a, log_ell, rho], raw, delta


# ------------------------------------------------------------------------------------------------ design

def cmd_design(args):
    from scipy import optimize
    pilot = base.make_pilot("wide")
    d = design()
    observations = base.panel_observations()
    ls = dict(np.load(Path(args.ablation_payload) / "least-squares-checks.npz"))
    b_lo, b_hi = pilot.bounds[:5, 0], pilot.bounds[:5, 1]

    def nll(x, y, discrepancy):
        theta = x[:5]
        if np.any(theta <= b_lo) or np.any(theta >= b_hi):
            return 1e12
        c = np.exp(x[5])
        if discrepancy:
            cov = covariance(c, np.exp(x[6]), np.exp(x[7]), 1 / (1 + np.exp(-x[8])))
        else:
            cov = np.diag((c * d["half_spread"]) ** 2)
        try:
            return -gaussian_loglik(y, pilot.prices(np.r_[theta, 1.0]), cov)
        except np.linalg.LinAlgError:
            return 1e12

    fits = {}
    for case, y in observations.items():
        theta0 = ls[f"{case}_theta_ls"]
        iid = optimize.minimize(nll, np.r_[theta0, 0.], args=(y, False), method="Powell",
                                options={"maxfev": 4000, "xtol": 1e-6, "ftol": 1e-9})
        best = None
        for start in ([0., np.log(50.), np.log(.3), 0.], [0., np.log(50.), np.log(.15), 2.], [0., np.log(200.), np.log(1.), -2.]):
            res = optimize.minimize(nll, np.r_[iid.x[:5], start], args=(y, True), method="Powell",
                                    options={"maxfev": 6000, "xtol": 1e-6, "ftol": 1e-9})
            best = res if best is None or res.fun < best.fun else best
        x = best.x
        fits[case] = {"iid": {"neg_log_lik": iid.fun, "theta": iid.x[:5], "c": float(np.exp(iid.x[5]))},
                      "discrepancy": {"neg_log_lik": best.fun, "theta": x[:5], "c": float(np.exp(x[5])),
                                      "a_bp": float(np.exp(x[6])), "ell": float(np.exp(x[7])),
                                      "omega": float(1 / (1 + np.exp(-x[8])))},
                      "log_lik_gain": iid.fun - best.fun}
        print(case, json.dumps(fits[case], default=base._jsonable), flush=True)
    out = {"format": "misspecification_discrepancy_design_v1", "seed": SEED,
           "model": __doc__.split("Run from")[0].strip(),
           "bounds": {name: bound for name, bound in zip(NAMES, bounds().tolist())},
           "ell_grid": {"values": len(ELL_GRID), "range": [ELL_GRID[0], ELL_GRID[-1]]}, "jitter_relative_to_b2": JITTER,
           "constants": {k: v for k, v in d.items()},
           "half_spread_in_bp_of_vol": {"median": float(np.median(d["half_spread"] / d["vega_per_bp"])),
                                        "range": [float(np.min(d["half_spread"] / d["vega_per_bp"])),
                                                  float(np.max(d["half_spread"] / d["vega_per_bp"]))]},
           "maximum_likelihood": fits, "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(Path(args.evidence) / "design.json", out)


def cmd_units(args):
    """Maximum-likelihood comparison of discrepancy units on the SPX quotes: SPX vegas, half-spreads, flat 20% vegas."""
    from scipy import optimize, stats
    pilot = base.make_pilot("wide")
    d = design()
    records = base.read_task()["records"]
    F, K, T, D = (np.asarray(records[k], float) for k in ("forward", "strike", "maturity", "discount"))
    d1 = (np.log(F / K) + .5 * .2 ** 2 * T) / (.2 * np.sqrt(T))
    scales = {"vega_at_spx_vol_per_bp": d["vega_per_bp"], "half_spread": d["half_spread"],
              "vega_at_flat_20pct_per_bp": D * F * stats.norm.pdf(d1) * np.sqrt(T) * 1e-4}
    y = base.panel_observations()["market"]
    theta0 = np.asarray(json.loads((Path(args.evidence) / "design.json").read_text())["maximum_likelihood"]["market"]["iid"]["theta"])
    b_lo, b_hi = pilot.bounds[:5, 0], pilot.bounds[:5, 1]

    def nll(x, scale):
        if np.any(x[:5] <= b_lo) or np.any(x[:5] >= b_hi):
            return 1e12
        c, a, ell, omega = np.exp(x[5]), np.exp(x[6]), np.exp(x[7]), 1 / (1 + np.exp(-x[8]))
        cov = np.diag((c * d["half_spread"]) ** 2) + a ** 2 * np.outer(scale, scale) * kernel(ell, omega)
        try:
            return -gaussian_loglik(y, pilot.prices(np.r_[x[:5], 1.0]), cov + JITTER * np.diag(d["half_spread"] ** 2))
        except np.linalg.LinAlgError:
            return 1e12

    iid = json.loads((Path(args.evidence) / "design.json").read_text())["maximum_likelihood"]["market"]["iid"]["neg_log_lik"]
    out = {"format": "misspecification_discrepancy_units_v1", "case": "market", "iid_neg_log_lik": iid, "fits": {}}
    for name, scale in scales.items():
        a0 = np.log(10.) if name == "half_spread" else np.log(50.)
        best = None
        for start in ([0., a0, np.log(.3), 0.], [0., a0, np.log(.15), 2.], [0., a0, np.log(1.), -2.]):
            res = optimize.minimize(nll, np.r_[theta0, start], args=(scale,), method="Powell",
                                    options={"maxfev": 6000, "xtol": 1e-6, "ftol": 1e-9})
            best = res if best is None or res.fun < best.fun else best
        x = best.x
        out["fits"][name] = {"neg_log_lik": best.fun, "log_lik_gain_over_iid": iid - best.fun, "c": float(np.exp(x[5])),
                             "a": float(np.exp(x[6])), "ell": float(np.exp(x[7])), "omega": float(1 / (1 + np.exp(-x[8]))),
                             "theta": x[:5]}
        print(name, json.dumps(out["fits"][name], default=base._jsonable), flush=True)
    base.write_json(Path(args.evidence) / "units.json", out)


# --------------------------------------------------------------------------------------------- reference

def cmd_reference(args):
    from sbi4finance.calibration import reference
    pilot = base.make_pilot("wide")
    y = base.panel_observations()[args.case]
    box = bounds()
    name = VARIANTS[VARIANT]["reference_prefix"] + (args.name or args.case)
    evidence, payload = Path(args.evidence) / "references" / name, Path(args.payload) / "references" / name
    if (evidence / "run.json").exists():
        raise FileExistsError("reference outputs are immutable")
    payload.mkdir(parents=True, exist_ok=True)
    calls = 0

    def likelihood(point):
        nonlocal calls
        calls += 1
        theta, (log_c, log_a, log_ell, rho) = point[:5], point[5:]
        cov = covariance(np.exp(log_c), np.exp(log_a), np.exp(log_ell), np.clip(rho, 0., 1.))
        return gaussian_loglik(y, pilot.prices(np.r_[theta, 1.0]), cov)

    started = time.time()
    run = {"format": "misspecification_discrepancy_reference_v1", "variant": VARIANT, "case": args.case, "names": NAMES,
           "bounds": box.tolist(),
           "seed": args.seed, "tune": args.tune, "draws": args.draws, "chains": 4, "cores": 1,
           "sampler": "PyMC DEMetropolisZ via sbi4finance.calibration.reference; data-only Powell initialization; "
                      "uniform priors in the sampled coordinates", "status": "started",
           "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(evidence / "run.json", run)
    init = reference.data_fit_initialization(likelihood, box, 4, args.seed, fit_starts=4, fit_budget=args.fit_budget)
    base.write_json(evidence / "initialization.json", init)
    idata = reference.sample_deterministic_reference(likelihood, box, NAMES, draws=args.draws, tune=args.tune, chains=4,
                                                     cores=1, seed=args.seed, progressbar=False, initialization=init)
    draws = np.asarray(idata["posterior"]["parameters"].transpose("chain", "draw", "parameter").values)
    np.savez_compressed(payload / "chains.npz", parameters=draws)
    diagnostics = reference.chain_diagnostics(idata)
    thin = max(1, args.draws // 500)
    np.savez_compressed(evidence / "display-draws.npz", parameters=draws[:, ::thin], names=np.array(NAMES))
    flat = natural(draws.reshape(-1, 9))
    run.update(status="complete", seconds=time.time() - started, likelihood_evaluations=calls,
               chains_sha256=base.digest(payload / "chains.npz"), chains_path=str(payload / "chains.npz"),
               display_thinning=thin, mcmc_diagnostics_passed=diagnostics["mcmc_diagnostics_passed"],
               summary_natural_units={"mean": flat.mean(0), "sd": flat.std(0, ddof=1),
                                      "q05_50_95": np.quantile(flat, [.05, .5, .95], axis=0)})
    base.write_json(evidence / "diagnostics.json", diagnostics)
    base.write_json(evidence / "run.json", run)
    print(json.dumps({k: run[k] for k in ("seconds", "likelihood_evaluations", "mcmc_diagnostics_passed")}))
    print(json.dumps(run["summary_natural_units"], default=base._jsonable))


# ------------------------------------------------------------------------------------------------- train

def _workflow():
    import bayesflow as bf
    adapter = bf.Adapter().concatenate(NET_NAMES, into="inference_variables").rename("observations", "inference_conditions")
    return bf.BasicWorkflow(adapter=adapter, standardize="inference_variables",
                            inference_network=bf.networks.FlowMatching(subnet_kwargs={"widths": (128,) * 3, "dropout": .1}))


def _pack(truth, observations):
    truth = to_network(truth)
    data = {name: truth[:, [i]].astype(np.float32) for i, name in enumerate(NET_NAMES)}
    data["observations"] = np.asarray(observations, dtype=np.float32)
    return data


def cmd_train(args):
    import keras
    run_name = f"{VARIANT}-discrepancy{args.tag}"
    out = Path(args.payload) / "models" / run_name
    if (out / "best.keras").exists():
        raise FileExistsError("trained runs are immutable")
    out.mkdir(parents=True, exist_ok=True)
    bank, factors, spreads = base.load_bank(args.ablation_payload), GridFactors(), design()["half_spread"]
    epochs = 2 if args.smoke else args.epochs
    truth, raw, _ = simulate_split(bank, "train", factors)
    pre = base.Preprocessor(True, "zca", spreads).fit(raw[:base.WHITENING_ROWS])
    train = _pack(truth, pre(raw))
    train["clean_prices"] = bank["prices_train"]
    v_truth, v_raw, _ = simulate_split(bank, "validation", factors)
    validation = _pack(v_truth, pre(v_raw))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 40, args.seed]))

    def augment(batch):
        if "clean_prices" not in batch:
            return batch
        batch = dict(batch)
        clean = np.asarray(batch.pop("clean_prices"), dtype=np.float64)
        n = len(clean)
        log_c = log_c_from_u(rng.uniform(size=n))
        log_a, log_ell, rho, delta = factors.draw(rng.uniform(size=(n, 3)), rng.standard_normal((n, 63)),
                                                  rng.standard_normal((n, 63)))
        noisy = clean + delta + np.exp(log_c)[:, None] * spreads * rng.standard_normal((n, 63))
        batch["observations"] = pre(noisy).astype(np.float32)
        extra = to_network(np.column_stack([np.zeros((n, 5)), log_c, log_a, log_ell, rho]))[:, 5:]
        for k, name in enumerate(NET_NAMES[5:]):
            batch[name] = extra[:, [k]].astype(np.float32)
        return batch

    keras.utils.set_random_seed(SEED + 100 + args.seed)
    workflow = _workflow()
    history_rows, best = [], {"loss": np.inf, "epoch": None, "weights": None}
    started = time.time()

    class Track(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = {k: float(v) for k, v in (logs or {}).items()}
            history_rows.append({"epoch": epoch + 1, **logs, "seconds": time.time() - started})
            if logs.get("val_loss", np.inf) < best["loss"]:
                best.update(loss=logs["val_loss"], epoch=epoch + 1, weights=[w.copy() for w in self.model.get_weights()])
            if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                print(f"{run_name} epoch {epoch + 1}: {logs} ({time.time() - started:.0f}s)", flush=True)
                base.write_json(out / "history.json", history_rows)

    workflow.fit_offline(data=train, validation_data=validation, epochs=epochs, batch_size=base.BATCH,
                         augmentations=augment, callbacks=[Track()], verbose=0)
    approximator = workflow.estimator
    approximator.save(out / "final.keras")
    final_weights = approximator.get_weights()
    approximator.set_weights(best["weights"])
    approximator.save(out / "best.keras")
    approximator.set_weights(final_weights)
    with open(out / "preprocessor.pkl", "wb") as stream:
        pickle.dump(pre, stream)
    record = {"format": "misspecification_discrepancy_training_v1", "run": run_name, "variant": VARIANT,
              "names": NAMES, "network_names": NET_NAMES,
              "bounds": bounds().tolist(), "train_rows": len(raw), "validation_rows": len(v_raw),
              "whitening_rows": base.WHITENING_ROWS, "epochs": epochs, "batch_size": base.BATCH,
              "noise": "fresh c, eps and discrepancy draws in every batch", "preprocessing": "rescale by b, then ZCA",
              "network": "FlowMatching, MLP 3x128, dropout 0.1", "keras_seed": SEED + 100 + args.seed,
              "selected_epoch": best["epoch"], "selected_val_loss": best["loss"],
              "final_val_loss": history_rows[-1].get("val_loss"), "seconds": time.time() - started,
              "bank_sha256": base.digest(Path(args.ablation_payload) / "bank.npz"),
              "best_sha256": base.digest(out / "best.keras"), "smoke": bool(args.smoke),
              "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(out / "training.json", record)
    base.write_json(Path(args.evidence) / "runs" / run_name / "training.json", record)
    base.write_json(Path(args.evidence) / "runs" / run_name / "history.json", history_rows)
    print(json.dumps({k: record[k] for k in ("run", "selected_epoch", "selected_val_loss", "final_val_loss", "seconds")}))


# ---------------------------------------------------------------------------------------------- evaluate

def reference_name(case, evidence, references=None):
    """The longer run <case>-long replaces the first run <case> once it exists."""
    root = Path(references or Path(evidence) / "references")
    prefix = VARIANTS[VARIANT]["reference_prefix"]
    for name in (f"{prefix}{case}-long", f"{prefix}{case}"):
        if (root / name / "display-draws.npz").exists():
            return root / name
    return None


def reference_draws(case, evidence, references=None):
    path = reference_name(case, evidence, references)
    if path is None:
        return None
    with np.load(path / "display-draws.npz") as stored:
        return stored["parameters"].reshape(-1, 9)


def cmd_evaluate(args):
    import bayesflow  # noqa: F401
    import keras
    run_name = f"{VARIANT}-discrepancy{args.tag}"
    models = Path(args.payload) / "models" / run_name
    with open(models / "preprocessor.pkl", "rb") as stream:
        pre = pickle.load(stream)
    box = bounds()
    keras.utils.set_random_seed(SEED + 300)
    approximator = keras.saving.load_model(models / f"{args.checkpoint}.keras")

    def sample(raw, count):
        values = approximator.sample(conditions={"observations": pre(raw).astype(np.float32)}, num_samples=count)
        return from_network(np.concatenate([np.asarray(values[name], dtype=float) for name in NET_NAMES], axis=-1))

    started = time.time()
    bank, factors = base.load_bank(args.ablation_payload), GridFactors()
    truth, raw, _ = simulate_split(bank, "test", factors, args.test_rows)
    draws = sample(raw, args.test_draws)
    levels = np.round(np.arange(.05, 1.0, .05), 2)
    coverage = np.array([((truth >= np.quantile(draws, (1 - q) / 2, axis=1))
                          & (truth <= np.quantile(draws, (1 + q) / 2, axis=1))).mean(0) for q in levels])
    prior_sd = (box[:, 1] - box[:, 0]) / np.sqrt(12)
    result = {"format": "misspecification_discrepancy_evaluation_v1", "run": run_name, "checkpoint": args.checkpoint,
              "names": NAMES, "holdout": {"rows": len(truth), "draws": args.test_draws, "levels": levels,
              "coverage": coverage, "max_coverage_error": np.abs(coverage - levels[:, None]).max(0),
              "posterior_mean_rmse_over_prior_sd": np.sqrt(((draws.mean(1) - truth) ** 2).mean(0)) / prior_sd,
              "outside_prior_fraction": float(((draws < box[:, 0]) | (draws > box[:, 1])).any(-1).mean())},
              "cases": {}}
    stored = {"holdout_mean": draws.mean(1), "holdout_truth": truth}
    for case, y in base.panel_observations().items():
        neural = sample(y[None], args.case_draws)[0]
        stored[case] = neural[::max(1, args.case_draws // 2048)]
        ref = reference_draws(case, args.evidence, args.references)
        entry = {"neural_mean": neural.mean(0), "neural_q05_50_95": np.quantile(neural, [.05, .5, .95], axis=0),
                 "outside_prior_fraction": float(((neural < box[:, 0]) | (neural > box[:, 1])).any(-1).mean())}
        if ref is not None:
            entry.update(base.compare(neural, ref, box))
            entry["reference"] = reference_name(case, args.evidence, args.references).name
        result["cases"][case] = entry
    result["seconds"] = time.time() - started
    out = Path(args.evidence) / "runs" / run_name
    base.write_json(out / f"evaluation-{args.checkpoint}.json", result)
    np.savez_compressed(out / f"draws-{args.checkpoint}.npz", **stored)
    print(run_name, args.checkpoint, "coverage error", np.round(result["holdout"]["max_coverage_error"], 3).tolist())
    for case, entry in result["cases"].items():
        print("  ", case, "mean", np.round(natural(entry["neural_mean"]), 4).tolist(),
              "SME", np.round(entry.get("standardized_mean_error", np.full(9, np.nan)), 2).tolist())


def cmd_local(args):
    """Network accuracy near the SPX posterior, on data simulated from the discrepancy model.

    Parameters are PyMC posterior draws for the SPX quotes; each data set is P(theta) + delta + eps drawn from the
    model at those parameters. These data sets resemble SPX but lie on the simulator's support by construction.
    """
    import bayesflow  # noqa: F401
    import keras
    run_name = f"{VARIANT}-discrepancy{args.tag}"
    models = Path(args.payload) / "models" / run_name
    with open(models / "preprocessor.pkl", "rb") as stream:
        pre = pickle.load(stream)
    keras.utils.set_random_seed(SEED + 400)
    approximator = keras.saving.load_model(models / f"{args.checkpoint}.keras")
    ref = reference_draws("market", args.evidence, args.references)
    rng = np.random.default_rng(SEED + 401)
    truth = ref[rng.choice(len(ref), args.cases, replace=False)]
    pilot = base.make_pilot("wide")
    data = np.array([pilot.prices(np.r_[row[:5], 1.0])
                     + np.linalg.cholesky(covariance(np.exp(row[5]), np.exp(row[6]), np.exp(row[7]), np.clip(row[8], 0, 1)))
                     @ rng.standard_normal(63) for row in truth])
    values = approximator.sample(conditions={"observations": pre(data).astype(np.float32)}, num_samples=args.draws)
    draws = from_network(np.concatenate([np.asarray(values[name], dtype=float) for name in NET_NAMES], axis=-1))
    ref_sd = ref.std(0, ddof=1)
    coverage = {f"{int(100 * q)}": ((truth >= np.quantile(draws, (1 - q) / 2, axis=1))
                                    & (truth <= np.quantile(draws, (1 + q) / 2, axis=1))).mean(0) for q in (.5, .9)}
    spx = approximator.sample(conditions={"observations": pre(base.panel_observations()["market"][None]).astype(np.float32)},
                              num_samples=args.draws)
    spx = from_network(np.concatenate([np.asarray(spx[name], dtype=float) for name in NET_NAMES], axis=-1))[0]
    result = {"format": "misspecification_discrepancy_local_v1", "run": run_name, "checkpoint": args.checkpoint,
              "reference": reference_name("market", args.evidence, args.references).name, "names": NAMES,
              "cases": args.cases, "draws": args.draws,
              "median_error_over_reference_sd": {"median": np.median((np.median(draws, 1) - truth) / ref_sd, 0),
                                                 "mean_abs": np.mean(np.abs(np.median(draws, 1) - truth) / ref_sd, 0)},
              "coverage": coverage, "width90_over_reference_width90":
                  np.median(np.diff(np.quantile(draws, [.05, .95], axis=1), axis=0)[0], 0)
                  / np.diff(np.quantile(ref, [.05, .95], axis=0), axis=0)[0],
              "spx_median_minus_reference_median_over_sd": (np.median(spx, 0) - np.median(ref, 0)) / ref_sd}
    out = Path(args.evidence) / "runs" / run_name
    base.write_json(out / f"local-{args.checkpoint}.json", result)
    np.savez_compressed(out / f"local-{args.checkpoint}.npz", truth=truth, network_median=np.median(draws, 1),
                        network_q05=np.quantile(draws, .05, axis=1), network_q95=np.quantile(draws, .95, axis=1))
    print(run_name, "median error / ref sd", np.round(result["median_error_over_reference_sd"]["median"], 2).tolist())
    print("  coverage 50/90", np.round(coverage["50"], 2).tolist(), np.round(coverage["90"], 2).tolist())
    print("  SPX median gap / ref sd", np.round(result["spx_median_minus_reference_median_over_sd"], 2).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("design", "units", "reference", "train", "evaluate", "local", "report"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", required=True)
        p.add_argument("--payload", default=None)
        p.add_argument("--variant", choices=list(VARIANTS), default="D1")
        p.add_argument("--ablation-payload", default="/home/claude/payloads/misspec-2026-11-29",
                       help="payload of the ablation: its bank and least-squares cache are reused")
        if name == "reference":
            p.add_argument("--case", choices=base.CASES, default="market")
            p.add_argument("--seed", type=int, default=SEED)
            p.add_argument("--tune", type=int, default=4000)
            p.add_argument("--draws", type=int, default=10000)
            p.add_argument("--fit-budget", type=int, default=4000)
            p.add_argument("--name", default=None, help="output name, e.g. market-long for a longer run")
        if name in ("train", "evaluate", "local"):
            p.add_argument("--tag", default="")
        if name == "local":
            p.add_argument("--checkpoint", default="best")
            p.add_argument("--cases", type=int, default=100)
            p.add_argument("--draws", type=int, default=1000)
            p.add_argument("--references", default=None)
        if name == "train":
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--smoke", action="store_true")
        if name == "evaluate":
            p.add_argument("--checkpoint", default="best")
            p.add_argument("--test-rows", type=int, default=300)
            p.add_argument("--test-draws", type=int, default=200)
            p.add_argument("--case-draws", type=int, default=4096)
            p.add_argument("--references", default=None, help="directory of the discrepancy references")
    args = parser.parse_args()
    set_variant(args.variant)
    {"design": cmd_design, "units": cmd_units, "reference": cmd_reference, "train": cmd_train, "evaluate": cmd_evaluate,
     "local": cmd_local, "report": lambda a: cmd_report(a)}[args.command](args)


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from sbi4f_tutorial.shared import plots
        plots.style()
    except Exception:
        pass
    evidence, payload = Path(args.evidence), Path(args.payload)
    figures = evidence / "discrepancy-figures"
    figures.mkdir(parents=True, exist_ok=True)
    d = design()
    b, s, z, maturity = d["half_spread"], d["vega_per_bp"], d["z"], d["maturity"]
    unique_t = np.unique(maturity)
    order = [np.flatnonzero(maturity == t)[np.argsort(z[maturity == t])] for t in unique_t]
    pilot = base.make_pilot("wide")
    observations = base.panel_observations()
    design_record = json.loads((evidence / "design.json").read_text())
    results = {"format": "misspecification_discrepancy_results_v1", "maximum_likelihood": design_record["maximum_likelihood"],
               "references": {}, "runs": {}}
    references = {case: reference_draws(case, evidence) for case in base.CASES}
    references = {k: v for k, v in references.items() if v is not None}
    with np.load(ABLATION / "references" / "market-wide" / "display-draws.npz") as stored:
        iid_wide = stored["parameters"].reshape(-1, 6)
    for case, draws in references.items():
        run = json.loads((reference_name(case, evidence) / "run.json").read_text())
        flat = natural(draws)
        results["references"][case] = {"run": reference_name(case, evidence).name, "mean": flat.mean(0), "sd": flat.std(0, ddof=1),
                                       "q05_50_95": np.quantile(flat, [.05, .5, .95], axis=0),
                                       "mcmc_diagnostics_passed": run.get("mcmc_diagnostics_passed"),
                                       "seconds": run.get("seconds")}
    cmap = plt.get_cmap("viridis")

    # Figure 1: the SPX residual in volatility units, the discrepancy at the maximum-likelihood fit, and what remains.
    fit = design_record["maximum_likelihood"]["market"]["discrepancy"]
    theta = np.asarray(fit["theta"], float)
    mean = pilot.prices(np.r_[theta, 1.0])
    y = observations["market"]
    cov_delta = fit["a_bp"] ** 2 * np.outer(s, s) * kernel(fit["ell"], fit["omega"])
    cov = covariance(fit["c"], fit["a_bp"], fit["ell"], fit["omega"])
    delta_hat = cov_delta @ np.linalg.solve(cov, y - mean)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for k, (t, idx) in enumerate(zip(unique_t, order)):
        color = cmap(k / (len(unique_t) - 1))
        axes[0].plot(z[idx], ((y - mean) / s)[idx], "o", ms=3.5, color=color)
        axes[0].plot(z[idx], (delta_hat / s)[idx], "-", lw=1.2, color=color, label=f"T = {t:.3f}")
        axes[1].plot(z[idx], ((y - mean - delta_hat) / b)[idx], "o-", ms=3, lw=.8, color=color)
    remainder = (y - mean - delta_hat) / b
    axes[0].axhline(0, color="black", lw=.8)
    axes[0].set(xlabel="standardized log-moneyness $z$", ylabel="residual, basis points of implied vol",
                title=f"SPX residual (dots) and fitted discrepancy (lines): $a$ = {fit['a_bp']:.0f} bp, "
                      f"$\\ell$ = {fit['ell']:.2f}, $\\omega$ = {fit['omega']:.2f}")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].axhline(0, color="black", lw=.8)
    axes[1].set(xlabel="standardized log-moneyness $z$", ylabel="remaining residual / half-spread",
                title=f"After the discrepancy: RMS {np.sqrt(np.mean(remainder ** 2)):.2f}, fitted $c$ = {fit['c']:.2f}")
    fig.tight_layout()
    fig.savefig(figures / "spx-discrepancy.png", dpi=130)
    plt.close(fig)
    results["spx_fit"] = {"remaining_rms_half_spreads": float(np.sqrt(np.mean(remainder ** 2))),
                          "discrepancy_rms_bp": float(np.sqrt(np.mean((delta_hat / s) ** 2)))}

    # Figure 2: posterior predictive checks of residual structure, i.i.d. model versus discrepancy model.
    rng = np.random.default_rng(SEED + 500)
    noise_dirs = _noise_directions(args.ablation_payload)

    def statistics(residual):
        lag = np.mean([np.corrcoef(residual[idx][:-1], residual[idx][1:])[0, 1] for idx in order])
        projection = residual @ noise_dirs
        return lag, float(np.sum(projection ** 2) / np.sum(residual ** 2))

    checks = {}
    models = {"i.i.d. noise, $c \\leq 30$": ("iid", iid_wide)}
    if "market" in references:
        models["discrepancy"] = ("discrepancy", natural(references["market"]))
    for label, (kind, draws) in models.items():
        pick = rng.choice(len(draws), 200, replace=False)
        observed, replicated = [], []
        for j in pick:
            row = draws[j]
            mu = pilot.prices(np.r_[row[:5], 1.0])
            if kind == "iid":
                rep = row[5] * b * rng.standard_normal(63)
            else:
                cov_j = covariance(row[5], row[6], row[7], np.clip(row[8], 0, 1))
                rep = np.linalg.cholesky(cov_j) @ rng.standard_normal(63)
            observed.append(statistics((y - mu) / b))
            replicated.append(statistics(rep / b))
        observed, replicated = np.array(observed), np.array(replicated)
        checks[label] = {"observed": observed, "replicated": replicated,
                         "p_value_lag1": float(np.mean(replicated[:, 0] >= observed[:, 0])),
                         "p_value_noise_share": float(np.mean(replicated[:, 1] <= observed[:, 1]))}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    colors = {"iid": "#1f4e79", "discrepancy": "#cc0000"}
    for label, check in checks.items():
        kind = models[label][0]
        for ax, k in zip(axes, (0, 1)):
            ax.hist(check["replicated"][:, k], bins=30, alpha=.45, color=colors[kind],
                    label=f"replicated, {label}")
            ax.axvline(np.median(check["observed"][:, k]), color=colors[kind], lw=2, ls="--",
                       label=f"SPX, {label}: p = {check['p_value_lag1' if k == 0 else 'p_value_noise_share']:.2f}")
    axes[0].set(xlabel="mean lag-1 correlation of residuals across adjacent strikes", ylabel="count",
                title="Posterior predictive check: residual smoothness")
    axes[1].set(xlabel="share of residual energy in the 26 noise directions", ylabel="count",
                title="Posterior predictive check: where the residual lives")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "predictive-checks.png", dpi=130)
    plt.close(fig)
    results["predictive_checks"] = {label: {k: v for k, v in check.items() if k.startswith("p_value")}
                                    | {"observed_median": np.median(check["observed"], 0),
                                       "replicated_q05_50_95": np.quantile(check["replicated"], [.05, .5, .95], axis=0)}
                                    for label, check in checks.items()}

    # Runs: evaluations against the references.
    runs = sorted(p.name for p in (evidence / "runs").iterdir() if p.is_dir()) if (evidence / "runs").exists() else []
    evaluations = {}
    for run in runs:
        path = evidence / "runs" / run / "evaluation-best.json"
        if not path.exists():
            continue
        evaluations[run] = json.loads(path.read_text())
        with np.load(evidence / "runs" / run / "draws-best.npz") as stored:
            evaluations[run]["draws"] = {k: stored[k] for k in stored.files}
        training = json.loads((evidence / "runs" / run / "training.json").read_text())
        results["runs"][run] = {"epochs": training["epochs"], "selected_epoch": training["selected_epoch"],
                                "selected_val_loss": training["selected_val_loss"],
                                "holdout_max_coverage_error": evaluations[run]["holdout"]["max_coverage_error"],
                                "holdout_posterior_mean_rmse_over_prior_sd": evaluations[run]["holdout"]["posterior_mean_rmse_over_prior_sd"],
                                "cases": {case: {k: v[k] for k in ("standardized_mean_error", "width_ratio", "outside_prior_fraction",
                                                                   "neural_mean", "reference_mean") if k in v}
                                          for case, v in evaluations[run]["cases"].items()}}

    # Figure 3: posteriors on SPX and on the synthetic control.
    run_colors = {"D1-discrepancy": "#cc0000", "D1-discrepancy-e300": "#7f0000"}
    fig, axes = plt.subplots(2, 9, figsize=(22, 5.5))
    for row, case in enumerate(("market", "synthetic-market-like")):
        ref = natural(references[case]) if case in references else None
        for j in range(9):
            ax = axes[row, j]
            series = [(run, natural(evaluations[run]["draws"][case])[:, j]) for run in evaluations]
            pool = np.concatenate([v for _, v in series] + ([ref[:, j]] if ref is not None else []))
            lo, hi = np.quantile(pool, [.005, .995])
            if case == "market" and j < 6:
                lo, hi = min(lo, np.quantile(iid_wide[:, j], .005)), max(hi, np.quantile(iid_wide[:, j], .995))
            bins = np.linspace(lo, hi, 50)
            for run, values in series:
                ax.hist(values, bins=bins, density=True, histtype="step", lw=1.4, color=run_colors.get(run, "#333333"), label=run)
            if ref is not None:
                ax.hist(ref[:, j], bins=bins, density=True, color="black", alpha=.3, label="PyMC, discrepancy model")
            if case == "market" and j < 6:
                ax.hist(iid_wide[:, j], bins=bins, density=True, histtype="step", color="black", ls=":", lw=1.2,
                        label="PyMC, i.i.d. noise, $c \\leq 30$")
            ax.set_yticks([])
            ax.set_xlabel(NATURAL_LABELS[j])
        axes[row, 0].set_ylabel("SPX" if case == "market" else "synthetic control")
        axes[row, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(figures / "posteriors.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: gaps to PyMC, per parameter, on SPX and on the control; the ablation's A5 for contrast.
    ablation = json.loads((ABLATION / "results.json").read_text())
    a5 = ablation["arms"]["A5-wide-c"]["checkpoints"]["best"]["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, metric, title in ((axes[0], "standardized_mean_error", "|mean gap| / PyMC SD"),
                              (axes[1], "width_ratio", "90% width, network / PyMC")):
        entries = [("A5 (i.i.d., c ≤ 30), SPX", a5["market"].get(metric), 6, "#999999", "//"),
                   ("A5 (i.i.d., c ≤ 30), control", a5["synthetic-market-like"].get(metric), 6, "#cccccc", "")]
        for run in evaluations:
            for case, hatch in (("market", "//"), ("synthetic-market-like", "")):
                v = evaluations[run]["cases"][case].get(metric)
                entries.append((f"{run}, {'SPX' if case == 'market' else 'control'}", v, 9, run_colors.get(run, "#333333"), hatch))
        width = .8 / len(entries)
        for k, (label, values, n, color, hatch) in enumerate(entries):
            if values is None:
                continue
            ax.bar(np.arange(n) + (k - len(entries) / 2 + .5) * width, np.asarray(values, float)[:n], width,
                   color=color, hatch=hatch, edgecolor="white", label=label)
        ax.axhline(1, color="black", lw=.8)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(9), NATURAL_LABELS, fontsize=8)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "gaps.png", dpi=130)
    plt.close(fig)

    # Figure 5: coverage on simulated holdouts from the discrepancy prior.
    fig, axes = plt.subplots(1, 9, figsize=(22, 3.2), sharey=True)
    for run, evaluation in evaluations.items():
        levels, coverage = np.asarray(evaluation["holdout"]["levels"]), np.asarray(evaluation["holdout"]["coverage"])
        for j in range(9):
            axes[j].plot(levels, coverage[:, j] - levels, color=run_colors.get(run, "#333333"), lw=1.3, label=run)
    for j in range(9):
        axes[j].axhline(0, color="black", lw=.8)
        axes[j].set(xlabel="nominal level", title=NATURAL_LABELS[j])
    axes[0].set_ylabel("empirical minus nominal")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(figures / "holdout-coverage.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: local accuracy near the SPX posterior (data simulated from the model at PyMC draws), and SPX itself.
    local_runs = [run for run in evaluations if (evidence / "runs" / run / "local-best.npz").exists()]
    if local_runs and "market" in references:
        run = local_runs[-1]
        with np.load(evidence / "runs" / run / "local-best.npz") as stored:
            local = {k: stored[k] for k in stored.files}
        ref = references["market"]
        spx_net = evaluations[run]["draws"]["market"]
        fig, axes = plt.subplots(1, 9, figsize=(22, 2.9))
        for j, ax in enumerate(axes):
            truth, med = local["truth"][:, j], local["network_median"][:, j]
            lo, hi = np.quantile(np.r_[truth, med, ref[:, j], spx_net[:, j]], [.01, .99])
            pad = .05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            ax.plot([lo, hi], [lo, hi], color="black", lw=.8)
            ax.scatter(truth, med, s=8, color="#888888", label="SPX-like simulated data")
            ax.errorbar([np.median(ref[:, j])], [np.median(spx_net[:, j])],
                        xerr=[[np.median(ref[:, j]) - np.quantile(ref[:, j], .05)], [np.quantile(ref[:, j], .95) - np.median(ref[:, j])]],
                        yerr=[[np.median(spx_net[:, j]) - np.quantile(spx_net[:, j], .05)], [np.quantile(spx_net[:, j], .95) - np.median(spx_net[:, j])]],
                        fmt="o", color="#cc0000", ms=5, label="SPX: PyMC (x) vs network (y)")
            ax.set(xlim=(lo, hi), ylim=(lo, hi),
                   title=NATURAL_LABELS[j] if j < 5 else ["$\\log c$", "$\\log a$", "$\\log \\ell$", "$\\omega$"][j - 5])
            ax.set_xlabel("true / PyMC", fontsize=8)
        axes[0].set_ylabel(f"{run} median")
        axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
        fig.tight_layout()
        fig.savefig(figures / "local-test.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        results["local_tests"] = {run: json.loads((evidence / "runs" / run / "local-best.json").read_text())
                                  for run in local_runs}

    # Global distance of the SPX input under the discrepancy training distribution.
    if evaluations:
        with open(payload / "models" / sorted(evaluations)[0] / "preprocessor.pkl", "rb") as stream:
            pre = pickle.load(stream)
        bank, factors = base.load_bank(args.ablation_payload), GridFactors()
        _, v_raw, _ = simulate_split(bank, "validation", factors)
        reference_d2 = np.sum(pre(v_raw) ** 2, 1)
        results["mahalanobis_squared"] = {case: {"value": float(np.sum(pre(y[None]) ** 2)),
                                                 "validation_percentile": float(np.mean(reference_d2 < np.sum(pre(y[None]) ** 2)))}
                                          for case, y in observations.items()}
    base.write_json(evidence / "results.json", results)
    print(json.dumps({k: results[k] for k in ("spx_fit", "predictive_checks")}, default=base._jsonable, indent=1)[:3000])
    for run, summary in results["runs"].items():
        for case, v in summary["cases"].items():
            if "standardized_mean_error" in v:
                print(run, case, "SME", np.round(v["standardized_mean_error"], 2).tolist(), "width", np.round(v["width_ratio"], 2).tolist())


def _noise_directions(ablation_payload):
    """The 26 directions where clean Heston surfaces vary least, as defined in the ablation (prior c ~ U[0.5, 2])."""
    bank = base.load_bank(ablation_payload)
    _, c_fit, raw_fit = base.arm_split(bank, "train", "narrow", base.WHITENING_ROWS)
    b = design()["half_spread"]
    _, vectors = np.linalg.eigh(np.cov(raw_fit / b, rowvar=False))
    clean_variance = np.einsum("ij,jk,ki->i", vectors.T, np.cov(bank["prices_train"][:base.WHITENING_ROWS] / b, rowvar=False), vectors)
    return vectors[:, clean_variance < .1 * np.mean(c_fit ** 2)]


if __name__ == "__main__":
    main()
