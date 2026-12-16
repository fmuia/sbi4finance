"""Amortized calibration of the expanded model: two Heston variance factors, Kou jumps and a small discrepancy.

The model expansion of 1 December left two-factor Heston with jumps as the best candidate on the SPX surface (misfit
3.6 half-spreads, lag-1 residual correlation 0.22), with a residual discrepancy of about 31 basis points of implied
volatility. This script trains a neural posterior for that model and checks it in three ways: coverage on held-out
simulations, agreement with a NUTS reference on the SPX quotes, and the residuals of the SPX posterior.

Model (sampled coordinates, uniform prior on TWOFACTOR_BOX in misspecification_nuts.py):
  prices P(theta) from the Lewis formula with the product of two Heston characteristic functions and a Kou factor;
  the second factor reverts more slowly (kappa_2 = kappa_ratio * kappa, kappa_ratio < 1), which removes label switching;
  y = P(theta) + delta + c b eps, with delta a Gaussian process in implied-volatility units as in D2 and a cap of
  300 basis points on its amplitude a.
The network infers all 18 coordinates through logit((x - lo) / (hi - lo)), so every draw lies inside the prior box.
Clean surfaces are simulated once; c, eps and delta are drawn afresh in every batch, as for D2.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  bank       clean surfaces for the train, validation and test splits (payload, outside git)
  train      FlowMatching network
  evaluate   held-out coverage, SPX posterior and its residuals, comparison with the NUTS reference
  figures    figures of the evaluation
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

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402
from scripts import misspecification_nuts as nuts  # noqa: E402

EVIDENCE = nuts.ROOT / "2026-12-13" / "misspecification-twofactor"
PAYLOAD = Path("/home/claude/payloads/twofactor-2026-12-13")
SEED = base.SEED + 17
NAMES = nuts.TWOFACTOR_NAMES
BOX = nuts.TWOFACTOR_BOX
SPLITS = {"train": 300_000, "validation": 10_000, "test": 2_000}
LABELS = ["v0_1", "kappa_1", "theta_1", "nu_1", "rho_1", "v0_2", "kappa_2/kappa_1", "theta_2", "nu_2", "rho_2",
          "log lambda", "p_up", "log mean up", "log mean down", "log c", "log a (bp)", "log ell", "omega"]


PRIOR = "wide"


def configure(prior):
    """Select the prior box: "wide" (noise multiplier up to 30, amplitude up to 300 bp) or "informative" (3 and 50)."""
    global BOX, PRIOR
    BOX, PRIOR = nuts.TWOFACTOR_PRIORS[prior], prior


def reference_name(case):
    return f"twofactor{'' if PRIOR == 'wide' else '-' + PRIOR}-{case}"


def use_twofactor_discrepancy():
    """The D2 discrepancy with the amplitude and noise bounds of the selected prior (EXTRA_BOUNDS drives the draws)."""
    disc.set_variant("D2")
    disc.EXTRA_BOUNDS[0] = BOX[14]
    disc.EXTRA_BOUNDS[1] = BOX[15]
    return disc.GridFactors()


def to_network(x):
    u = np.clip((x - BOX[:, 0]) / (BOX[:, 1] - BOX[:, 0]), 1e-7, 1 - 1e-7)
    return np.log(u) - np.log1p(-u)


def from_network(z):
    return BOX[:, 0] + (BOX[:, 1] - BOX[:, 0]) / (1 + np.exp(-z))


# ------------------------------------------------------------------------------------------------- bank

def cmd_bank(args):
    import jax
    import jax.numpy as jnp
    out = Path(args.payload)
    out.mkdir(parents=True, exist_ok=True)
    grid = nuts.Grid()
    price = jax.jit(jax.vmap(lambda x: nuts.twofactor_prices(grid, nuts.twofactor_physical(jnp.concatenate([x, jnp.zeros(4)])))))
    stored, report = {}, {}
    started = time.time()
    for k, (split, rows) in enumerate(SPLITS.items()):
        rows = min(rows, args.rows) if args.rows else rows
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, k]))
        theta = rng.uniform(BOX[:14, 0], BOX[:14, 1], (rows, 14))
        prices = np.empty((rows, 63))
        for start in range(0, rows, 512):
            prices[start:start + 512] = np.asarray(price(jnp.asarray(theta[start:start + 512])))
            if start % 51200 == 0:
                print(split, start, f"{time.time() - started:.0f}s", flush=True)
        finite = np.isfinite(prices).all(1)
        report[split] = {"rows": rows, "nonfinite": int((~finite).sum())}
        stored[f"theta_{split}"], stored[f"prices_{split}"] = theta[finite], prices[finite]
    np.savez(out / "bank.npz", **stored)
    record = {"format": "misspecification_twofactor_bank_v1", "splits": report, "names": NAMES[:14], "bounds": BOX[:14],
              "pricer": "misspecification_nuts.twofactor_prices (JAX, Lewis formula)", "seed": SEED,
              "seconds": time.time() - started, "sha256": base.digest(out / "bank.npz"),
              "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(out / "bank.json", record)
    base.write_json(Path(args.evidence) / "bank.json", record)
    print(json.dumps(report), f"{time.time() - started:.0f}s", flush=True)


def load_bank(payload):
    with np.load(Path(payload) / "bank.npz") as stored:
        return {k: stored[k] for k in stored.files}


def noisy(clean, rng, factors):
    """Fresh c, eps and discrepancy for clean surfaces; returns the 18 sampled coordinates' last four and the data."""
    n = len(clean)
    log_c = disc.log_c_from_u(rng.uniform(size=n))
    log_a, log_ell, omega, delta = factors.draw(rng.uniform(size=(n, 3)), rng.standard_normal((n, 63)), rng.standard_normal((n, 63)))
    y = clean + delta + np.exp(log_c)[:, None] * disc.design()["half_spread"] * rng.standard_normal((n, 63))
    return np.column_stack([log_c, log_a, log_ell, omega]), y


def split_data(bank, split, factors):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, list(SPLITS).index(split)]))
    extra, y = noisy(bank[f"prices_{split}"], rng, factors)
    return np.c_[bank[f"theta_{split}"], extra], y


# ------------------------------------------------------------------------------------------------ train

def _workflow(width):
    import bayesflow as bf
    names = [f"z{i}" for i in range(18)]
    adapter = bf.Adapter().concatenate(names, into="inference_variables").rename("observations", "inference_conditions")
    return bf.BasicWorkflow(adapter=adapter, standardize="inference_variables",
                            inference_network=bf.networks.FlowMatching(subnet_kwargs={"widths": (width,) * 3, "dropout": .1}))


def _pack(truth, observations):
    z = to_network(truth)
    data = {f"z{i}": z[:, [i]].astype(np.float32) for i in range(18)}
    data["observations"] = np.asarray(observations, dtype=np.float32)
    return data


def cmd_train(args):
    import keras
    run_name = f"twofactor{args.tag}"
    out = Path(args.payload) / "models" / run_name
    if (out / "best.keras").exists():
        raise FileExistsError("trained runs are immutable")
    out.mkdir(parents=True, exist_ok=True)
    bank, factors, spreads = load_bank(args.payload), use_twofactor_discrepancy(), disc.design()["half_spread"]
    rows = args.rows or len(bank["theta_train"])
    truth, raw = split_data({k: v[:rows] if k.endswith("train") else v for k, v in bank.items()}, "train", factors)
    pre = base.Preprocessor(True, "zca", spreads).fit(raw[:base.WHITENING_ROWS])
    train = _pack(truth, pre(raw))
    train["clean_prices"] = bank["prices_train"][:rows]
    v_truth, v_raw = split_data(bank, "validation", factors)
    validation = _pack(v_truth, pre(v_raw))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3, args.seed]))

    def augment(batch):
        if "clean_prices" not in batch:
            return batch
        batch = dict(batch)
        clean = np.asarray(batch.pop("clean_prices"), dtype=np.float64)
        extra, y = noisy(clean, rng, factors)
        batch["observations"] = pre(y).astype(np.float32)
        u = np.clip((extra - BOX[14:, 0]) / (BOX[14:, 1] - BOX[14:, 0]), 1e-7, 1 - 1e-7)
        z = np.log(u) - np.log1p(-u)
        for k in range(4):
            batch[f"z{14 + k}"] = z[:, [k]].astype(np.float32)
        return batch

    keras.utils.set_random_seed(SEED + 100 + args.seed)
    workflow = _workflow(args.width)
    epochs = 2 if args.smoke else args.epochs
    history_rows, best = [], {"loss": np.inf, "epoch": None, "weights": None}
    started = time.time()

    class Track(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = {k: float(v) for k, v in (logs or {}).items()}
            history_rows.append({"epoch": epoch + 1, **logs, "seconds": time.time() - started})
            if logs.get("val_loss", np.inf) < best["loss"]:
                best.update(loss=logs["val_loss"], epoch=epoch + 1, weights=[w.copy() for w in self.model.get_weights()])
            if (epoch + 1) % 5 == 0 or epoch + 1 == epochs or epoch < 2:
                print(f"{run_name} epoch {epoch + 1}: {logs} ({time.time() - started:.0f}s)", flush=True)
                base.write_json(out / "history.json", history_rows)
            if (out / "STOP").exists():   # a file named STOP ends training early; the best epoch is still saved
                print(f"{run_name} stopped after epoch {epoch + 1} on request", flush=True)
                self.model.stop_training = True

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
    record = {"format": "misspecification_twofactor_training_v1", "run": run_name, "names": NAMES, "bounds": BOX,
              "prior": PRIOR, "network_coordinates": "logit((x - lo) / (hi - lo)) for all 18 coordinates", "train_rows": rows,
              "validation_rows": len(v_raw), "whitening_rows": base.WHITENING_ROWS, "epochs": epochs,
              "batch_size": base.BATCH, "noise": "fresh c, eps and discrepancy draws in every batch",
              "preprocessing": "rescale by b, then ZCA", "network": f"FlowMatching, MLP 3x{args.width}, dropout 0.1",
              "keras_seed": SEED + 100 + args.seed, "selected_epoch": best["epoch"], "selected_val_loss": best["loss"],
              "final_val_loss": history_rows[-1].get("val_loss"), "seconds": time.time() - started,
              "bank_sha256": base.digest(Path(args.payload) / "bank.npz"), "best_sha256": base.digest(out / "best.keras"),
              "smoke": bool(args.smoke), "stopped_early_on_request": (out / "STOP").exists(),
              "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(out / "training.json", record)
    if not args.smoke:
        base.write_json(Path(args.evidence) / "runs" / run_name / "training.json", record)
        base.write_json(Path(args.evidence) / "runs" / run_name / "history.json", history_rows)
    print(json.dumps({k: record[k] for k in ("run", "selected_epoch", "selected_val_loss", "final_val_loss", "seconds")}))


# --------------------------------------------------------------------------------------------- evaluate

def load_network(payload, run_name, checkpoint="best"):
    import bayesflow  # noqa: F401
    import keras
    models = Path(payload) / "models" / run_name
    with open(models / "preprocessor.pkl", "rb") as stream:
        pre = pickle.load(stream)
    approximator = keras.saving.load_model(models / f"{checkpoint}.keras")

    def sample(raw, count):
        values = approximator.sample(conditions={"observations": pre(np.atleast_2d(raw)).astype(np.float32)}, num_samples=count)
        return from_network(np.concatenate([np.asarray(values[f"z{i}"], dtype=float) for i in range(18)], axis=-1))

    return sample


def lag_one(r):
    """Mean over maturities of the correlation between residuals at adjacent strikes (the definition of
    misspecification_expansion.py, which gives 0.22 for the least-squares two-factor fit)."""
    d = disc.design()
    out = []
    for k in np.unique(d["maturity_index"]):
        idx = np.flatnonzero(d["maturity_index"] == k)
        idx = idx[np.argsort(d["z"][idx])]
        out.append(np.corrcoef(r[idx][:-1], r[idx][1:])[0, 1])
    return float(np.mean(out))


def residual_summary(y, draws, price, b):
    """Posterior-mean prices and the residual diagnostics of the study."""
    import jax.numpy as jnp
    prices = np.stack([np.asarray(price(jnp.asarray(x[:14]))) for x in draws])
    mean = prices.mean(0)
    r = (y - mean) / b
    return {"rms_half_spreads": float(np.sqrt(np.mean(r ** 2))), "lag1": lag_one(r), "residual_half_spreads": r,
            "posterior_price_sd_half_spreads": prices.std(0) / b}


def cmd_evaluate(args):
    import jax
    import keras
    keras.utils.set_random_seed(SEED + 300)
    run_name = f"twofactor{args.tag}"
    sample = load_network(args.payload, run_name, args.checkpoint)
    factors, bank = use_twofactor_discrepancy(), load_bank(args.payload)
    started = time.time()
    truth, raw = split_data(bank, "test", factors)
    truth, raw = truth[:args.test_rows], raw[:args.test_rows]
    draws = np.concatenate([sample(raw[i:i + 100], args.test_draws) for i in range(0, len(raw), 100)], axis=0)
    levels = np.round(np.arange(.05, 1.0, .05), 2)
    coverage = np.array([((truth >= np.quantile(draws, (1 - q) / 2, axis=1)) & (truth <= np.quantile(draws, (1 + q) / 2, axis=1))).mean(0)
                         for q in levels])
    prior_sd = (BOX[:, 1] - BOX[:, 0]) / np.sqrt(12)
    result = {"format": "misspecification_twofactor_evaluation_v1", "run": run_name, "checkpoint": args.checkpoint, "prior": PRIOR,
              "names": NAMES, "labels": LABELS,
              "holdout": {"rows": len(truth), "draws": args.test_draws, "levels": levels, "coverage": coverage,
                          "max_coverage_error": np.abs(coverage - levels[:, None]).max(0),
                          "posterior_mean_rmse_over_prior_sd": np.sqrt(((draws.mean(1) - truth) ** 2).mean(0)) / prior_sd,
                          "posterior_sd_over_prior_sd_median": np.median(draws.std(1), 0) / prior_sd}}
    stored = {"holdout_mean": draws.mean(1), "holdout_truth": truth, "holdout_sd": draws.std(1)}
    observations = base.panel_observations()
    neural_draws = {case: sample(y, args.case_draws)[0] for case, y in observations.items()}
    # The pricer switches on double precision, which the network sampler does not support: price after sampling.
    grid = nuts.Grid()
    price = jax.jit(lambda x: nuts.twofactor_prices(grid, nuts.twofactor_physical(jax.numpy.concatenate([x, jax.numpy.zeros(4)]))))
    b = disc.design()["half_spread"]
    for case, y in observations.items():
        neural = neural_draws[case]
        stored[case] = neural
        entry = {"neural_q05_50_95": np.quantile(neural, [.05, .5, .95], axis=0), "neural_mean": neural.mean(0),
                 "residuals": residual_summary(y, neural[::max(1, args.case_draws // 400)], price, b)}
        ref = Path(args.evidence).parent / "misspecification-nuts" / "references" / reference_name(case) / "display-draws.npz"
        if ref.exists():
            exact = np.load(ref)["parameters"].reshape(-1, 18)
            centre, spread = np.median(exact, 0), exact.std(0, ddof=1)
            q = np.quantile(neural, [.05, .5, .95], axis=0)
            qe = np.quantile(exact, [.05, .5, .95], axis=0)
            entry["nuts"] = {"median_minus_nuts_over_nuts_sd": (q[1] - centre) / spread,
                             "width90_ratio_to_nuts": (q[2] - q[0]) / (qe[2] - qe[0]),
                             "nuts_q05_50_95": qe, "residuals": residual_summary(y, exact[::max(1, len(exact) // 400)], price, b)}
            stored[f"{case}_nuts"] = exact
        result.setdefault("cases", {})[case] = entry
    result["seconds"] = time.time() - started
    out = Path(args.evidence) / "runs" / run_name
    base.write_json(out / f"evaluation-{args.checkpoint}.json", result)
    np.savez_compressed(out / f"draws-{args.checkpoint}.npz", **stored)
    print(run_name, "max coverage error", np.round(result["holdout"]["max_coverage_error"], 3).tolist())
    for case, entry in result["cases"].items():
        print(" ", case, "posterior-mean residual rms", round(entry["residuals"]["rms_half_spreads"], 2), "lag1",
              round(entry["residuals"]["lag1"], 2), "nuts" in entry and np.round(entry["nuts"]["median_minus_nuts_over_nuts_sd"], 2).tolist())


def cmd_starts(args):
    """Starting points for the NUTS reference on the SPX quotes: half from network draws, half from the joint
    maximum-likelihood fit of the kernel comparison (two-factor model, squared exponential), moved inside the box."""
    rng = np.random.default_rng(SEED + 9)
    with np.load(Path(args.evidence) / "runs" / f"twofactor{args.tag}" / f"draws-{args.checkpoint}.npz") as stored:
        network = stored[args.case]
    fits = json.loads((nuts.ROOT / "2026-12-13" / "misspecification-kernels" / "kernels-market.json").read_text())["fits"]
    ml = np.asarray(fits["twofactor/se"]["x"], float)
    lo, hi = BOX[:, 0] + .02 * (BOX[:, 1] - BOX[:, 0]), BOX[:, 1] - .02 * (BOX[:, 1] - BOX[:, 0])
    starts = [network[i] for i in rng.choice(len(network), args.chains - args.chains // 2, replace=False)]
    starts += [np.clip(ml + rng.normal(0, .01, 18) * (BOX[:, 1] - BOX[:, 0]), lo, hi) for _ in range(args.chains // 2)]
    out = Path(args.evidence) / f"nuts-starts-{args.case}.json"
    base.write_json(out, {"names": NAMES, "starts": np.clip(np.array(starts), lo, hi),
                          "sources": ["network draw"] * (args.chains - args.chains // 2) + ["maximum likelihood (SE kernel), jittered"] * (args.chains // 2)})
    print(out)


def cmd_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(args.evidence) / "runs" / f"twofactor{args.tag}"
    result = json.loads((run / f"evaluation-{args.checkpoint}.json").read_text())
    stored = np.load(run / f"draws-{args.checkpoint}.npz")
    figures = Path(args.evidence) / "twofactor-figures"
    figures.mkdir(parents=True, exist_ok=True)
    # 1. Coverage of the held-out simulations.
    levels = np.asarray(result["holdout"]["levels"])
    coverage = np.asarray(result["holdout"]["coverage"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for j in range(18):
        axes[0].plot(levels, coverage[:, j] - levels, color=plt.cm.tab20(j % 20), lw=1.2, label=LABELS[j])
    band = 1.96 * np.sqrt(levels * (1 - levels) / result["holdout"]["rows"])
    axes[0].fill_between(levels, -band, band, color="#e6e6e6", zorder=0)
    axes[0].axhline(0, color="k", lw=.8)
    axes[0].set_xlabel("nominal level of the central interval")
    axes[0].set_ylabel("coverage minus nominal")
    axes[0].set_title(f"held-out simulations ({result['holdout']['rows']}): interval coverage", fontsize=10)
    axes[0].legend(fontsize=6, ncol=3, frameon=False)
    shrink = np.asarray(result["holdout"]["posterior_sd_over_prior_sd_median"])
    axes[1].barh(range(18), shrink, color="#1f4e79")
    axes[1].set_yticks(range(18), LABELS, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].axvline(1, color="k", lw=.8)
    axes[1].set_xlabel("median posterior sd / prior sd (held-out simulations)")
    axes[1].set_title("how much each parameter is learned", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "holdout-calibration.png", dpi=130)
    plt.close(fig)
    # 2. SPX posterior: network against NUTS, if the reference exists.
    case = "market"
    neural = stored[case]
    exact = stored[f"{case}_nuts"] if f"{case}_nuts" in stored.files else None
    fig, axes = plt.subplots(3, 6, figsize=(16, 7.5))
    for j, ax in enumerate(axes.flat):
        lo, hi = BOX[j]
        bins = np.linspace(lo, hi, 40)
        ax.hist(neural[:, j], bins=bins, density=True, histtype="step", lw=1.4, color="#7f7f7f", ls="--", label="network")
        if exact is not None:
            ax.hist(exact[:, j], bins=bins, density=True, color="#1f4e79", alpha=.35, label="NUTS")
        ax.set_title(LABELS[j], fontsize=9)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("two-factor Heston + jumps + discrepancy: posterior on the SPX quotes (x-axes span the prior box)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures / "spx-posterior.png", dpi=130)
    plt.close(fig)
    # 3. SPX residuals of the posterior-mean prices.
    d = disc.design()
    fig, axes = plt.subplots(1, 7, figsize=(17, 3.3), sharey=True)
    entry = result["cases"][case]
    series = [("network", np.asarray(entry["residuals"]["residual_half_spreads"]), "#7f7f7f")]
    if "nuts" in entry:
        series.append(("NUTS", np.asarray(entry["nuts"]["residuals"]["residual_half_spreads"]), "#1f4e79"))
    for k, ax in enumerate(axes):
        idx = np.flatnonzero(d["maturity_index"] == k)
        idx = idx[np.argsort(d["z"][idx])]
        for name, r, color in series:
            ax.plot(d["z"][idx], r[idx], "o-", ms=3, color=color, label=name)
        ax.axhline(0, color="k", lw=.6)
        ax.set_title(f"T = {d['maturity'][idx[0]]:.3f}", fontsize=9)
        ax.set_xlabel("z")
    axes[0].set_ylabel("observed minus posterior-mean\nprice (half-spreads)", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "spx-residuals.png", dpi=130)
    plt.close(fig)
    print("figures in", figures)


def cmd_compare(args):
    """Add the NUTS comparison to an existing evaluation, reusing its stored network draws (no resampling)."""
    import jax
    run = Path(args.evidence) / "runs" / f"twofactor{args.tag}"
    result = json.loads((run / f"evaluation-{args.checkpoint}.json").read_text())
    stored = dict(np.load(run / f"draws-{args.checkpoint}.npz"))
    grid = nuts.Grid()
    price = jax.jit(lambda x: nuts.twofactor_prices(grid, nuts.twofactor_physical(jax.numpy.concatenate([x, jax.numpy.zeros(4)]))))
    b = disc.design()["half_spread"]
    observations = base.panel_observations()
    for case, entry in result["cases"].items():
        ref = Path(args.evidence).parent / "misspecification-nuts" / "references" / reference_name(case)
        if not (ref / "display-draws.npz").exists():
            continue
        chains = np.load(ref / "display-draws.npz")["parameters"]
        keep = [k for k in range(len(chains)) if k not in args.exclude_chains]
        exact = chains[keep].reshape(-1, 18)
        neural = stored[case]
        loglik, _, _ = nuts.make_loglik("twofactor", observations[case])
        f = jax.jit(loglik)
        rng = np.random.default_rng(SEED + 11)
        ll_chain = {str(k): float(np.median([float(f(x)) for x in chains[k][rng.choice(chains.shape[1], 100, replace=False)]]))
                    for k in range(len(chains))}
        ll_net = np.array([float(f(x)) for x in neural[rng.choice(len(neural), 300, replace=False)]])
        centre, spread = np.median(exact, 0), exact.std(0, ddof=1)
        q, qe = np.quantile(neural, [.05, .5, .95], axis=0), np.quantile(exact, [.05, .5, .95], axis=0)
        entry["nuts"] = {"reference": ref.name, "gates": json.loads((ref / "diagnostics.json").read_text()),
                         "chains_used": keep, "median_loglik_per_chain": ll_chain,
                         "network_loglik_quantiles_05_50_95": np.quantile(ll_net, [.05, .5, .95]),
                         "median_minus_nuts_over_nuts_sd": (q[1] - centre) / spread,
                         "width90_ratio_to_nuts": (q[2] - q[0]) / (qe[2] - qe[0]), "nuts_q05_50_95": qe,
                         "residuals": residual_summary(observations[case], exact[::max(1, len(exact) // 400)], price, b)}
        stored[f"{case}_nuts"] = exact
        print(case, "median difference / NUTS sd", np.round(entry["nuts"]["median_minus_nuts_over_nuts_sd"], 2).tolist())
        print("  width ratio", np.round(entry["nuts"]["width90_ratio_to_nuts"], 2).tolist())
        print("  NUTS posterior-mean residual rms", round(entry["nuts"]["residuals"]["rms_half_spreads"], 2), "lag1",
              round(entry["nuts"]["residuals"]["lag1"], 2))
    base.write_json(run / f"evaluation-{args.checkpoint}.json", result)
    np.savez_compressed(run / f"draws-{args.checkpoint}.npz", **stored)


def cmd_resolution(args):
    """Network draws against the truth on held-out simulations with little and with much noise: the gap between the
    median log-likelihood of the draws and the log-likelihood at the true parameters (near 0 for an exact posterior;
    exact_gap_band gives its spread in a Gaussian check)."""
    import keras
    keras.utils.set_random_seed(SEED + 400)
    sample = load_network(args.payload, f"twofactor{args.tag}", args.checkpoint)
    bank, factors = load_bank(args.payload), use_twofactor_discrepancy()
    truth, raw = split_data(bank, "test", factors)
    c = np.exp(truth[:, 14])
    n = args.rows or 15
    if PRIOR == "wide":
        groups = {"c < 1.2": np.flatnonzero(c < 1.2)[:n], "1.2 <= c < 4": np.flatnonzero((c >= 1.2) & (c < 4))[:n],
                  "c >= 8": np.flatnonzero(c >= 8)[:n]}
    else:
        groups = {"c < 0.5": np.flatnonzero(c < .5)[:n], "0.5 <= c < 1.2": np.flatnonzero((c >= .5) & (c < 1.2))[:n],
                  "c >= 1.2": np.flatnonzero(c >= 1.2)[:n]}
    draws = {k: sample(raw[idx], 200) for k, idx in groups.items()}
    import jax
    nuts.enable_x64()
    out = {"format": "misspecification_twofactor_resolution_v1", "rows_per_group": n, "draws_used": 60, "groups": {}}
    for k, idx in groups.items():
        gaps = []
        for i, row in enumerate(idx):
            f = jax.jit(nuts.make_loglik("twofactor", raw[row])[0])
            gaps.append(float(np.median([float(f(x)) for x in draws[k][i][:60]]) - float(f(truth[row]))))
        out["groups"][k] = {"median_gap": float(np.median(gaps)), "min_gap": float(np.min(gaps)), "max_gap": float(np.max(gaps)), "gaps": gaps}
        print(k, round(float(np.median(gaps)), 1), round(float(np.min(gaps)), 1), round(float(np.max(gaps)), 1), flush=True)
    base.write_json(Path(args.evidence) / "runs" / f"twofactor{args.tag}" / "resolution.json", out)


def cmd_prior_figure(args):
    """Wide against informative priors on SPX: the misfit of the posterior-mean model prices (model part alone) for each
    group of NUTS chains that share a mode, and for the networks, next to the least-squares fit; and the residuals by
    maturity. NUTS chain groups are given as prior:chains, for example informative:0,3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    root = nuts.ROOT / "2026-12-13"
    grid = nuts.Grid()
    price = jax.jit(lambda x: nuts.twofactor_prices(grid, nuts.twofactor_physical(jax.numpy.concatenate([x, jax.numpy.zeros(4)]))))
    y, b = base.panel_observations()["market"], disc.design()["half_spread"]
    fit = json.loads((nuts.ROOT / "2026-11-30" / "misspecification-expansion" / "fits.json").read_text())["fits"]["market"]["svj2"]
    rows = [{"label": "least squares\n(no discrepancy)", "residual": np.asarray(fit["residual_half_spreads"]), "color": "#7f7f7f"}]
    colors = {"wide": "#9dc3e6", "informative": "#1f4e79", "cap25": "#2e75b6"}
    caps = {"wide": "300 bp", "informative": "50 bp", "cap25": "25 bp"}
    for spec in args.groups:
        prior, chains = spec.split(":")
        keep = [int(k) for k in chains.split(",")]
        folder = root / "misspecification-nuts" / "references" / (f"twofactor-{prior}-market" if prior != "wide" else "twofactor-market")
        draws = np.load(folder / "display-draws.npz")["parameters"][keep].reshape(-1, 18)
        draws = draws[np.random.default_rng(SEED).choice(len(draws), min(300, len(draws)), replace=False)]
        mean = np.mean([np.asarray(price(jax.numpy.asarray(x[:14]))) for x in draws], 0)
        rows.append({"label": f"NUTS\ncap {caps[prior]}\nchains {chains}", "residual": (y - mean) / b, "color": colors[prior],
                     "a_bp": float(np.exp(np.median(draws[:, 15]))), "omega": float(np.median(draws[:, 17]))})
    for prior, path in (("wide", root / "misspecification-twofactor" / "runs" / "twofactor" / "evaluation-best.json"),
                        ("informative", root / "misspecification-prior-fix" / "runs" / "twofactor-informative" / "evaluation-best.json")):
        if path.exists():
            entry = json.loads(path.read_text())["cases"]["market"]
            rows.append({"label": f"network\ncap {caps[prior]}", "residual": np.asarray(entry["residuals"]["residual_half_spreads"]),
                         "color": "#f4b183" if prior == "wide" else "#c55a11"})
    d = disc.design()
    order = np.lexsort((d["z"], d["maturity_index"]))
    summary = []
    for row in rows:
        r = row["residual"]
        row["rms"] = float(np.sqrt(np.mean(r ** 2)))
        row["lag1"] = lag_one(r)
        summary.append({k: v for k, v in row.items() if k not in ("residual", "color")})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(rows))
    axes[0].bar(x, [r["rms"] for r in rows], color=[r["color"] for r in rows])
    for i, r in enumerate(rows):
        axes[0].text(i, r["rms"] * 1.08, f"{r['rms']:.1f}\nlag-1 {r['lag1']:.2f}", ha="center", fontsize=7)
    axes[0].set_xticks(x, [r["label"] for r in rows], fontsize=6.5)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1, 300)
    axes[0].set_ylabel("RMS of observed minus model price (half-spreads)")
    axes[0].set_title("SPX: misfit of the posterior-mean model prices (model part alone)", fontsize=10)
    palette = ["#9dc3e6", "#1f4e79", "#2e75b6", "#7030a0", "#c55a11", "#548235"]
    for k, r in enumerate([r for r in rows[1:] if r["label"].startswith("NUTS")]):
        axes[1].plot(np.arange(63), r["residual"][order], "o-", ms=2.5, lw=1, color=palette[k % len(palette)],
                     label=r["label"].replace("\n", ", ") + f" (a {r['a_bp']:.0f} bp, omega {r['omega']:.2f})")
    axes[1].plot(np.arange(63), rows[0]["residual"][order], "k--", lw=1, label="least squares")
    for k in range(1, 7):
        axes[1].axvline(9 * k - .5, color="#d9d9d9", lw=.8)
    axes[1].axhline(0, color="k", lw=.6)
    axes[1].set_xticks(9 * np.arange(7) + 4, [f"T={t:.3f}" for t in np.unique(d["maturity"])], fontsize=7)
    axes[1].set_ylim(-40, 40)
    axes[1].set_ylabel("residual (half-spreads)", fontsize=8)
    axes[1].set_title("residuals by maturity (strikes left to right)", fontsize=10)
    axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    out = root / "misspecification-prior-fix"
    (out / "prior-fix-figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "prior-fix-figures" / "model-part-misfit.png", dpi=130)
    plt.close(fig)
    base.write_json(out / "model-part-misfit.json", {"groups": args.groups, "rows": summary})
    for r in summary:
        print(r["label"].replace("\n", " "), round(r["rms"], 2), round(r["lag1"], 2), r.get("a_bp"), r.get("omega"))


def exact_gap_band(dim=18, quotes=63, draws=200, reps=4000, seed=SEED):
    """5% and 95% quantiles of the resolution gap for an exact posterior, in a Gaussian linear model with a flat prior:
    the draws and the truth both lie about half a chi-square with `dim` degrees of freedom below the maximum, so the gap
    is centered near 0."""
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(reps):
        x = rng.normal(size=(quotes, dim))
        truth = rng.normal(size=dim)
        y = x @ truth + rng.normal(size=quotes)
        gram = x.T @ x
        centre = np.linalg.solve(gram, x.T @ y)
        sample = centre + rng.normal(size=(draws, dim)) @ np.linalg.cholesky(np.linalg.inv(gram)).T
        gaps.append(np.median(-0.5 * ((y - sample @ x.T) ** 2).sum(1)) + 0.5 * ((y - x @ truth) ** 2).sum())
    return np.quantile(gaps, [.05, .5, .95]).tolist()


def cmd_resolution_figure(args):
    """Both networks against the exact posterior. Left: the SPX log-likelihood of every stored network draw, next to that
    of the NUTS draws. Right: on held-out simulations, the median log-likelihood of the network draws minus the
    log-likelihood at the true parameters, by quote-noise level; for an exact posterior this gap is near 0, and the
    shaded band is its 5% to 95% range in a Gaussian check with 18 parameters (exact_gap_band)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import jax
    nuts.enable_x64()
    root = nuts.ROOT / "2026-12-13"
    priors = {"wide": {"run": root / "misspecification-twofactor" / "runs" / "twofactor", "reference": "twofactor-market",
                       "label": "cap 300 bp, c up to 30", "nuts": "#9dc3e6", "net": "#f4b183"},
              "informative": {"run": root / "misspecification-prior-fix" / "runs" / "twofactor-informative",
                              "reference": "twofactor-informative-market", "label": "cap 50 bp, c up to 3",
                              "nuts": "#1f4e79", "net": "#c55a11"}}
    loglik = jax.jit(jax.vmap(nuts.make_loglik("twofactor", base.panel_observations()["market"])[0]))

    def evaluate(x):
        return np.concatenate([np.asarray(loglik(jax.numpy.asarray(x[i:i + 50]))) for i in range(0, len(x), 50)])

    boxes, summary = [], {"format": "misspecification_twofactor_network_resolution_v1", "spx": {}, "simulations": {}}
    for prior, spec in priors.items():
        exact = np.load(root / "misspecification-nuts" / "references" / spec["reference"] / "display-draws.npz")["parameters"]
        neural = np.load(spec["run"] / "draws-best.npz")["market"]
        for kind, x, color in (("NUTS", exact.reshape(-1, 18), spec["nuts"]), ("network", neural, spec["net"])):
            ll = evaluate(x)
            boxes.append({"label": f"{kind}\n{spec['label']}", "values": ll, "color": color})
            summary["spx"][f"{prior}/{kind}"] = {"draws": int(len(ll)), "quantiles_05_25_50_75_95":
                                                 np.quantile(ll, [.05, .25, .5, .75, .95]).tolist()}
            print(prior, kind, len(ll), np.round(np.quantile(ll, [.05, .5, .95]), 1).tolist(), flush=True)
        groups = json.loads((spec["run"] / "resolution.json").read_text())["groups"]
        summary["simulations"][prior] = {k: {"median_gap": v["median_gap"], "gaps": v["gaps"]} for k, v in groups.items()}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    parts = ax.boxplot([b["values"] for b in boxes], whis=(5, 95), showfliers=False, patch_artist=True, widths=.55,
                       medianprops={"color": "k"})
    for patch, b in zip(parts["boxes"], boxes):
        patch.set_facecolor(b["color"])
    for i, b in enumerate(boxes):
        median = float(np.median(b["values"]))
        ax.text(i + 1.32, median, f"{median:,.0f}", va="center", fontsize=7)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(np.arange(1, len(boxes) + 1), [b["label"] for b in boxes], fontsize=7)
    ax.set_ylabel("log-likelihood of the draws on SPX (higher is better)", fontsize=8)
    ax.set_title("SPX: network and NUTS draws (boxes 25-75%, whiskers 5-95%)", fontsize=10)
    ax = axes[1]
    rng = np.random.default_rng(SEED)
    ticks, labels = [], []
    for block, (prior, spec) in enumerate(priors.items()):
        start = 3.6 * block
        for k, (group, v) in enumerate(summary["simulations"][prior].items()):
            gaps = np.asarray(v["gaps"])
            ax.scatter(start + k + rng.uniform(-.15, .15, len(gaps)), gaps, s=14, color=spec["net"], edgecolor="none")
            ax.plot([start + k - .25, start + k + .25], [v["median_gap"]] * 2, color="k", lw=1.5)
            ax.text(start + k + .28, v["median_gap"], f"{v['median_gap']:,.0f}", va="center", fontsize=7)
            ticks.append(start + k)
            labels.append(group.replace("<=", "≤").replace(">=", "≥"))
        ax.text(start + 1, .97, f"network, {spec['label']}", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8)
    band = exact_gap_band()
    summary["exact_posterior_gap_q05_q50_q95"] = band
    ax.axhspan(band[0], band[2], color="#548235", alpha=.25, lw=0,
               label=f"exact posterior, Gaussian check: 90% within {band[0]:.0f} to {band[2]:.0f}")
    ax.axhline(0, color="#548235", lw=.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-2e5, 30)
    ax.set_xticks(ticks, labels, fontsize=7)
    ax.set_xlabel("quote-noise level c of the test simulation", fontsize=8)
    ax.set_ylabel("median log-likelihood of draws minus\nlog-likelihood at the truth", fontsize=8)
    ax.set_title("Held-out simulations (15 per noise level)", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    out = root / "misspecification-prior-fix"
    (out / "prior-fix-figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "prior-fix-figures" / "network-resolution.png", dpi=130)
    plt.close(fig)
    base.write_json(out / "network-resolution.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("bank", "train", "evaluate", "starts", "figures", "compare", "resolution", "prior-figure",
                 "resolution-figure"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", default=str(EVIDENCE))
        p.add_argument("--payload", default=str(PAYLOAD))
        p.add_argument("--rows", type=int, default=0)
        p.add_argument("--tag", default="")
        p.add_argument("--prior", default="wide", choices=["wide", "informative"])
        if name == "train":
            p.add_argument("--epochs", type=int, default=200)
            p.add_argument("--width", type=int, default=256)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--smoke", action="store_true")
        if name in ("figures", "compare"):
            p.add_argument("--checkpoint", default="best")
            p.add_argument("--exclude-chains", type=int, nargs="*", default=[],
                           help="NUTS chains left out of the comparison (for example a chain stuck in a minor mode)")
        if name == "resolution":
            p.add_argument("--checkpoint", default="best")
        if name == "prior-figure":
            p.add_argument("--groups", nargs="+", default=["wide:1,2,3", "informative:0,3", "informative:1,2"])
        if name == "starts":
            p.add_argument("--checkpoint", default="best")
            p.add_argument("--case", default="market")
            p.add_argument("--chains", type=int, default=4)
        if name == "evaluate":
            p.add_argument("--checkpoint", default="best")
            p.add_argument("--test-rows", type=int, default=2000)
            p.add_argument("--test-draws", type=int, default=500)
            p.add_argument("--case-draws", type=int, default=4000)
    args = parser.parse_args()
    configure(args.prior)
    {"bank": cmd_bank, "train": cmd_train, "evaluate": cmd_evaluate, "starts": cmd_starts, "figures": cmd_figures,
     "compare": cmd_compare, "resolution": cmd_resolution, "prior-figure": cmd_prior_figure,
     "resolution-figure": cmd_resolution_figure}[args.command](args)


if __name__ == "__main__":
    main()
