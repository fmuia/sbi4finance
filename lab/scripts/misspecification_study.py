"""Misspecification ablation for the Heston SPX notebook, at reduced scale.

The notebook's neural posterior disagrees with PyMC on the SPX quotes, while it
agrees on simulated quotes. This study separates four candidate causes: the
rescaling of the quotes by their half-spreads, the whitening, the fixed noise
bank, and the noise prior c <= 2. See lab/plans/MISSPECIFICATION-PLAN.md.

Run from lab/ with the locked core-reference environment and PYTHONPATH=. :
  bank           price one shared bank of clean surfaces (physical prior only)
  preprocessing  check that the rescaling cancels; distance of the SPX input
  reference      PyMC DEMetropolisZ reference under a declared noise prior
  train          fit one arm; keep and reload its best-validation state
  evaluate       coverage on simulated holdouts; panel cases against PyMC
  report         figures, results.json and the README tables

Large arrays (bank, models, full chains) go to --payload, outside Git.
Compact records go to --evidence.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
GRID = LAB / "evidence" / "pilot-results" / "2026-11-09" / "heston-spread-baseline" / "revised-grid"
TASK = GRID / "cv-preparation" / "task.json"
NOTEBOOK = LAB / "evidence" / "pilot-results" / "2026-11-11" / "heston-actual63-notebook"
PANEL = NOTEBOOK / "reference-panel.json"
NARROW_DRAWS = NOTEBOOK / "reference-display-draws.npz"
TUTORIAL_EVALUATION = GRID / "recovery-bank-independent" / "300k-300" / "evaluation" / "evaluation.json"

SEED = 291129
SPLITS = {"train": 64000, "validation": 4096, "test": 512}
SMOKE_SPLITS = {"train": 1200, "validation": 256, "test": 64}
WHITENING_ROWS = 10000          # as in the notebook: ZCA fitted on the first 10k noisy training rows
EPOCHS, BATCH = 100, 256        # the notebook: 300 epochs on 300k rows, batch 256
PHYSICAL = ["initial_variance", "kappa", "theta", "vol_of_vol", "rho"]
PRIORS = {
    "narrow": {"family": "uniform", "c_bounds": [0.5, 2.0], "target": "c"},
    "wide": {"family": "log-uniform", "c_bounds": [0.5, 30.0], "target": "log_c"},
}
ARMS = {
    "A1-tutorial": dict(rescale=True, transform="zca", noise="fixed", prior="narrow", seed=1),
    "A2-no-rescale": dict(rescale=False, transform="zca", noise="fixed", prior="narrow", seed=1),
    "A3-diagonal": dict(rescale=True, transform="diag", noise="fixed", prior="narrow", seed=1),
    "A4-fresh-noise": dict(rescale=True, transform="zca", noise="fresh", prior="narrow", seed=1),
    "A5-wide-c": dict(rescale=True, transform="zca", noise="fresh", prior="wide", seed=1),
    "A6-wide-c-diagonal": dict(rescale=True, transform="diag", noise="fresh", prior="wide", seed=1),
    "A7-tutorial-seed2": dict(rescale=True, transform="zca", noise="fixed", prior="narrow", seed=2),
    "A8-no-standardization": dict(rescale=True, transform="none", noise="fixed", prior="narrow", seed=1),
}
CASES = ("synthetic-broad", "synthetic-market-like", "market")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=_jsonable) + "\n")
    temporary.replace(path)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def versions():
    names = ("numpy", "scipy", "bayesflow", "keras", "jax", "pymc", "pytensor", "arviz-stats")
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "machine": platform.machine(), **found}


def git_revision():
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(LAB), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def read_task():
    value = json.loads(TASK.read_text())
    task = value.get("task", value)
    if task.get("format") != "heston_pr87_grid_task_v1" or len(task["records"]["mid"]) != 63:
        raise ValueError("canonical revised 63-quote task required")
    return task


def make_pilot(prior="narrow"):
    from sbi4finance.calibration.heston_grid import HestonGridPilot
    task = read_task()
    pilot = HestonGridPilot(task["records"], infer_c=True, c_bounds=tuple(PRIORS[prior]["c_bounds"]))
    pilot.validate_task(task["target"]) if prior == "narrow" else None
    return pilot


def half_spread():
    return np.asarray(read_task()["records"]["half_spread"], dtype=float)


def c_from_u(u, prior):
    lo, hi = PRIORS[prior]["c_bounds"]
    if PRIORS[prior]["family"] == "uniform":
        return lo + u * (hi - lo)
    return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))


def prior_bounds(prior):
    pilot_bounds = np.asarray(read_task()["target"]["prior_bounds"], dtype=float)[:5]
    return np.vstack([pilot_bounds, PRIORS[prior]["c_bounds"]])


def panel_observations():
    panel = json.loads(PANEL.read_text())
    return {case["id"]: np.asarray(case["observations"], dtype=float) for case in panel["cases"]}


class Preprocessor:
    """Optional rescaling by the half-spreads, then ZCA, diagonal or no standardization."""

    def __init__(self, rescale, transform, spreads):
        self.rescale, self.transform, self.spreads = bool(rescale), transform, np.asarray(spreads, float)

    def _scaled(self, raw):
        raw = np.atleast_2d(np.asarray(raw, dtype=np.float64))
        return raw / self.spreads if self.rescale else raw

    def fit(self, raw):
        x = self._scaled(raw)
        if self.transform == "zca":
            from sbi4f_tutorial.shared.whitening import fit_whitening
            self.whitening = fit_whitening(x)
        elif self.transform == "diag":
            self.mean, self.scale = x.mean(axis=0), x.std(axis=0, ddof=1)
        elif self.transform != "none":
            raise ValueError(self.transform)
        return self

    def __call__(self, raw):
        x = self._scaled(raw)
        if self.transform == "zca":
            return self.whitening.transform(x)
        if self.transform == "diag":
            return (x - self.mean) / self.scale
        return x


def load_bank(payload):
    path = Path(payload) / "bank.npz"
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def arm_split(bank, split, prior, rows=None):
    """Physical truths, noise multipliers and noisy raw quotes; common random numbers across arms."""
    sl = slice(None) if rows is None else slice(0, rows)
    theta, clean = bank[f"theta_{split}"][sl], bank[f"prices_{split}"][sl]
    c = c_from_u(bank[f"u_{split}"][sl], prior)
    raw = clean + c[:, None] * half_spread() * bank[f"eps_{split}"][sl]
    return theta, c, raw


# ----------------------------------------------------------------------------------------------- bank

def _price_rows(thetas):
    pilot = make_pilot("narrow")
    prices = np.full((len(thetas), 63), np.nan)
    ok = np.zeros(len(thetas), dtype=bool)
    for i, theta in enumerate(thetas):
        try:
            value = np.asarray(pilot.prices(np.r_[theta, 1.0]), dtype=float)
            if value.shape == (63,) and np.isfinite(value).all():
                prices[i], ok[i] = value, True
        except Exception:
            pass
    return prices, ok


def cmd_bank(args):
    import multiprocessing as mp
    out = Path(args.payload)
    if (out / "bank.npz").exists():
        raise FileExistsError(f"{out / 'bank.npz'} exists; banks are immutable")
    out.mkdir(parents=True, exist_ok=True)
    sizes = SMOKE_SPLITS if args.smoke else {"train": args.train_rows, "validation": args.validation_rows,
                                             "test": args.test_rows}
    bounds = prior_bounds("narrow")[:5]
    total = sum(sizes.values())
    theta = np.random.default_rng(np.random.SeedSequence([SEED, 1])).uniform(bounds[:, 0], bounds[:, 1], (total, 5))
    chunks = np.array_split(theta, max(1, total // 400))
    started, done, parts = time.time(), 0, []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for part in pool.imap(_price_rows, chunks, chunksize=1):
            parts.append(part)
            done += len(part[1])
            print(f"priced {done}/{total} in {time.time() - started:.0f}s", flush=True)
    prices = np.concatenate([p for p, _ in parts])
    ok = np.concatenate([k for _, k in parts])
    spare = np.random.default_rng(np.random.SeedSequence([SEED, 2]))
    replaced = []
    for index in np.flatnonzero(~ok):
        while True:
            candidate = spare.uniform(bounds[:, 0], bounds[:, 1])
            value, good = _price_rows(candidate[None])
            if good[0]:
                replaced.append({"row": int(index), "failed": theta[index].tolist()})
                theta[index], prices[index] = candidate, value[0]
                break
    noise = np.random.default_rng(np.random.SeedSequence([SEED, 3]))
    u, eps = noise.uniform(size=total), noise.standard_normal((total, 63))
    arrays, start = {}, 0
    for split, size in sizes.items():
        sl = slice(start, start + size)
        start += size
        arrays.update({f"theta_{split}": theta[sl], f"prices_{split}": prices[sl],
                       f"u_{split}": u[sl], f"eps_{split}": eps[sl]})
    np.savez(out / "bank.npz", **arrays)
    record = {"format": "misspecification_bank_v1", "seed": SEED, "splits": sizes, "smoke": bool(args.smoke),
              "physical_prior": {"family": "independent uniform", "names": PHYSICAL, "bounds": bounds.tolist()},
              "pricer": "HestonGridPilot.prices (Black control variate), task of the notebook",
              "task_sha256": digest(TASK), "noise_common_random_numbers": "u ~ U(0,1) for c; eps ~ N(0,1) per quote",
              "pricing_failures_replaced": replaced, "seconds": time.time() - started, "workers": args.workers,
              "bank_sha256": digest(out / "bank.npz"), "code_revision": git_revision(), "versions": versions()}
    write_json(out / "bank.json", record)
    if args.evidence:
        write_json(Path(args.evidence) / "bank.json", record)
    print(json.dumps({k: record[k] for k in ("splits", "seconds", "bank_sha256")}))


# -------------------------------------------------------------------------------------- preprocessing

def cmd_preprocessing(args):
    bank, spreads = load_bank(args.payload), half_spread()
    observations = panel_observations()
    result = {"format": "misspecification_preprocessing_v1", "whitening_rows": WHITENING_ROWS}
    _, _, raw_fit = arm_split(bank, "train", "narrow", WHITENING_ROWS)
    _, _, raw_val = arm_split(bank, "validation", "narrow")
    market = observations["market"][None]
    identity = {}
    on, off = Preprocessor(True, "diag", spreads).fit(raw_fit), Preprocessor(False, "diag", spreads).fit(raw_fit)
    identity["diagonal"] = {"max_abs_difference_validation": float(np.abs(on(raw_val) - off(raw_val)).max()),
                            "max_abs_difference_market": float(np.abs(on(market) - off(market)).max()),
                            "max_abs_input_validation": float(np.abs(on(raw_val)).max())}
    on, off = Preprocessor(True, "zca", spreads).fit(raw_fit), Preprocessor(False, "zca", spreads).fit(raw_fit)
    # z_on = (y/b - m_on) W_on and z_off = (y - m_off) W_off are row-vector maps; m_on = m_off / b.
    # Hence z_on = z_off R with R = W_off^{-1} D^{-1} W_on, which is orthogonal when no eigenvalue is floored.
    rotation = off.whitening.inverse_matrix @ np.diag(1 / spreads) @ on.whitening.whitening_matrix
    floor_on = on.whitening.eigenvalues < on.whitening.safe_eigenvalues
    floor_off = off.whitening.eigenvalues < off.whitening.safe_eigenvalues
    identity["zca"] = {
        "orthogonality_error": float(np.abs(rotation @ rotation.T - np.eye(63)).max()),
        "max_abs_difference_after_rotation_validation": float(np.abs(on(raw_val) - off(raw_val) @ rotation).max()),
        "max_abs_difference_after_rotation_market": float(np.abs(on(market) - off(market) @ rotation).max()),
        "max_abs_difference_without_rotation_validation": float(np.abs(on(raw_val) - off(raw_val)).max()),
        "floored_eigenvalues_rescaled": int(floor_on.sum()), "floored_eigenvalues_raw": int(floor_off.sum()),
        "eigenvalue_range_rescaled": [float(on.whitening.eigenvalues[0]), float(on.whitening.eigenvalues[-1])],
        "eigenvalue_range_raw": [float(off.whitening.eigenvalues[0]), float(off.whitening.eigenvalues[-1])]}
    result["identity"] = identity
    figure_data = {"diag_on": Preprocessor(True, "diag", spreads).fit(raw_fit)(raw_val[:2000]),
                   "diag_off": Preprocessor(False, "diag", spreads).fit(raw_fit)(raw_val[:2000]),
                   "zca_on": on(raw_val[:2000]), "zca_off": off(raw_val[:2000]), "rotation": rotation}
    distances = {}
    for prior in PRIORS:
        _, _, fit_rows = arm_split(bank, "train", prior, WHITENING_ROWS)
        _, _, val_rows = arm_split(bank, "validation", prior)
        zca = Preprocessor(True, "zca", spreads).fit(fit_rows)
        reference = np.sum(zca(val_rows) ** 2, axis=1)
        entry = {"validation_quantiles": dict(zip(("q50", "q99", "q999", "max"),
                 map(float, np.r_[np.quantile(reference, [.5, .99, .999]), reference.max()]))),
                 "chi2_63_q999": 103.4, "cases": {}}
        norms = {}
        for kind in ("zca", "diag", "none"):
            pre = Preprocessor(True, kind, spreads).fit(fit_rows)
            val_norm = np.linalg.norm(pre(val_rows), axis=1)
            norms[kind] = {"validation_q999": float(np.quantile(val_norm, .999)), "cases": {}}
            for case, y in observations.items():
                norms[kind]["cases"][case] = float(np.linalg.norm(pre(y[None])))
        for case, y in observations.items():
            entry["cases"][case] = float(np.sum(zca(y[None]) ** 2))
        entry["input_norms"] = norms
        distances[prior] = entry
        figure_data[f"mahalanobis_{prior}"] = reference
        figure_data[f"mahalanobis_{prior}_cases"] = np.array([entry["cases"][c] for c in CASES])
    result["mahalanobis_squared"] = distances
    out = Path(args.evidence)
    write_json(out / "preprocessing.json", result)
    np.savez_compressed(Path(args.payload) / "preprocessing-figure-data.npz", **figure_data)
    print(json.dumps(result, indent=1))


# ------------------------------------------------------------------------------------------ reference

def cmd_reference(args):
    from sbi4finance.calibration import reference
    prior = args.prior
    pilot, y = make_pilot(prior), panel_observations()[args.case]
    lo, hi = PRIORS[prior]["c_bounds"]
    names = PHYSICAL + ["log_c"]
    bounds = np.vstack([prior_bounds(prior)[:5], [np.log(lo), np.log(hi)]])  # log c uniform: c log-uniform
    evidence, payload = Path(args.evidence) / f"{args.case}-{prior}", Path(args.payload) / f"{args.case}-{prior}"
    if (evidence / "run.json").exists():
        raise FileExistsError("reference outputs are immutable")
    payload.mkdir(parents=True, exist_ok=True)
    calls = 0

    def likelihood(point):
        nonlocal calls
        calls += 1
        c = float(np.clip(np.exp(point[5]), lo, hi))
        return float(pilot.log_likelihood(np.r_[point[:5], c], observations=y))

    started = time.time()
    run = {"format": "misspecification_reference_v1", "case": args.case, "prior": PRIORS[prior], "names": names,
           "bounds_sampled": bounds.tolist(), "seed": args.seed, "tune": args.tune, "draws": args.draws,
           "chains": 4, "cores": 1, "sampler": "PyMC DEMetropolisZ via sbi4finance.calibration.reference "
           "(data-only Powell initialization, fit_budget 2000); c sampled as log c with a uniform prior",
           "observations_sha256": hashlib.sha256(y.tobytes()).hexdigest(), "status": "started",
           "code_revision": git_revision(), "versions": versions()}
    write_json(evidence / "run.json", run)
    init = reference.data_fit_initialization(likelihood, bounds, 4, args.seed, fit_starts=4, fit_budget=2000)
    write_json(evidence / "initialization.json", init)
    idata = reference.sample_deterministic_reference(likelihood, bounds, names, draws=args.draws, tune=args.tune,
                                                     chains=4, cores=1, seed=args.seed, progressbar=False,
                                                     initialization=init)
    draws = np.asarray(idata["posterior"]["parameters"].transpose("chain", "draw", "parameter").values)
    np.savez_compressed(payload / "chains.npz", parameters=draws)
    diagnostics = reference.chain_diagnostics(idata)
    physical = np.concatenate([draws[..., :5], np.exp(draws[..., 5:])], axis=-1)
    thin = max(1, args.draws // 500)
    np.savez_compressed(evidence / "display-draws.npz", parameters=physical[:, ::thin],
                        names=np.array(PHYSICAL + ["c"]))
    flat = physical.reshape(-1, 6)
    run.update(status="complete", seconds=time.time() - started, likelihood_evaluations=calls,
               chains_sha256=digest(payload / "chains.npz"), chains_path=str(payload / "chains.npz"),
               display_thinning=thin, mcmc_diagnostics_passed=diagnostics["mcmc_diagnostics_passed"],
               summary={"mean": flat.mean(0), "sd": flat.std(0, ddof=1),
                        "q05_50_95": np.quantile(flat, [.05, .5, .95], axis=0)})
    write_json(evidence / "diagnostics.json", diagnostics)
    write_json(evidence / "run.json", run)
    print(json.dumps({k: run[k] for k in ("seconds", "likelihood_evaluations", "mcmc_diagnostics_passed")}))
    print(json.dumps(run["summary"], default=_jsonable))


# ---------------------------------------------------------------------------------------------- train

def _workflow(target_name):
    import bayesflow as bf
    names = PHYSICAL + [target_name]
    adapter = (bf.Adapter().concatenate(names, into="inference_variables")
               .rename("observations", "inference_conditions"))
    return bf.BasicWorkflow(adapter=adapter, standardize="inference_variables",
                            inference_network=bf.networks.FlowMatching(subnet_kwargs={"widths": (128,) * 3,
                                                                                      "dropout": .1}))


def _pack(theta, target, target_name, observations):
    data = {name: theta[:, [i]].astype(np.float32) for i, name in enumerate(PHYSICAL)}
    data[target_name] = np.asarray(target, dtype=np.float32)[:, None]
    data["observations"] = np.asarray(observations, dtype=np.float32)
    return data


def cmd_train(args):
    import keras
    arm = ARMS[args.arm]
    prior, spreads = arm["prior"], half_spread()
    target_name = PRIORS[prior]["target"]
    to_target = (lambda c: c) if target_name == "c" else np.log
    run_name = args.arm + args.tag
    out = Path(args.payload) / "models" / run_name
    if (out / "best.keras").exists():
        raise FileExistsError("trained arms are immutable")
    out.mkdir(parents=True, exist_ok=True)
    bank = load_bank(args.payload)
    epochs = 2 if args.smoke else args.epochs
    theta, c, raw = arm_split(bank, "train", prior)
    pre = Preprocessor(arm["rescale"], arm["transform"], spreads).fit(raw[:WHITENING_ROWS])
    train = _pack(theta, to_target(c), target_name, pre(raw))
    v_theta, v_c, v_raw = arm_split(bank, "validation", prior)
    validation = _pack(v_theta, to_target(v_c), target_name, pre(v_raw))
    augment = None
    if arm["noise"] == "fresh":
        train["clean_prices"] = bank["prices_train"]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 10, arm["seed"]]))

        def augment(batch):
            if "clean_prices" not in batch:
                return batch
            batch = dict(batch)
            clean = np.asarray(batch.pop("clean_prices"), dtype=np.float64)
            fresh_c = c_from_u(rng.uniform(size=len(clean)), prior)
            noisy = clean + fresh_c[:, None] * spreads * rng.standard_normal(clean.shape)
            batch["observations"] = pre(noisy).astype(np.float32)
            batch[target_name] = to_target(fresh_c)[:, None].astype(np.float32)
            return batch
    keras.utils.set_random_seed(SEED + arm["seed"])
    workflow = _workflow(target_name)
    history_rows, best = [], {"loss": np.inf, "epoch": None, "weights": None}
    started = time.time()

    class Track(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = {k: float(v) for k, v in (logs or {}).items()}
            history_rows.append({"epoch": epoch + 1, **logs, "seconds": time.time() - started})
            if logs.get("val_loss", np.inf) < best["loss"]:
                best.update(loss=logs["val_loss"], epoch=epoch + 1, weights=[w.copy() for w in self.model.get_weights()])
            if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                print(f"{run_name} epoch {epoch + 1}: {logs} ({time.time() - started:.0f}s)", flush=True)
                write_json(out / "history.json", history_rows)

    workflow.fit_offline(data=train, validation_data=validation, epochs=epochs, batch_size=BATCH,
                         augmentations=augment, callbacks=[Track()], verbose=0)
    approximator = workflow.estimator
    approximator.save(out / "final.keras")
    final_weights = approximator.get_weights()
    approximator.set_weights(best["weights"])
    approximator.save(out / "best.keras")
    approximator.set_weights(final_weights)
    with open(out / "preprocessor.pkl", "wb") as stream:
        pickle.dump(pre, stream)
    record = {"format": "misspecification_training_v1", "arm": args.arm, "tag": args.tag, "config": arm, "prior": PRIORS[prior],
              "train_rows": len(raw), "validation_rows": len(v_raw), "whitening_rows": WHITENING_ROWS,
              "epochs": epochs, "batch_size": BATCH, "network": "FlowMatching, MLP 3x128, dropout 0.1",
              "optimizer": "BasicWorkflow default for fit_offline", "keras_seed": SEED + arm["seed"],
              "selected_epoch": best["epoch"], "selected_val_loss": best["loss"],
              "final_val_loss": history_rows[-1].get("val_loss"), "seconds": time.time() - started,
              "bank_sha256": digest(Path(args.payload) / "bank.npz"),
              "best_sha256": digest(out / "best.keras"), "final_sha256": digest(out / "final.keras"),
              "smoke": bool(args.smoke), "code_revision": git_revision(), "versions": versions()}
    write_json(out / "history.json", history_rows)
    write_json(out / "training.json", record)
    if args.evidence:
        write_json(Path(args.evidence) / "arms" / run_name / "training.json", record)
        write_json(Path(args.evidence) / "arms" / run_name / "history.json", history_rows)
    print(json.dumps({k: record[k] for k in ("arm", "selected_epoch", "selected_val_loss", "final_val_loss",
                                             "seconds")}))


# ------------------------------------------------------------------------------------------- evaluate

def reference_draws(case, prior, evidence, references=None):
    if prior == "narrow":
        with np.load(NARROW_DRAWS) as data:
            return data[f"{case}__parameters"].reshape(-1, 6)
    path = Path(references or Path(evidence) / "references") / f"{case}-{prior}" / "display-draws.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return data["parameters"].reshape(-1, 6)


def compare(neural, ref, bounds):
    q = lambda a: np.quantile(a, [.05, .5, .95], axis=0)
    neural_q, ref_q = q(neural), q(ref)
    outside = (neural < bounds[:, 0]) | (neural > bounds[:, 1])
    return {"standardized_mean_error": np.abs(neural.mean(0) - ref.mean(0)) / ref.std(0, ddof=1),
            "width_ratio": (neural_q[2] - neural_q[0]) / (ref_q[2] - ref_q[0]),
            "outside_prior_fraction": float(outside.any(axis=1).mean()),
            "outside_prior_fraction_per_parameter": outside.mean(0),
            "neural_mean": neural.mean(0), "reference_mean": ref.mean(0), "reference_sd": ref.std(0, ddof=1),
            "neural_q05_50_95": neural_q, "reference_q05_50_95": ref_q}


def cmd_evaluate(args):
    import bayesflow  # noqa: F401  (registers the serialized BayesFlow classes)
    import keras
    arm = ARMS[args.arm]
    prior = arm["prior"]
    target_name = PRIORS[prior]["target"]
    names = PHYSICAL + [target_name]
    run_name = args.arm + args.tag
    models = Path(args.payload) / "models" / run_name
    with open(models / "preprocessor.pkl", "rb") as stream:
        pre = pickle.load(stream)
    bounds = prior_bounds(prior)
    result = {"format": "misspecification_evaluation_v1", "arm": args.arm, "tag": args.tag, "config": arm, "checkpoints": {}}
    draws_out = {}
    for checkpoint in args.checkpoints:
        approximator = keras.saving.load_model(models / f"{checkpoint}.keras")

        def sample(raw, count, seed):
            keras.utils.set_random_seed(seed)
            conditions = {"observations": pre(raw).astype(np.float32)}
            values = approximator.sample(conditions=conditions, num_samples=count)
            draws = np.concatenate([np.asarray(values[name], dtype=float) for name in names], axis=-1)
            if target_name == "log_c":
                draws[..., 5] = np.exp(draws[..., 5])
            return draws

        entry = {}
        started = time.time()
        theta, c, raw = arm_split(load_bank(args.payload), "test", prior, args.test_rows)
        truth = np.c_[theta, c]
        draws = sample(raw, args.test_draws, SEED + 101)
        levels = np.round(np.arange(.05, 1.0, .05), 2)
        coverage = []
        for level in levels:
            lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=1)
            coverage.append(((truth >= lo) & (truth <= hi)).mean(0))
        coverage = np.array(coverage)
        prior_sd = (bounds[:, 1] - bounds[:, 0]) / np.sqrt(12)
        draws_out[f"{checkpoint}__holdout_mean"] = draws.mean(1)
        draws_out[f"{checkpoint}__holdout_median"] = np.median(draws, axis=1)
        entry["holdout"] = {"rows": len(truth), "draws": args.test_draws, "levels": levels,
                            "coverage": coverage, "max_coverage_error": np.abs(coverage - levels[:, None]).max(0),
                            "ranks": (draws < truth[:, None, :]).sum(1),
                            "posterior_mean_rmse_over_prior_sd": np.sqrt(((draws.mean(1) - truth) ** 2).mean(0)) / prior_sd,
                            "outside_prior_fraction": float(((draws < bounds[:, 0]) | (draws > bounds[:, 1])).any(-1).mean())}
        entry["cases"] = {}
        for case, y in panel_observations().items():
            ref = reference_draws(case, prior, args.evidence, args.references)
            neural = sample(y[None], args.case_draws, SEED + 202)[0]
            draws_out[f"{checkpoint}__{case}"] = neural[::max(1, args.case_draws // 2000)]
            if ref is not None:
                entry["cases"][case] = compare(neural, ref, bounds)
            else:
                outside = (neural < bounds[:, 0]) | (neural > bounds[:, 1])
                entry["cases"][case] = {"reference": None, "outside_prior_fraction": float(outside.any(1).mean()),
                                        "neural_mean": neural.mean(0),
                                        "neural_q05_50_95": np.quantile(neural, [.05, .5, .95], axis=0)}
        entry["seconds"] = time.time() - started
        result["checkpoints"][checkpoint] = entry
    out = Path(args.evidence) / "arms" / run_name
    holdout_ranks = {k: v["holdout"].pop("ranks") for k, v in result["checkpoints"].items()}
    write_json(out / "evaluation.json", result)
    np.savez_compressed(out / "draws.npz", **draws_out, **{f"{k}__holdout_ranks": v for k, v in holdout_ranks.items()})
    for checkpoint, entry in result["checkpoints"].items():
        summary = {case: np.round(v.get("standardized_mean_error", np.full(6, np.nan)), 2).tolist()
                   for case, v in entry["cases"].items()}
        print(run_name, checkpoint, "coverage error", np.round(entry["holdout"]["max_coverage_error"], 3).tolist(),
              "SME", summary)


# --------------------------------------------------------------------------------------------- report

ARM_COLORS = {"A1-tutorial": "#1f4e79", "A2-no-rescale": "#6fa8dc", "A3-diagonal": "#e69138",
              "A4-fresh-noise": "#38761d", "A5-wide-c": "#cc0000", "A6-wide-c-diagonal": "#e06666",
              "A7-tutorial-seed2": "#7f7f7f", "A8-no-standardization": "#8e7cc3"}
LABELS = ["$v_0$", r"$\kappa$", r"$\theta$", r"$\nu$", r"$\rho$", "$c$"]


def _base(run_name):
    return max((a for a in ARMS if run_name.startswith(a)), key=len)


def _color(run_name):
    return ARM_COLORS[_base(run_name)]


def _style(run_name):
    return "-" if run_name in ARMS else "--"


def _load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _best_fit_residual_rms(pilot, y, theta):
    return float(np.sqrt(np.mean(((y - pilot.prices(np.r_[theta, 1.0])) / half_spread()) ** 2)))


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
    figures = evidence / "ablation-figures"
    figures.mkdir(parents=True, exist_ok=True)
    pre = _load_json(evidence / "preprocessing.json")
    fig_data = dict(np.load(payload / "preprocessing-figure-data.npz"))
    observations = panel_observations()
    results = {"format": "misspecification_results_v1", "preprocessing": pre, "references": {}, "arms": {}}

    # References: the notebook's narrow ones and the new wide ones.
    pilot = make_pilot("narrow")
    references = {}
    for case in CASES:
        references[(case, "narrow")] = reference_draws(case, "narrow", evidence)
        wide = reference_draws(case, "wide", evidence)
        if wide is not None:
            references[(case, "wide")] = wide
    for (case, prior), draws in references.items():
        run = _load_json(evidence / "references" / f"{case}-{prior}" / "run.json") if prior == "wide" else None
        results["references"][f"{case}-{prior}"] = {
            "source": "notebook reference-display-draws.npz" if prior == "narrow" else "this study",
            "mean": draws.mean(0), "sd": draws.std(0, ddof=1),
            "q05_50_95": np.quantile(draws, [.05, .5, .95], axis=0),
            "best_fit_residual_rms_half_spreads": _best_fit_residual_rms(pilot, observations[case], draws.mean(0)[:5]),
            "mcmc_diagnostics_passed": None if run is None else run.get("mcmc_diagnostics_passed"),
            "seconds": None if run is None else run.get("seconds")}

    # Figure 1: the rescaling identity.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    rng = np.random.default_rng(0)
    pick = rng.choice(fig_data["diag_on"].size, 20000, replace=False)
    ax = axes[0]
    ax.scatter(fig_data["diag_off"].ravel()[pick], fig_data["diag_on"].ravel()[pick], s=2, alpha=.3, color="#1f4e79")
    ax.set(xlabel="standardized $y_i$", ylabel="standardized $y_i/b_i$", title="Diagonal standardization")
    ax.text(.04, .92, f"max $|\\Delta|$ = {pre['identity']['diagonal']['max_abs_difference_validation']:.0e}",
            transform=ax.transAxes)
    ax = axes[1]
    on, off, rot = fig_data["zca_on"].ravel()[pick], fig_data["zca_off"].ravel()[pick], (fig_data["zca_off"] @ fig_data["rotation"]).ravel()[pick]
    ax.scatter(off, on, s=2, alpha=.15, color="#999999", label="ZCA($y$), as computed")
    ax.scatter(rot, on, s=2, alpha=.3, color="#cc0000", label="ZCA($y$) rotated by $R$")
    ax.set(xlabel="ZCA($y$) coordinate", ylabel="ZCA($y/b$) coordinate", title="ZCA whitening")
    ax.legend(loc="lower right", markerscale=4, fontsize=8)
    ax.text(.04, .92, f"after rotation: max $|\\Delta|$ = "
            f"{pre['identity']['zca']['max_abs_difference_after_rotation_validation']:.0e}", transform=ax.transAxes)
    ax = axes[2]
    singular = np.linalg.svd(fig_data["rotation"], compute_uv=False)
    ax.plot(np.arange(1, 64), singular - 1, "o", ms=3, color="#cc0000")
    ax.set(xlabel="index", ylabel="singular value of $R$ minus 1", title="$R$ is orthogonal")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.tight_layout()
    fig.savefig(figures / "rescaling-identity.png", dpi=130)
    plt.close(fig)

    # Figure 2: global distance of each input versus its distance from the Heston surfaces.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    case_style = {"synthetic-broad": ("#38761d", "--"), "synthetic-market-like": ("#e69138", "--"), "market": ("#cc0000", "-")}
    for ax, prior in zip(axes[:2], PRIORS):
        values = fig_data[f"mahalanobis_{prior}"]
        bins = np.logspace(np.log10(values.min()), np.log10(max(values.max(), fig_data[f"mahalanobis_{prior}_cases"].max()) * 1.2), 60)
        ax.hist(values, bins=bins, color="#cccccc", label="simulated validation inputs")
        for case, value in zip(CASES, fig_data[f"mahalanobis_{prior}_cases"]):
            share = (values < value).mean()
            ax.axvline(value, color=case_style[case][0], ls=case_style[case][1], label=f"{case} ({100 * share:.0f}th pct)")
        ax.set_xscale("log")
        lo, hi = PRIORS[prior]["c_bounds"]
        ax.set(xlabel="squared Mahalanobis distance of the whitened input", ylabel="count",
               title=f"Global distance, training prior $c\\in[{lo:g},{hi:g}]$")
        ax.legend(fontsize=7)
    ax = axes[2]
    _, c_narrow, _ = arm_split(load_bank(payload), "validation", "narrow")
    _, c_wide, _ = arm_split(load_bank(payload), "validation", "wide")
    bank = load_bank(payload)
    rms = lambda c: c * np.sqrt((bank["eps_validation"] ** 2).mean(1))
    bins = np.logspace(np.log10(.3), np.log10(40), 60)
    ax.hist(rms(c_narrow), bins=bins, alpha=.6, color="#1f4e79", label="noise RMS, $c\\in[0.5,2]$")
    ax.hist(rms(c_wide), bins=bins, alpha=.4, color="#cc0000", label="noise RMS, $c\\in[0.5,30]$")
    for case in CASES:
        value = results["references"][f"{case}-narrow"]["best_fit_residual_rms_half_spreads"]
        ax.axvline(value, color=case_style[case][0], ls=case_style[case][1], label=f"{case}: {value:.1f}")
    ax.set_xscale("log")
    ax.set(xlabel="RMS residual from the Heston surface, in half-spreads", ylabel="count",
           title="Distance from the model (PyMC posterior mean)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "input-distance.png", dpi=130)
    plt.close(fig)

    # Arms.
    evaluations = {}
    arms_dir = evidence / "arms"
    run_names = sorted(p.name for p in arms_dir.iterdir() if p.is_dir()) if arms_dir.exists() else []
    for arm in run_names:
        evaluation = _load_json(evidence / "arms" / arm / "evaluation.json")
        training = _load_json(evidence / "arms" / arm / "training.json")
        if evaluation is None or training is None:
            continue
        evaluations[arm] = evaluation
        with np.load(evidence / "arms" / arm / "draws.npz") as stored:
            evaluation["draws"] = {key: stored[key] for key in stored.files}
        summary = {"config": ARMS[_base(arm)], "epochs": training["epochs"], "selected_epoch": training["selected_epoch"],
                   "selected_val_loss": training["selected_val_loss"], "final_val_loss": training["final_val_loss"],
                   "training_seconds": training["seconds"], "checkpoints": {}}
        for checkpoint, entry in evaluation["checkpoints"].items():
            summary["checkpoints"][checkpoint] = {
                "holdout_max_coverage_error": entry["holdout"]["max_coverage_error"],
                "holdout_posterior_mean_rmse_over_prior_sd": entry["holdout"]["posterior_mean_rmse_over_prior_sd"],
                "holdout_outside_prior_fraction": entry["holdout"]["outside_prior_fraction"],
                "cases": {case: {key: value[key] for key in ("standardized_mean_error", "width_ratio",
                                                             "outside_prior_fraction", "neural_mean")
                                 if key in value} for case, value in entry["cases"].items()}}
        results["arms"][arm] = summary
    tutorial = _load_json(TUTORIAL_EVALUATION)
    results["tutorial_300k_final"] = {case: {
        "standardized_mean_error": tutorial["cases"][case]["comparison"]["standardized_mean_error"],
        "width_ratio": tutorial["cases"][case]["comparison"]["width_ratio"],
        "outside_prior_fraction": tutorial["cases"][case]["support"]["outside_prior"]["sample_fraction"]}
        for case in CASES}

    # Figure 3: market posteriors against PyMC.
    rows = [("narrow", [a for a in evaluations if _base(a) in ("A1-tutorial", "A3-diagonal", "A4-fresh-noise", "A8-no-standardization")]),
            ("wide", [a for a in evaluations if _base(a) in ("A5-wide-c", "A6-wide-c-diagonal")])]
    fig, axes = plt.subplots(2, 6, figsize=(17, 6))
    for row, (prior, arms) in enumerate(rows):
        ref = references.get(("market", prior))
        for j in range(6):
            ax = axes[row, j]
            series = [(arm, evaluations[arm]["draws"]["best__market"][:, j]) for arm in arms]
            pool = np.concatenate([s for _, s in series] + ([ref[:, j]] if ref is not None else []))
            lo, hi = np.quantile(pool, [.005, .995])
            if prior == "wide" and ("market", "narrow") in references:
                narrow = references[("market", "narrow")][:, j]
                lo, hi = min(lo, narrow.min()), max(hi, narrow.max())
            bins = np.linspace(lo, hi, 60)
            for arm, values in series:
                ax.hist(values, bins=bins, density=True, histtype="step", lw=1.4, color=_color(arm), ls=_style(arm), label=arm)
            if ref is not None:
                ax.hist(ref[:, j], bins=bins, density=True, color="black", alpha=.35, label=f"PyMC, {prior} prior")
            if prior == "wide" and ("market", "narrow") in references:
                ax.hist(references[("market", "narrow")][:, j], bins=bins, density=True, histtype="step", color="black",
                        ls=":", lw=1.2, label="PyMC, narrow prior")
            bounds = prior_bounds(prior)[j]
            for edge in bounds:
                if lo <= edge <= hi:
                    ax.axvline(edge, color="#999999", lw=.8, ls="--")
            ax.set_yticks([])
            ax.set_xlabel(LABELS[j])
            if j == 0:
                lo_c, hi_c = PRIORS[prior]["c_bounds"]
                ax.set_ylabel(f"$c\\in[{lo_c:g},{hi_c:g}]$")
        axes[row, 5].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("SPX quotes: amortized posteriors (best-validation checkpoints) against PyMC", y=1.0)
    fig.tight_layout()
    fig.savefig(figures / "market-posteriors.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: coverage on simulated holdouts drawn from each arm's own prior.
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.4), sharey=True)
    for arm, evaluation in evaluations.items():
        entry = evaluation["checkpoints"]["best"]["holdout"]
        levels, coverage = np.asarray(entry["levels"]), np.asarray(entry["coverage"])
        for j in range(6):
            axes[j].plot(levels, coverage[:, j] - levels, color=_color(arm), ls=_style(arm), lw=1.3, label=arm)
    for j in range(6):
        axes[j].axhline(0, color="black", lw=.8)
        axes[j].set(xlabel="nominal level", title=LABELS[j])
    axes[0].set_ylabel("empirical minus nominal coverage")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(figures / "holdout-coverage.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: the gap to PyMC per case (physical parameters), and the SPX noise multiplier per run.
    groups = [("tutorial 300k (final)", results["tutorial_300k_final"])]
    groups += [(arm, results["arms"][arm]["checkpoints"]["best"]["cases"]) for arm in evaluations]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5))
    ax = axes[0]
    width = .27
    for k, case in enumerate(CASES):
        heights = [np.nanmax(np.asarray(g[case]["standardized_mean_error"], float)[:5])
                   if case in g and "standardized_mean_error" in g[case] else np.nan for _, g in groups]
        ax.bar(np.arange(len(groups)) + (k - 1) * width, heights, width, color=case_style[case][0], label=case)
    ax.axhline(1, color="black", lw=.8)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups], rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("max over $v_0,\\kappa,\\theta,\\nu,\\rho$ of\n|mean gap| / PyMC SD")
    ax.set_title("Gap between the amortized posterior and PyMC, each under its own prior (no bar: no reference)")
    ax.set_ylim(top=ax.get_ylim()[1] * 8)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax = axes[1]
    tutorial_c = np.asarray(tutorial["cases"]["market"]["comparison"]["neural_quantiles_05_50_95"], float)
    tutorial_c = tutorial_c[:, 5] if tutorial_c.shape == (3, 6) else tutorial_c[5]
    ax.errorbar([0], [tutorial_c[1]], yerr=[[tutorial_c[1] - tutorial_c[0]], [tutorial_c[2] - tutorial_c[1]]],
                fmt="o", color="black", capsize=3)
    for i, arm in enumerate(evaluations, start=1):
        c = evaluations[arm]["draws"]["best__market"][:, 5]
        q = np.quantile(c, [.05, .5, .95])
        ax.errorbar([i], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", color=_color(arm), capsize=3)
    for prior, ls in (("narrow", "--"), ("wide", "-")):
        if ("market", prior) in references:
            value = float(np.median(references[("market", prior)][:, 5]))
            ax.axhline(value, color="black", ls=ls, lw=1, label=f"PyMC median, {prior} prior: {value:.1f}")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups], rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("$c$ on the SPX quotes\n(median, 5-95%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "gap-summary.png", dpi=130)
    plt.close(fig)

    # Figure 6: validation loss curves.
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm in evaluations:
        history = _load_json(evidence / "arms" / arm / "history.json")
        epochs = [row["epoch"] for row in history]
        ax.plot(epochs, [row["val_loss"] for row in history], color=_color(arm), ls=_style(arm), lw=1.2, label=arm)
        ax.plot(epochs, [row["loss"] for row in history], color=_color(arm), lw=.6, ls=":")
    ax.set(xlabel="epoch", ylabel="flow-matching loss", title="Validation (solid) and training (dotted) loss")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "training-curves.png", dpi=130)
    plt.close(fig)


    # Figure 7: residuals of the best Heston surface, in half-spreads, across strikes and maturities.
    records = read_task()["records"]
    log_moneyness = np.log(np.asarray(records["strike"], float) / np.asarray(records["forward"], float))
    maturity = np.asarray(records["maturity"], float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    cmap = plt.get_cmap("viridis")
    unique_t = np.unique(maturity)
    structure = {}
    for ax, case in zip(axes, ("market", "synthetic-market-like")):
        mean = references[(case, "narrow")].mean(0)
        residual = (observations[case] - pilot.prices(np.r_[mean[:5], 1.0])) / half_spread()
        pairs = []
        for k, t in enumerate(unique_t):
            idx = np.flatnonzero(maturity == t)
            idx = idx[np.argsort(log_moneyness[idx])]
            ax.plot(log_moneyness[idx], residual[idx], "o-", ms=3, lw=1, color=cmap(k / max(1, len(unique_t) - 1)),
                    label=f"T = {t:.3f}")
            pairs += list(zip(residual[idx][:-1], residual[idx][1:]))
        pairs = np.asarray(pairs)
        lag1 = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        structure[case] = {"rms_half_spreads": float(np.sqrt(np.mean(residual ** 2))),
                           "lag1_correlation_adjacent_strikes": lag1, "residual_half_spreads": residual}
        ax.axhline(0, color="black", lw=.8)
        ax.set(xlabel="log-moneyness $\\log(K/F)$", ylabel="residual / half-spread",
               title=f"{case}: RMS {structure[case]['rms_half_spreads']:.1f}, lag-1 corr. {lag1:.2f}")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "market-residuals.png", dpi=130)
    plt.close(fig)
    results["residual_structure"] = structure

    # Figure 8: two predictive checks that use the pricer once per observation.
    # c_LS = sqrt(RSS / (63 - 5)) at the least-squares Heston fit; lag-1 = correlation of adjacent-strike residuals.
    ls_path = payload / "least-squares-checks.npz"
    order = []
    for t in unique_t:
        idx = np.flatnonzero(maturity == t)
        order.append(idx[np.argsort(log_moneyness[idx])])

    def lag1(residual):
        pairs = np.concatenate([np.c_[residual[idx][:-1], residual[idx][1:]] for idx in order])
        return float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])

    def fit(y, start):
        from scipy.optimize import least_squares
        bounds = prior_bounds("narrow")[:5]
        start = np.clip(start, bounds[:, 0] + 1e-9, bounds[:, 1] - 1e-9)
        res = least_squares(lambda th: (y - pilot.prices(np.r_[th, 1.0])) / half_spread(), start,
                            bounds=(bounds[:, 0], bounds[:, 1]), x_scale=bounds[:, 1] - bounds[:, 0],
                            max_nfev=60)
        return np.sqrt(np.sum(res.fun ** 2) / (63 - 5)), lag1(res.fun), res.x

    if ls_path.exists():
        ls = dict(np.load(ls_path))
    else:
        ls = {}
        for prior in PRIORS:
            theta, c_true, raw = arm_split(bank, "test", prior, 100)
            out = [fit(raw[i], theta[i]) for i in range(len(raw))]
            ls[f"{prior}_c_ls"] = np.array([o[0] for o in out])
            ls[f"{prior}_lag1"] = np.array([o[1] for o in out])
            ls[f"{prior}_c_true"] = c_true
        for case in CASES:
            out = fit(observations[case], references[(case, "narrow")].mean(0)[:5])
            ls[f"{case}_c_ls"], ls[f"{case}_lag1"], ls[f"{case}_theta_ls"] = out[0], out[1], out[2]
        np.savez_compressed(ls_path, **ls)
    checks = {}
    for arm, evaluation in evaluations.items():
        stored = evaluation["draws"]
        if "best__holdout_median" not in stored:
            continue
        prior = ARMS[_base(arm)]["prior"]
        ratio = ls[f"{prior}_c_ls"] / stored["best__holdout_median"][:100, 5]
        cases = {}
        for case in CASES:
            c_net = float(np.median(stored[f"best__{case}"][:, 5]))
            value = float(ls[f"{case}_c_ls"]) / c_net
            cases[case] = {"c_network_median": c_net, "c_least_squares": float(ls[f"{case}_c_ls"]), "ratio": value,
                           "holdout_share_at_or_above": float((ratio >= value).mean())}
        checks[arm] = {"holdout_ratio_quantiles": dict(zip(("q01", "q50", "q99", "max"),
                       map(float, np.r_[np.quantile(ratio, [.01, .5, .99]), ratio.max()]))),
                       "holdout_ratio": ratio, "cases": cases}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    bins = np.logspace(np.log10(.5), np.log10(20), 60)
    for arm, check in checks.items():
        if arm not in ARMS:
            continue
        ax.hist(check["holdout_ratio"], bins=bins, histtype="step", color=_color(arm), lw=1.2, label=f"{arm}: holdouts")
        ax.axvline(check["cases"]["market"]["ratio"], color=_color(arm), lw=2)
    ax.set_xscale("log")
    ax.set(xlabel="$c_{LS} / c_{net}$ (vertical lines: SPX quotes)", ylabel="count",
           title="Does the network's $c$ match the least-squares residual?")
    ax.legend(fontsize=7)
    ax = axes[1]
    bins = np.linspace(-.6, .8, 50)
    ax.hist(ls["narrow_lag1"], bins=bins, color="#bbbbbb", label="100 simulated holdouts")
    for case in CASES:
        ax.axvline(float(ls[f"{case}_lag1"]), color=case_style[case][0], ls=case_style[case][1],
                   label=f"{case}: {float(ls[f'{case}_lag1']):.2f}")
    ax.set(xlabel="lag-1 correlation of least-squares residuals across adjacent strikes", ylabel="count",
           title="Is the residual structured?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "predictive-check.png", dpi=130)
    plt.close(fig)
    lag_reference = np.r_[ls["narrow_lag1"], ls["wide_lag1"]]
    results["predictive_check"] = {
        "least_squares": {"holdouts": 100, "start": "true parameters for holdouts, PyMC mean for panel cases",
                          "c_ls_over_c_true_quantiles": {prior: np.quantile(ls[f"{prior}_c_ls"] / ls[f"{prior}_c_true"],
                                                                            [.01, .5, .99]) for prior in PRIORS},
                          "cases": {case: {"c_ls": float(ls[f"{case}_c_ls"]), "lag1": float(ls[f"{case}_lag1"]),
                                           "theta_ls": ls[f"{case}_theta_ls"],
                                           "holdout_share_lag1_at_or_above": float((lag_reference >= ls[f"{case}_lag1"]).mean())}
                                    for case in CASES},
                          "holdout_lag1_quantiles": np.quantile(lag_reference, [.01, .5, .99, 1.0])},
        "network_ratio": {arm: {k: v for k, v in check.items() if k != "holdout_ratio"} for arm, check in checks.items()}}

    # Figure 9: where the misfit lives. Directions are the eigenvectors of the noisy training covariance of y/b,
    # sorted by how much clean surfaces vary along them. "Noise directions": clean variance < 10% of the mean
    # noise variance. Simulated residuals spread over all directions; the SPX residual does not.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    subspace = {}
    spreads = half_spread()
    for ax, prior in zip(axes, PRIORS):
        _, c_fit, raw_fit = arm_split(bank, "train", prior, WHITENING_ROWS)
        _, vectors = np.linalg.eigh(np.cov(raw_fit / spreads, rowvar=False))
        clean_variance = np.einsum("ij,jk,ki->i", vectors.T, np.cov(bank["prices_train"][:WHITENING_ROWS] / spreads,
                                                                   rowvar=False), vectors)
        sort = np.argsort(clean_variance)[::-1]
        vectors, clean_variance = vectors[:, sort], clean_variance[sort]
        noise_dirs = clean_variance < .1 * np.mean(c_fit ** 2)
        _, c_te, raw_te = arm_split(bank, "test", prior, 200)
        holdout = ((raw_te - bank["prices_test"][:200]) / spreads) @ vectors
        cumulative = np.cumsum(holdout ** 2, 1) / np.sum(holdout ** 2, 1, keepdims=True)
        lo, mid, hi = np.quantile(cumulative, [.05, .5, .95], axis=0)
        index = np.arange(1, 64)
        ax.fill_between(index, lo, hi, color="#cccccc", label="simulated noise, 5-95%")
        ax.plot(index, mid, color="#777777", lw=1)
        entry = {"noise_directions": int(noise_dirs.sum()),
                 "holdout_share_in_noise_directions_q05_50_95": np.quantile(
                     np.sum(holdout[:, noise_dirs] ** 2, 1) / np.sum(holdout ** 2, 1), [.05, .5, .95]), "cases": {}}
        for case in CASES:
            residual = (observations[case] - pilot.prices(np.r_[ls[f"{case}_theta_ls"], 1.0])) / spreads
            projection = residual @ vectors
            share = np.cumsum(projection ** 2) / np.sum(projection ** 2)
            ax.plot(index, share, color=case_style[case][0], ls=case_style[case][1], lw=1.8, label=case)
            entry["cases"][case] = {"rms_all": float(np.sqrt(np.mean(residual ** 2))),
                                    "rms_in_noise_directions": float(np.sqrt(np.mean(projection[noise_dirs] ** 2))),
                                    "share_in_noise_directions": float(np.sum(projection[noise_dirs] ** 2)
                                                                       / np.sum(projection ** 2))}
        first_noise = int(np.argmax(noise_dirs)) + 1
        ax.axvline(first_noise - .5, color="black", lw=.8, ls=":")
        ax.text(first_noise + .5, .05, "noise directions", fontsize=8)
        lo_c, hi_c = PRIORS[prior]["c_bounds"]
        ax.set(xlabel="direction, sorted by variation of clean Heston surfaces", ylabel="cumulative share of residual energy",
               title=f"Training prior $c\\in[{lo_c:g},{hi_c:g}]$: SPX RMS in noise directions "
                     f"{entry['cases']['market']['rms_in_noise_directions']:.1f} of {entry['cases']['market']['rms_all']:.1f}")
        ax.legend(fontsize=7, loc="center right")
        subspace[prior] = entry
    fig.tight_layout()
    fig.savefig(figures / "misfit-directions.png", dpi=130)
    plt.close(fig)
    results["misfit_directions"] = subspace

    write_json(evidence / "results.json", results)
    print("arm | checkpoint | epoch | holdout max cov. err. | market SME | market width | market outside | sml SME")
    for arm, summary in results["arms"].items():
        for checkpoint, entry in summary["checkpoints"].items():
            cases = entry["cases"]
            fmt = lambda v: "/".join(f"{x:.2g}" for x in v)
            market = cases.get("market", {})
            print(arm, checkpoint, summary["selected_epoch"], fmt(entry["holdout_max_coverage_error"]),
                  fmt(market.get("standardized_mean_error", [np.nan])), fmt(market.get("width_ratio", [np.nan])),
                  market.get("outside_prior_fraction"),
                  fmt(cases.get("synthetic-market-like", {}).get("standardized_mean_error", [np.nan])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("bank", "preprocessing", "reference", "train", "evaluate", "report"):
        p = sub.add_parser(name)
        p.add_argument("--payload", required=True)
        p.add_argument("--evidence", required=name != "bank")
        if name == "bank":
            p.add_argument("--workers", type=int, default=2)
            p.add_argument("--smoke", action="store_true")
            p.add_argument("--train-rows", type=int, default=SPLITS["train"])
            p.add_argument("--validation-rows", type=int, default=SPLITS["validation"])
            p.add_argument("--test-rows", type=int, default=SPLITS["test"])
        if name == "reference":
            p.add_argument("--case", choices=CASES, default="market")
            p.add_argument("--prior", choices=list(PRIORS), default="wide")
            p.add_argument("--seed", type=int, default=SEED)
            p.add_argument("--tune", type=int, default=3000)
            p.add_argument("--draws", type=int, default=8000)
        if name in ("train", "evaluate"):
            p.add_argument("--arm", choices=list(ARMS), required=True)
            p.add_argument("--tag", default="", help="suffix for a repeated arm, e.g. -e300")
        if name == "train":
            p.add_argument("--epochs", type=int, default=EPOCHS)
            p.add_argument("--smoke", action="store_true")
        if name == "evaluate":
            p.add_argument("--checkpoints", nargs="+", default=["best"])
            p.add_argument("--test-rows", type=int, default=300)
            p.add_argument("--test-draws", type=int, default=200)
            p.add_argument("--case-draws", type=int, default=4096)
            p.add_argument("--references", default=None, help="directory of the wide-prior references")
    args = parser.parse_args()
    {"bank": cmd_bank, "preprocessing": cmd_preprocessing, "reference": cmd_reference,
     "train": cmd_train, "evaluate": cmd_evaluate, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
