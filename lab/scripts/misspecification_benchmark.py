"""Known-truth benchmark for the misspecification study (lab/plans/MISSPECIFICATION-PLAN.md).

The SPX quotes have no ground truth. Here the data come from Heston with Kou double-exponential jumps, which
Heston cannot reproduce, on the same 63-quote grid and with quote noise of known size. The true noiseless
prices are therefore known, and so is the pseudo-true Heston parameter: the weighted least-squares fit of Heston
to the noiseless surface. Each trained network is applied to the same data sets, and the record measures:

  - coverage of the pseudo-true Heston parameters by central posterior intervals;
  - coverage of the true noiseless prices by the posterior predictive of the signal: P(theta) for the i.i.d.
    models, and P(theta) + delta for the discrepancy model, with delta drawn from its Gaussian conditional
    given the data;
  - the least-squares detection statistics of the ablation: c_LS and the lag-1 residual correlation.

Run from lab/ with PYTHONPATH=. and the locked core-reference environment:
  simulate   draw the benchmark data sets and fit the pseudo-true parameters
  evaluate   apply one trained network to every data set
  report     figures and results.json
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
from scripts import misspecification_discrepancy as disc  # noqa: E402

SEED = base.SEED + 7
PHYSICAL = base.PHYSICAL
# Benchmark law: Heston inside the networks' prior box, plus Kou jumps (intensity per year, probability of an
# upward jump, inverse mean sizes of upward and downward log-jumps).
HESTON_RANGES = np.array([[.015, .05], [1., 6.], [.02, .08], [.8, 2.5], [-.85, -.5]])
JUMP_RANGES = np.array([[.3, 2.5], [.1, .4], [20., 50.], [8., 25.]])
C_RANGE = (.4, 1.)
NODES, CUTOFF = 4096, 800.


def svj_prices(heston, jumps, nodes=NODES, cutoff=CUTOFF):
    from sbi4f_tutorial.heston_options import control_variate
    records = base.read_task()["records"]
    arrays = {k: np.asarray(records[k], float) for k in ("forward", "strike", "discount", "maturity")}
    pars = dict(kappa=heston[1], theta=heston[2], vol_of_vol=heston[3], rho=heston[4], jump_intensity=jumps[0],
                jump_up_probability=jumps[1], jump_up_rate=jumps[2], jump_down_rate=jumps[3])
    return control_variate.european_price(arrays["forward"], arrays["strike"], arrays["discount"], arrays["maturity"],
                                          pars, heston[0], put=np.asarray(records["option_type"]) == "put",
                                          nodes=nodes, upper_limit=cutoff)


def lag1(residual):
    d = disc.design()
    order = [np.flatnonzero(d["maturity"] == t)[np.argsort(d["z"][d["maturity"] == t])] for t in np.unique(d["maturity"])]
    return float(np.mean([np.corrcoef(residual[idx][:-1], residual[idx][1:])[0, 1] for idx in order]))


def heston_fit(pilot, target, start):
    from scipy.optimize import least_squares
    bounds = base.prior_bounds("narrow")[:5]
    b = base.half_spread()
    start = np.clip(start, bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6)
    result = least_squares(lambda th: (target - pilot.prices(np.r_[th, 1.0])) / b, start,
                           bounds=(bounds[:, 0], bounds[:, 1]), x_scale=bounds[:, 1] - bounds[:, 0], max_nfev=200)
    return result.x, result.fun


def cmd_simulate(args):
    out = Path(args.evidence)
    payload = Path(args.payload)
    payload.mkdir(parents=True, exist_ok=True)
    if (payload / "benchmark.npz").exists():
        raise FileExistsError("benchmarks are immutable")
    jump_ranges = JUMP_RANGES if args.jump_ranges is None else np.array(args.jump_ranges, float).reshape(4, 2)
    seeds = [SEED, args.count] if args.jump_ranges is None else [SEED, args.count, *np.round(1000 * jump_ranges).astype(int).ravel()]
    rng = np.random.default_rng(np.random.SeedSequence(seeds))
    pilot = base.make_pilot("wide")
    b = base.half_spread()
    rows, started = [], time.time()
    accuracy = []
    while len(rows) < args.count:
        heston = rng.uniform(HESTON_RANGES[:, 0], HESTON_RANGES[:, 1])
        jumps = rng.uniform(jump_ranges[:, 0], jump_ranges[:, 1])
        c_true = rng.uniform(*C_RANGE)
        eps = rng.standard_normal(63)
        try:
            clean = svj_prices(heston, jumps)
            if len(accuracy) < 5:
                accuracy.append(float(np.max(np.abs(clean - svj_prices(heston, jumps, 2 * NODES, 2 * CUTOFF)) / b)))
        except ValueError:
            continue
        y = clean + c_true * b * eps
        theta_star, resid_star = heston_fit(pilot, clean, heston)
        theta_ls, resid_ls = heston_fit(pilot, y, theta_star)
        rows.append({"heston": heston, "jumps": jumps, "c_true": c_true, "clean": clean, "y": y, "theta_star": theta_star,
                     "misfit_rms": float(np.sqrt(np.mean(resid_star ** 2))), "c_ls": float(np.sqrt(np.sum(resid_ls ** 2) / 58)),
                     "lag1": lag1(resid_ls)})
        print(f"{len(rows)}/{args.count}: misfit {rows[-1]['misfit_rms']:.2f} c_ls {rows[-1]['c_ls']:.2f} "
              f"lag1 {rows[-1]['lag1']:.2f} ({time.time() - started:.0f}s)", flush=True)
    arrays = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(payload / "benchmark.npz", **arrays)
    record = {"format": "misspecification_benchmark_v1", "seed": SEED, "count": args.count,
              "law": {"heston_uniform_ranges": dict(zip(PHYSICAL, HESTON_RANGES.tolist())),
                      "kou_jump_uniform_ranges": dict(zip(("intensity", "up_probability", "up_rate", "down_rate"),
                                                          jump_ranges.tolist())),
                      "c_uniform_range": C_RANGE, "noise": "y = P_SVJ + c b eps, eps ~ N(0, I)",
                      "pricer": f"control_variate.european_price, {NODES} nodes, cutoff {CUTOFF}"},
              "pricing_check_max_abs_change_in_half_spreads_when_doubling": accuracy,
              "pseudo_true": "weighted least squares of Heston to the noiseless surface, weights 1/b, inside the prior box",
              "seconds": time.time() - started, "benchmark_sha256": base.digest(payload / "benchmark.npz"),
              "summary": {"misfit_rms_q05_50_95": np.quantile(arrays["misfit_rms"], [.05, .5, .95]),
                          "lag1_q05_50_95": np.quantile(arrays["lag1"], [.05, .5, .95])},
              "code_revision": base.git_revision(), "versions": base.versions()}
    base.write_json(out / "benchmark.json", record)
    np.savez_compressed(out / "benchmark-data.npz", **arrays)


class _Unpickler(pickle.Unpickler):
    """The ablation arms were trained with misspecification_study.py run as __main__, so their pickles name
    __main__.Preprocessor; map that name to the class in the imported module."""

    def find_class(self, module, name):
        if module == "__main__" and name == "Preprocessor":
            return base.Preprocessor
        return super().find_class(module, name)


def load_network(model_dir):
    import bayesflow  # noqa: F401
    import keras
    keras.utils.set_random_seed(SEED + 1)
    with open(Path(model_dir) / "preprocessor.pkl", "rb") as stream:
        pre = _Unpickler(stream).load()
    return keras.saving.load_model(Path(model_dir) / "best.keras"), pre


def cmd_evaluate(args):
    with np.load(Path(args.evidence) / "benchmark-data.npz") as stored:
        bench = {k: stored[k] for k in stored.files}
    approximator, pre = load_network(args.model)
    if args.kind == "discrepancy":
        disc.set_variant(args.variant)
        names = disc.NET_NAMES
    else:
        names = PHYSICAL + [base.PRIORS[args.prior]["target"]]
    started = time.time()
    values = approximator.sample(conditions={"observations": pre(bench["y"]).astype(np.float32)}, num_samples=args.draws)
    draws = np.concatenate([np.asarray(values[name], dtype=float) for name in names], axis=-1)
    if args.kind == "discrepancy":
        draws = disc.natural(disc.from_network(draws))
    elif names[-1] == "log_c":
        draws[..., 5] = np.exp(draws[..., 5])
    truth = bench["theta_star"]
    coverage = {}
    for level in (.5, .9):
        lo, hi = np.quantile(draws[..., :5], [(1 - level) / 2, (1 + level) / 2], axis=1)
        coverage[f"{int(100 * level)}"] = ((truth >= lo) & (truth <= hi)).mean(0)
    sd = draws[..., :5].std(1)
    z_error = (draws[..., :5].mean(1) - truth) / sd
    pilot = base.make_pilot("wide")
    b, s = base.half_spread(), disc.design()["vega_per_bp"]
    rng = np.random.default_rng(SEED + 2)
    price_cover, price_width, price_rmse = [], [], []
    for i in range(len(truth)):
        signals = []
        for j in rng.choice(args.draws, args.predictive, replace=False):
            row = draws[i, j]
            theta = np.clip(row[:5], base.prior_bounds("narrow")[:5, 0], base.prior_bounds("narrow")[:5, 1])
            mean = pilot.prices(np.r_[theta, 1.0])
            if args.kind == "discrepancy":
                c, a, ell, omega = row[5], row[6], row[7], float(np.clip(row[8], 0., 1.))
                k_delta = a ** 2 * np.outer(s, s) * disc.kernel(ell, omega)
                total = np.diag((c * b) ** 2) + k_delta + disc.JITTER * np.diag(b ** 2)
                gain = np.linalg.solve(total, k_delta).T
                cond_mean = gain @ (bench["y"][i] - mean)
                cond_cov = k_delta - gain @ k_delta
                cond_cov = .5 * (cond_cov + cond_cov.T) + 1e-9 * np.diag(b ** 2)
                mean = mean + cond_mean + np.linalg.cholesky(cond_cov) @ rng.standard_normal(63)
            signals.append(mean)
        signals = np.array(signals)
        lo, hi = np.quantile(signals, [.05, .95], axis=0)
        clean = bench["clean"][i]
        price_cover.append(((clean >= lo) & (clean <= hi)).mean())
        price_width.append(float(np.median((hi - lo) / b)))
        price_rmse.append(float(np.sqrt(np.mean(((signals.mean(0) - clean) / b) ** 2))))
    result = {"format": "misspecification_benchmark_evaluation_v1", "name": args.name, "model": str(args.model),
              "kind": args.kind, "variant": args.variant if args.kind == "discrepancy" else None,
              "prior": args.prior if args.kind == "iid" else None, "draws": args.draws, "predictive_draws": args.predictive,
              "pseudo_true_coverage": coverage,
              "pseudo_true_standardized_error_rms": np.sqrt(np.mean(z_error ** 2, 0)),
              "posterior_sd_median": np.median(sd, 0),
              "price_coverage_90": {"mean": float(np.mean(price_cover)), "per_dataset": price_cover},
              "price_interval_width_median_half_spreads": float(np.median(price_width)),
              "price_rmse_half_spreads": {"median": float(np.median(price_rmse)), "per_dataset": price_rmse},
              "noise_c_median": np.median(draws[..., 5], 1), "seconds": time.time() - started,
              "code_revision": base.git_revision(), "versions": base.versions()}
    out = Path(args.evidence) / "evaluations"
    base.write_json(out / f"{args.name}.json", result)
    np.savez_compressed(out / f"{args.name}.npz", posterior_mean=draws.mean(1), posterior_sd=draws.std(1),
                        q05=np.quantile(draws, .05, axis=1), q95=np.quantile(draws, .95, axis=1))
    print(args.name, "coverage90", np.round(coverage["90"], 2).tolist(), "price coverage", round(np.mean(price_cover), 3),
          "width", round(float(np.median(price_width)), 2), "rmse", round(float(np.median(price_rmse)), 2))


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from sbi4f_tutorial.shared import plots
        plots.style()
    except Exception:
        pass
    evidence = Path(args.evidence)
    figures = evidence / "benchmark-figures"
    figures.mkdir(exist_ok=True)
    with np.load(evidence / "benchmark-data.npz") as stored:
        bench = {k: stored[k] for k in stored.files}
    evaluations = {p.stem: json.loads(p.read_text()) for p in sorted((evidence / "evaluations").glob("*.json"))}
    ablation = json.loads((base.LAB / "evidence" / "pilot-results" / "2026-11-29" / "misspecification-ablation" /
                           "results.json").read_text())
    spx = ablation["predictive_check"]["least_squares"]["cases"]["market"]
    spx_misfit = ablation["references"]["market-narrow"]["best_fit_residual_rms_half_spreads"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].hist(bench["misfit_rms"], bins=20, color="#9fb7d4")
    axes[0].axvline(spx_misfit, color="#cc0000", lw=2, label=f"SPX: {spx_misfit:.1f}")
    axes[0].set(xlabel="RMS misfit of the best Heston surface (half-spreads)", ylabel="data sets", title="Size of the misfit")
    axes[1].hist(bench["lag1"], bins=20, color="#9fb7d4")
    axes[1].axvline(spx["lag1"], color="#cc0000", lw=2, label=f"SPX: {spx['lag1']:.2f}")
    axes[1].axvline(.27, color="black", ls="--", lw=1, label="largest i.i.d. holdout: 0.27")
    axes[1].set(xlabel="lag-1 correlation of least-squares residuals", title="Structure of the misfit")
    axes[2].scatter(bench["c_true"], bench["c_ls"], s=12, color="#1f4e79")
    axes[2].set(xlabel="true noise multiplier $c$", ylabel="$c_{LS}$", title="Least-squares noise level")
    for ax in axes[:2]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "benchmark-misfit.png", dpi=130)
    plt.close(fig)

    names = list(evaluations)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    width = .8 / max(1, len(names))
    for k, name in enumerate(names):
        cov = np.asarray(evaluations[name]["pseudo_true_coverage"]["90"], float)
        axes[0].bar(np.arange(5) + (k - len(names) / 2 + .5) * width, cov, width, label=name)
    axes[0].axhline(.9, color="black", lw=.8)
    axes[0].set_xticks(np.arange(5), [r"$v_0$", r"$\kappa$", r"$\theta$", r"$\nu$", r"$\rho$"])
    axes[0].set(ylim=(0, 1), ylabel="share of data sets", title="90% intervals covering the pseudo-true Heston parameter")
    axes[0].legend(fontsize=7)
    coverage = [evaluations[n]["price_coverage_90"]["mean"] for n in names]
    widths = [evaluations[n]["price_interval_width_median_half_spreads"] for n in names]
    axes[1].bar(np.arange(len(names)), coverage, color="#1f4e79")
    for x, (cv, w) in enumerate(zip(coverage, widths)):
        axes[1].text(x, cv + .02, f"width {w:.1f}", ha="center", fontsize=8)
    axes[1].axhline(.9, color="black", lw=.8)
    axes[1].set_xticks(np.arange(len(names)), names, rotation=15, ha="right", fontsize=8)
    axes[1].set(ylim=(0, 1.05), ylabel="share of quotes", title="90% intervals covering the true noiseless price")
    fig.tight_layout()
    fig.savefig(figures / "benchmark-coverage.png", dpi=130)
    plt.close(fig)

    # Per data set: price coverage and accuracy against the size of the misfit, and the recovered noise level.
    misfit = bench["misfit_rms"]
    edges = np.quantile(misfit, [0, 1 / 3, 2 / 3, 1])
    tercile = np.clip(np.searchsorted(edges, misfit, side="right") - 1, 0, 2)
    by_tercile = {}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for name in names:
        cover = np.asarray(evaluations[name]["price_coverage_90"]["per_dataset"], float)
        rmse = np.asarray(evaluations[name]["price_rmse_half_spreads"]["per_dataset"], float)
        c_post = np.asarray(evaluations[name]["noise_c_median"], float)
        means = [float(cover[tercile == t].mean()) for t in range(3)]
        by_tercile[name] = means
        line = axes[0].plot(misfit, cover, "o", ms=3.5, alpha=.5, label=name)[0]
        axes[0].plot([np.median(misfit[tercile == t]) for t in range(3)], means, "-", color=line.get_color(), lw=2)
        axes[1].plot(misfit, rmse, "o", ms=3.5, alpha=.6, color=line.get_color(), label=name)
        axes[2].plot(bench["c_true"], c_post, "o", ms=3.5, alpha=.6, color=line.get_color(), label=name)
    axes[0].axhline(.9, color="black", lw=.8)
    axes[0].set(xlabel="RMS misfit of the best Heston surface (half-spreads)", ylabel="share of quotes covered",
                ylim=(-.02, 1.02), title="90% price coverage per data set\n(lines: means by tercile of the misfit)")
    top = float(misfit.max())
    axes[1].plot([0, top], [0, top], ":", color="black", lw=1, label="error = misfit")
    axes[1].set(xlabel="RMS misfit of the best Heston surface (half-spreads)",
                ylabel="RMS error of the predicted signal (half-spreads)", title="Accuracy of the predicted noiseless prices")
    axes[2].plot([.4, 1.], [.4, 1.], ":", color="black", lw=1, label="recovered = true")
    axes[2].set(xlabel="true noise multiplier $c$", ylabel="posterior median of $c$", yscale="log",
                title="Recovered quote-noise level")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "benchmark-by-dataset.png", dpi=130)
    plt.close(fig)

    results = {"format": "misspecification_benchmark_results_v1", "benchmark": json.loads((evidence / "benchmark.json").read_text()),
               "misfit_tercile_edges_half_spreads": edges, "price_coverage_90_by_misfit_tercile": by_tercile,
               "evaluations": {n: {k: v for k, v in e.items() if k not in ("price_coverage_90", "price_rmse_half_spreads",
                                                                         "noise_c_median")}
                               | {"price_coverage_90": e["price_coverage_90"]["mean"],
                                  "price_rmse_half_spreads_median": e["price_rmse_half_spreads"]["median"]}
                               for n, e in evaluations.items()}}
    base.write_json(evidence / "results.json", results)
    for name, e in evaluations.items():
        print(name, "theta* cov90", np.round(e["pseudo_true_coverage"]["90"], 2).tolist(), "price cov90",
              round(e["price_coverage_90"]["mean"], 3), "width", round(e["price_interval_width_median_half_spreads"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("simulate", "evaluate", "report"):
        p = sub.add_parser(name)
        p.add_argument("--evidence", required=True)
        if name == "simulate":
            p.add_argument("--payload", required=True)
            p.add_argument("--count", type=int, default=40)
            p.add_argument("--jump-ranges", type=lambda text: [float(v) for v in text.split(",")], default=None,
                           help="eight numbers: low,high of the intensity, the up probability, the up rate and the down rate")
        if name == "evaluate":
            p.add_argument("--model", required=True, help="directory with best.keras and preprocessor.pkl")
            p.add_argument("--kind", choices=("iid", "discrepancy"), required=True)
            p.add_argument("--prior", choices=list(base.PRIORS), default="wide")
            p.add_argument("--variant", choices=list(disc.VARIANTS), default="D1")
            p.add_argument("--name", required=True)
            p.add_argument("--draws", type=int, default=1000)
            p.add_argument("--predictive", type=int, default=100)
    args = parser.parse_args()
    {"simulate": cmd_simulate, "evaluate": cmd_evaluate, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
