"""Figures and results.json for the full-scale repeat of the misspecification study.

The full-scale runs (300,000 surfaces, 300 epochs) are compared with their reduced-scale counterparts
(64,000 surfaces, 300 epochs) and with the PyMC references of each model. Run from lab/ with PYTHONPATH=. :

    pixi run --locked -e core-reference python scripts/misspecification_full_scale_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from scripts import misspecification_study as base  # noqa: E402
from scripts import misspecification_discrepancy as disc  # noqa: E402

ROOT = LAB / "evidence" / "pilot-results" / "2026-11-29"
FULL, ABLATION, DISCREPANCY = ROOT / "misspecification-full-scale", ROOT / "misspecification-ablation", ROOT / "misspecification-discrepancy"
CASES = ("synthetic-market-like", "market")
HESTON = [r"$v_0$", r"$\kappa$", r"$\theta$", r"$\nu$", r"$\rho$", "$c$"]


def load(path):
    return json.loads(Path(path).read_text())


def iid_run(directory, checkpoint="best"):
    evaluation = load(directory / "evaluation.json")["checkpoints"][checkpoint]
    with np.load(directory / "draws.npz") as stored:
        draws = {case: stored[f"{checkpoint}__{case}"] for case in CASES}
    return evaluation, draws


def discrepancy_run(directory):
    evaluation = load(directory / "evaluation-best.json")
    with np.load(directory / "draws-best.npz") as stored:
        draws = {case: disc.natural(stored[case]) for case in CASES}
    return evaluation, draws


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from sbi4f_tutorial.shared import plots
        plots.style()
    except Exception:
        pass
    figures = FULL / "full-scale-figures"
    figures.mkdir(exist_ok=True)
    runs = {
        "notebook recipe": {"reduced": iid_run(ABLATION / "arms" / "A1-tutorial-e300"),
                            "full": iid_run(FULL / "arms" / "A1-tutorial-full"), "prior": "narrow"},
        "i.i.d. noise, c ≤ 30": {"reduced": iid_run(ABLATION / "arms" / "A5-wide-c-e300"),
                                 "full": iid_run(FULL / "arms" / "A5-wide-c-full"), "prior": "wide"},
        "GP discrepancy": {"reduced": discrepancy_run(DISCREPANCY / "runs" / "D1-discrepancy-e300"),
                           "full": discrepancy_run(FULL / "runs" / "D1-discrepancy-full"), "prior": "discrepancy"},
    }
    references = {("narrow", case): base.reference_draws(case, "narrow", ABLATION) for case in CASES}
    references.update({("wide", case): base.reference_draws(case, "wide", ABLATION) for case in CASES})
    references.update({("discrepancy", case): disc.natural(disc.reference_draws(case, DISCREPANCY)) for case in CASES})
    tutorial = load(base.TUTORIAL_EVALUATION)["cases"]

    results = {"format": "misspecification_full_scale_results_v1", "runs": {}}
    for model, entry in runs.items():
        results["runs"][model] = {}
        for scale in ("reduced", "full"):
            evaluation, _ = entry[scale]
            cases = evaluation["cases"]
            holdout = evaluation["holdout"]
            results["runs"][model][scale] = {
                "holdout_max_coverage_error": holdout["max_coverage_error"],
                "cases": {case: {k: cases[case][k] for k in ("standardized_mean_error", "width_ratio", "outside_prior_fraction")
                                 if k in cases[case]} for case in CASES}}

    # Figure 1: largest Heston gap to PyMC, reduced against full scale, on SPX and on the synthetic control.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    labels = list(runs)
    for ax, case in zip(axes, CASES[::-1]):
        width = .35
        for k, scale in enumerate(("reduced", "full")):
            heights = [np.max(np.asarray(runs[m][scale][0]["cases"][case]["standardized_mean_error"], float)[:5]) for m in labels]
            ax.bar(np.arange(3) + (k - .5) * width, heights, width, color=("#9fb7d4", "#1f4e79")[k],
                   label=("64k surfaces, 300 epochs", "300k surfaces, 300 epochs")[k])
            for x, h in zip(np.arange(3) + (k - .5) * width, heights):
                ax.text(x, h * 1.08, f"{h:.1f}", ha="center", fontsize=8)
        notebook = np.max(np.asarray(tutorial[case]["comparison"]["standardized_mean_error"], float)[:5])
        ax.plot([-.45], [notebook], marker="*", ms=12, color="#cc0000", ls="none", label=f"notebook network: {notebook:.1f}")
        ax.axhline(1, color="black", lw=.8)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(3), labels)
        ax.set_title("SPX quotes" if case == "market" else "synthetic market-like control")
    axes[0].set_ylabel("largest |mean gap| over the Heston parameters\n(PyMC standard deviations, each model's own reference)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "gaps-by-scale.png", dpi=130)
    plt.close(fig)

    # Figure 2: SPX posteriors at full scale against the PyMC reference of each model.
    fig, axes = plt.subplots(3, 6, figsize=(17, 8))
    for row, (model, entry) in enumerate(runs.items()):
        _, draws = entry["full"]
        _, reduced = entry["reduced"]
        ref = references[(entry["prior"], "market")]
        for j in range(6):
            ax = axes[row, j]
            pool = np.r_[draws["market"][:, j], ref[:, j], reduced["market"][:, j]]
            lo, hi = np.quantile(pool, [.005, .995])
            bins = np.linspace(lo, hi, 50)
            ax.hist(ref[:, j], bins=bins, density=True, color="black", alpha=.3, label="PyMC")
            ax.hist(reduced["market"][:, j], bins=bins, density=True, histtype="step", color="#9fb7d4", lw=1.3, label="64k")
            ax.hist(draws["market"][:, j], bins=bins, density=True, histtype="step", color="#1f4e79", lw=1.6, label="300k")
            ax.set_yticks([])
            ax.set_xlabel(HESTON[j])
        axes[row, 0].set_ylabel(model)
        axes[row, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("SPX quotes: amortized posteriors at 64k and 300k surfaces against PyMC, model by model", y=1.0)
    fig.tight_layout()
    fig.savefig(figures / "spx-posteriors.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: discrepancy parameters on SPX.
    _, full_draws = runs["GP discrepancy"]["full"]
    _, reduced_draws = runs["GP discrepancy"]["reduced"]
    ref = references[("discrepancy", "market")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, j, label in zip(axes, (6, 7, 8), ("$a$ (bp of vol)", r"$\ell$", r"$\omega$")):
        pool = np.r_[full_draws["market"][:, j], ref[:, j], reduced_draws["market"][:, j]]
        bins = np.linspace(*np.quantile(pool, [.005, .995]), 50)
        ax.hist(ref[:, j], bins=bins, density=True, color="black", alpha=.3, label="PyMC")
        ax.hist(reduced_draws["market"][:, j], bins=bins, density=True, histtype="step", color="#9fb7d4", lw=1.3, label="64k")
        ax.hist(full_draws["market"][:, j], bins=bins, density=True, histtype="step", color="#1f4e79", lw=1.6, label="300k")
        if j == 8:
            ax.axvline(1, color="#999999", ls="--", lw=.8)
        ax.set_yticks([])
        ax.set_xlabel(label)
    axes[-1].legend(fontsize=8)
    fig.suptitle("SPX quotes: discrepancy parameters", y=1.02)
    fig.tight_layout()
    fig.savefig(figures / "spx-discrepancy-parameters.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: calibration on simulated holdouts, reduced against full scale.
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for ax, (model, entry) in zip(axes, runs.items()):
        names = HESTON if model != "GP discrepancy" else HESTON + ["$a$", r"$\ell$", r"$\omega$"]
        width = .38
        for k, scale in enumerate(("reduced", "full")):
            values = np.asarray(entry[scale][0]["holdout"]["max_coverage_error"], float)
            ax.bar(np.arange(len(values)) + (k - .5) * width, values, width, color=("#9fb7d4", "#1f4e79")[k],
                   label=("64k", "300k")[k])
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_title(model)
    axes[0].set_ylabel("largest |empirical - nominal| coverage")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "holdout-coverage-by-scale.png", dpi=130)
    plt.close(fig)

    base.write_json(FULL / "results.json", results)
    for model, entry in results["runs"].items():
        for scale, values in entry.items():
            print(model, scale, "SPX", np.round(values["cases"]["market"]["standardized_mean_error"], 2).tolist(),
                  "control", np.round(values["cases"]["synthetic-market-like"]["standardized_mean_error"], 2).tolist())


if __name__ == "__main__":
    main()
