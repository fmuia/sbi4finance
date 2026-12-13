# NUTS references for the discrepancy models (13 December 2026)

## Question

The exact posteriors of the discrepancy models D1 and D2 (nine parameters: five Heston parameters, the noise multiplier
`c` and the discrepancy parameters `a`, `l`, `omega`) were sampled with PyMC's DEMetropolisZ. On the SPX quotes those
references missed the repository's convergence gates. This record replaces them with NUTS references, as
`lab/plans/mcmc-policy.md` recommends for differentiable posteriors, and asks whether the earlier comparisons still hold.

## Method

1. **Differentiable pricers.** `scripts/misspecification_nuts.py` writes the Heston, Heston-with-Kou-jumps and
   two-factor pricers in JAX, with the Lewis formula on fixed Gauss-Legendre panels. The panels double in width up to
   `16/sqrt(T)` and then keep that width up to `240/sqrt(T)`. The cutoff is three times that of
   `misspecification_expansion.py`: with the earlier cutoff, a prior draw with a large vol-of-vol was off by 0.62
   half-spreads, because the characteristic function decays slowly there.
2. **Same target as before.** The log-likelihood is the Gaussian likelihood of `misspecification_discrepancy.py`, with
   the same covariance, jitter, uniform priors and coordinates.
3. **Sampler.** PyMC declares the uniform priors and runs NUTS. The log-likelihood and its gradient come from JAX
   through a PyTensor operation (PyMC's black-box likelihood pattern), so the locked environment needs no new package.
   Each reference runs 4 chains with 1,500 tuning and 2,000 kept draws and a target acceptance of 0.9. The chains start
   from draws of the DEMetropolisZ reference.
4. **Gate rule.** Rank-normalized split R-hat at most 1.01 and bulk and tail ESS at least 400 for every parameter.
   Divergences are recorded separately.

## Validation

`validation.json` holds the checks that `lab/plans/mcmc-policy.md` asks for.

| check | result |
|---|---|
| JAX Heston prices against the notebook pricer, at draws of the four DEMetropolisZ references | at most 4e-6 half-spreads |
| the same, at 300 prior draws | median 2e-9, 99th percentile 0.002, maximum 0.26 half-spreads (one draw in a corner with a large vol-of-vol) |
| JAX Heston with jumps against the tutorial pricer, at the SPX fit | 4e-6 half-spreads |
| JAX two-factor pricer against the numpy pricer of 1 December, at the SPX fit | 0.004 half-spreads (the numpy pricer has the shorter cutoff) |
| D2 log-likelihood, JAX against numpy, at 10 reference draws | at most 5.5e-7 |
| gradient against central finite differences | relative error at most 1e-4 |
| cost of one log-likelihood and gradient | 2.4 to 3.6 ms, depending on the load |
| NUTS through the same operation on a correlated three-dimensional Gaussian, three seeds, 4 x 5,000 draws | standard deviations within 1.6%, correlations within 0.025; mean errors up to 2.9 Monte Carlo standard errors, with mixed signs (RMS 1.6 over the nine coordinate-seed pairs) |

## Results

Every NUTS reference of D1 and D2 except the first D2 run on SPX passes the gates. The DEMetropolisZ references failed them on
both D1 cases and on D2 with SPX.

| reference | NUTS: max R-hat | bulk / tail ESS (min) | divergences | minutes | DEMetropolisZ: max R-hat | bulk / tail ESS (min) |
|---|---|---|---|---|---|---|
| D1, SPX | 1.008 | 839 / 1329 | 3 | 24 | 1.033 | 370 / 457 |
| D1, synthetic control | 1.003 | 2692 / 2180 | 0 | 19 | 1.014 | 653 / 878 |
| D2, SPX, first run | 1.018 | 202 / 117 | 24 | 19 | 1.009 | 428 / 372 |
| D2, SPX, 8 chains, target acceptance 0.95 | 1.005 | 1552 / 2083 | 1 | 62 | (same) | |
| D2, synthetic control | 1.002 | 1999 / 1672 | 1 | 27 | 1.004 | 1065 / 1229 |
| two-factor + jumps + discrepancy (18 parameters), SPX, dense mass matrix | 1.538 | 7 / 11 | 23 | 41 | — | |
| the same with the informative prior (a up to 50 bp, c up to 3) | 2.426 | 5 / 11 | 231 | 36 | — | |
| the same with a up to 25 bp | 1.552 | 7 / 11 | 129 | 42 | — | |

![D2 on SPX: NUTS, DEMetropolisZ and the network](nuts-figures/marginals-D2-market-mixed.png)

1. **The DEMetropolisZ references were right in the bulk.** Their medians lie within 0.2 NUTS standard deviations of
   the NUTS medians in every case. Against the converged NUTS references, their standard deviations are 0.82 to 1.02
   times those of NUTS. The comparisons made with them still hold.
2. **D2 on SPX has a thin tail at long length scales.** In the first D2 run, two of the four chains made long excursions
   to `log l` near 0 (`l` about 1, against a median of 0.26), together with a larger noise multiplier (`c` about 2.5).
   3.5% of the draws lay at `log l > -0.5`; most of the 24 divergences occurred there. The excursions caused the high
   R-hat and the low ESS. DEMetropolisZ never visited this region: its largest `log l` was -0.67.
3. **The tail carries little mass.** In the second run, four of the eight chains started from network draws, mostly in
   that region. Every chain moved to the main region during tuning. Only 0.3% of the pooled draws lie at
   `log l > -0.5`. With a target acceptance of 0.95, the run passes the gates with one divergence.
4. **The full-scale networks are wrong about the discrepancy parameters on SPX.** Their medians of `log l` lie 3.6 to 5.3
   NUTS standard deviations above the NUTS median. 64% to 65% of their draws lie at `log l > -0.5`, where the exact
   posterior has less than 4% of its mass. Their intervals for `l`, `a` and `omega` are 1.7 to 3.0 times too wide. The
   Heston parameters agree better (medians within 1.5 standard deviations). On the controls, the networks' intervals
   are 1.0 to 5.3 times as wide as those of NUTS.

![Network and DEMetropolisZ medians against NUTS](nuts-figures/median-differences.png)

The figures `nuts-figures/marginals-<model>-<case>.png` show all nine marginals for every reference.

The two-factor references are discussed in `../misspecification-twofactor/README.md` and, for the informative priors, in `../misspecification-prior-fix/README.md`; under every prior their chains settle in more than one mode. Three of its four chains agree (R-hat 1.011 among them, ESS 211 and 160); the fourth stayed in a minor mode with a lower likelihood.

## Files

- `validation.json`: the checks above.
- `references/<model>-<case>[-<tag>]/`: `run.json` (settings, seeds, starting points, versions, timing),
  `diagnostics.json` (unrounded R-hat and ESS per parameter, divergences, tree depth) and `display-draws.npz`
  (every fourth draw). The full traces are outside git (`trace.npz`, path and SHA-256 in `run.json`).
- `comparison.json` and `nuts-figures/`: NUTS against DEMetropolisZ and against the full-scale networks.

## Reproduce

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment:

```bash
python scripts/misspecification_nuts.py validate
python scripts/misspecification_nuts.py reference --model D2 --case market
python scripts/misspecification_nuts.py reference --model D2 --case market --chains 8 --init-network 4 --target-accept .95 --tag=-mixed
python scripts/misspecification_nuts.py regate
python scripts/misspecification_nuts.py compare
```

The other references use `--model D1` and `--case synthetic-market-like`.
