# An informative prior for the discrepancy (13 December 2026, afternoon)

## Question

With a weak prior (amplitude up to 300 bp, noise multiplier up to 30), the discrepancy of the two-factor model takes over
the SPX fit: the exact posterior puts the amplitude at 238 bp, and the model prices alone miss the quotes by 54
half-spreads (`../misspecification-twofactor/`). This record asks whether an informative prior keeps the model part
meaningful, and whether it lets the network resolve SPX.

## Prior

Everything is as in `../misspecification-twofactor/` except two bounds of the uniform prior box:

| coordinate | wide prior | informative prior | tighter variant |
|---|---|---|---|
| discrepancy amplitude `a` | 1 to 300 bp | 1 to 50 bp | 1 to 25 bp |
| noise multiplier `c` | 0.25 to 30 | 0.25 to 3 | 0.25 to 3 |

The upper bound of `c` was 30 only so that i.i.d. noise could absorb the misfit in the first ablation; with a structured
discrepancy it is no longer needed. The lower bound stays at 0.25, because the 1 December joint fit with a small
discrepancy (37 bp) puts `c` at 0.38. The kernel stays squared-exponential, so that only the prior changes.

The network for the informative prior reuses the 300,000 clean surfaces of `../misspecification-twofactor/`: the noise
and the discrepancy are drawn afresh in every batch, so only the training changes.

## Results

The cap keeps the model part close to the quotes, but the exact posterior then splits into two jump mechanisms that
one day of quotes cannot tell apart. The network does not improve: it fails on SPX and on its own low-noise simulations.

![Misfit of the model part under each prior](prior-fix-figures/model-part-misfit.png)

### Exact posterior (NUTS on SPX)

Each run has 4 chains, 1,000 tuning and 1,500 kept draws, with dense mass-matrix adaptation. Neither run passes the
gates: the chains settle in two modes and do not cross between them (50 bp: R-hat 2.4, 231 divergences, 36 minutes;
25 bp: R-hat 1.55, 129 divergences, 42 minutes).

| cap on a | mode | chains | median log-likelihood | a (bp) | omega | c | jumps | model part alone, RMS (hs) |
|---|---|---|---|---|---|---|---|---|
| 300 bp | (morning run) | 1, 2, 3 | -42 | 241 | 1.00 | 0.95 | 7.7 a year, mean 1% | 53.8 |
| 50 bp | A | 0, 3 | -65 | 44 | 0.81 | 0.8 to 1.0 | 0.12 a year, mean 23% | 11.5 |
| 50 bp | B | 1, 2 | -75 | 37 | 0.42 | 0.5 to 0.6 | 0.1 a year, mean 2% to 7% | 5.7 |
| 25 bp | A | 2 | -69 | 24 | 0.58 | 1.07 | 0.13 a year, mean 24% | 7.6 |
| 25 bp | B | 0, 1, 3 | -74 | 24 | 0.16 | 0.85 | negligible | 4.7 |

The least-squares fit without a discrepancy misses by 3.6 half-spreads. The lag-1 values in the figure use the
definition of `misspecification_expansion.py` (mean over maturities of the correlation at adjacent strikes).

1. **The cap does what it was meant to do for the model part.** In every mode the model prices alone miss SPX by 4.7 to
   11.5 half-spreads, against 54 with the wide prior. The tighter the cap, the smaller the miss.
2. **The jump mechanism is not identified.** Mode A explains SPX with rare large crashes (mean downward jump near the
   25% bound of the prior), a slower first factor (kappa about 3, vol-of-vol 1.3 to 2.0) and a discrepancy shared across
   maturities. Mode B uses small or no jumps, a fast first factor with a high vol-of-vol (kappa about 8.5, vol-of-vol 5.5
   to 5.8, near the bound of 6), close to the least-squares configuration, and a discrepancy specific to each maturity.
   Mode A has the
   higher likelihood by 5 to 10 units, but the chains never cross, so the posterior weights of the two modes are unknown.
3. **The maximum-likelihood fit finds mode B.** Started from the least-squares fit, the optimizer stops at a = 26 bp,
   omega = 0.14 and a model misfit of 4.1 half-spreads, with held-out maturities missed by 7.2 half-spreads pooled
   (least squares: 7.6). Details are in `../misspecification-kernels/README.md`.

### Network trained with the informative prior

- **Calibrated on simulations, again.** On 300 held-out simulations, 90% intervals cover 88% to 94% of the true values;
  the largest coverage error at any level is 0.10.
- **Worse on SPX than with the wide prior.** Over all 2,000 stored draws, the median log-likelihood is about -12,000
  (5th to 95th percentile: -47,000 to -3,200), against -65 to -75 for the chains of the two NUTS modes. The network
  trained with the wide prior gives about -3,000 (`network-resolution.json`). Its posterior-mean model prices miss by
  11.6 half-spreads.
- **It fails on its own simulations too** (`runs/twofactor-informative/resolution.json`, 15 test simulations per
  group). For an exact posterior the gap is near 0: in a Gaussian check with 18 parameters, 90% of data sets fall
  between -4 and +6 (`network-resolution.json`).

  | test simulations | median gap | range |
  |---|---|---|
  | `c < 0.5` | -5,551 | -75,491 to -227 |
  | `0.5 <= c < 1.2` | -874 | -39,146 to -67 |
  | `c >= 1.2` | -593 | -39,853 to -76 |

  Narrowing the noise prior made every simulated surface informative, and the network resolves none of them. Its
  marginal intervals have the right coverage, but its joint draws fall off the thin ridges on which the exact posterior
  concentrates. Marginal coverage cannot detect this; the log-likelihood of the draws can.

![Network draws against NUTS on SPX and against the truth on simulations](prior-fix-figures/network-resolution.png)

### What follows

1. **Identify the jumps with more information**: several days, VIX options or very short maturities, or a prior on the
   jump size taken from history. A tighter or orthogonal discrepancy alone does not separate the two mechanisms.
2. **Use the network as a starting point, not as the posterior**: short NUTS runs from its draws converge quickly, as
   the morning's chain 1 did. Training rounds near the observation are the alternative.
3. **Check joint calibration, not only marginal coverage**: the log-likelihood of the draws on low-noise simulations,
   or a classifier two-sample test against reference draws.

## Files

- `nuts-starts-market.json`, `nuts-starts-market-cap25.json`: starting points of the NUTS chains.
- `runs/twofactor-informative/`: training, evaluation, draws (network draws thinned to every second of 4,000) and the resolution check of the network.
- `network-resolution.json`: SPX log-likelihoods of all stored network and NUTS draws, for both priors, and the
  resolution gaps behind the figure.
- `prior-fix-figures/` and `twofactor-figures/`: the figures above.
- The NUTS references are in `../misspecification-nuts/references/twofactor-informative-market/` and
  `twofactor-cap25-market/`; the maximum-likelihood fits are in `../misspecification-kernels/kernels-market.json`.

## Reproduce

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment:

```bash
E=evidence/pilot-results/2026-12-13/misspecification-prior-fix
python scripts/misspecification_nuts.py reference --model twofactor-informative --case market \
    --start $E/nuts-starts-market.json --tune 1000 --draws 1500 --init adapt_full
python scripts/misspecification_nuts.py reference --model twofactor-cap25 --case market \
    --start $E/nuts-starts-market-cap25.json --tune 1000 --draws 1500 --init adapt_full
python scripts/misspecification_kernels.py fit --models heston twofactor --kernels se --a-max 50 --c-range 0.25 3
python scripts/misspecification_kernels.py fit --models twofactor --kernels se --a-max 25 --c-range 0.25 3
python scripts/misspecification_twofactor.py train --prior informative --tag=-informative --epochs 120 --evidence $E
python scripts/misspecification_twofactor.py evaluate --prior informative --tag=-informative --evidence $E --test-rows 300 --test-draws 200
python scripts/misspecification_twofactor.py compare --prior informative --tag=-informative --evidence $E
python scripts/misspecification_twofactor.py resolution --prior informative --tag=-informative --evidence $E
python scripts/misspecification_twofactor.py figures --prior informative --tag=-informative --evidence $E
python scripts/misspecification_twofactor.py prior-figure
python scripts/misspecification_twofactor.py resolution-figure
```
