# Amortized calibration of the expanded model (13 December 2026)

## Question

On 1 December, two-factor Heston with Kou jumps was the best candidate on the SPX surface. Its least-squares misfit was
3.6 half-spreads, with a lag-1 residual correlation of 0.22, and a residual discrepancy of about 31 basis points
remained. This record asks whether a neural posterior for that model, with a small discrepancy term, calibrates the SPX
quotes reliably.

## Model and prior

The model has 18 parameters, all sampled from uniform priors on a box (`TWOFACTOR_BOX` in
`scripts/misspecification_nuts.py`).

- **Two Heston variance factors.** The scale parameters (initial variances, long-run variances, `kappa_1`, the
  vols-of-vol) are sampled on the log scale. The second factor reverts more slowly: `kappa_2 = r * kappa_1` with `r` in
  (0.01, 1). This ordering removes the label switching between the factors.
- **Kou jumps.** The intensity (0.01 to 10 a year) and the mean jump sizes (up 0.2% to 10%, down 0.5% to 25%) are on the
  log scale. The up probability is uniform.
- **Noise and discrepancy.** These are as in D2, but the amplitude cap is 300 basis points instead of 1000:
  `y = P(theta) + delta + c b eps`, with `delta` a Gaussian process in implied-volatility units (squared-exponential
  kernel).

A first prior, uniform on the variance levels themselves, put SPX at the 2nd percentile of the prior predictive: the
median prior surface had a volatility of 35%. On the log scale, SPX sits between the 14th and 85th percentiles across
the 63 quotes, with a median of 44%. That first bank was discarded before training.

## Method

1. `bank`: 300,000 training, 10,000 validation and 2,000 test surfaces from the JAX pricer. No surface was
   non-finite, and none was below its intrinsic value by more than 0.1 half-spreads.
2. `train`: BayesFlow FlowMatching with an MLP of 3 x 256 units, for 120 epochs. Clean surfaces are simulated once;
   `c`, `eps` and `delta` are drawn afresh in every batch. The network infers `logit((x - lo)/(hi - lo))` for every
   coordinate, so all draws lie inside the prior box. The best validation loss was at epoch 115. Training took 85
   minutes on two CPU cores shared with other jobs.
3. `evaluate`: interval coverage on 500 held-out simulations (200 draws each), 4,000 posterior draws for each panel
   case, and the residuals of the posterior-mean model prices.
4. NUTS reference on the SPX quotes: PyMC NUTS with JAX gradients and the same prior, likelihood and pricer
   (`scripts/misspecification_nuts.py reference --model twofactor`). It runs 4 chains with dense mass-matrix
   adaptation. Two chains start from network draws, and two from the joint maximum-likelihood fit of the kernel study.

## Results

The network is well calibrated on held-out simulations but fails on the SPX quotes. The exact posterior there puts the
discrepancy near its cap, so the model part alone no longer fits the surface.

**Held-out simulations.** Across the 18 parameters, 90% intervals cover 88% to 93% of the true values. The largest
coverage error at any level is 0.07, and the median over parameters is 0.04. The noise multiplier `c` is learned well:
its posterior standard deviation is 0.19 of the prior's. `kappa_1` and `a` come next (0.51 and 0.55). The factor ratio,
`p_up`, `l` and `omega` are hardly learned (0.97 to 1.00).

![Held-out calibration](twofactor-figures/holdout-calibration.png)

**NUTS reference on SPX.** The four chains took 41 minutes and did not mix (R-hat 1.54, 23 divergences).

- **Chains 1 to 3 agree with each other.** Their R-hat is 1.011, but the ESS is 211 bulk and 160 tail, below the gates.
  Chain 1 started from a network draw; chains 2 and 3 started from the maximum-likelihood fit.
- **Chain 0 stayed in a minor mode.** It started from the other network draw. In that mode the median log-likelihood is
  -49.5, against -42 in the main mode, and the two factors are configured differently.
- **The comparison uses chains 1 to 3.** In that main mode, the discrepancy amplitude `a` is 238 basis points (90%
  interval 165 to 292, against a cap of 300). Its shared component dominates (`omega` = 0.995). The noise multiplier is
  0.95. The jumps are frequent and small (7.7 a year, mean downward size 1%), as in the least-squares fit.

**The network against NUTS.**

- **The network's draws are implausible under the model.** On SPX their median log-likelihood is about -3,000 (5th to
  95th percentile: -15,700 to -390). The NUTS draws have -44 (-54 to -38). These values use all 2,000 stored network
  draws (`../misspecification-prior-fix/network-resolution.json`); the first version of this record used 300 of the
  original 4,000 draws and gave a median of -2,500.
- **The network sits in another region.** It puts `a` at 33 bp, `c` at 0.36 and the jumps at 0.17 a year with a mean
  downward size of 19%. Its medians lie up to 68 NUTS standard deviations away (for `omega`, which NUTS pins near 1),
  and its intervals are up to 70 times as wide.
- **The failure is a resolution problem, not an out-of-distribution one.** After whitening, the SPX vector is typical
  of the training data: its squared norm is at the 19th percentile of 10,000 simulated surfaces. The network fails
  in the same way on simulated data with little noise (`resolution.json`, 15 test simulations per group). The table
  gives the median log-likelihood of the network's draws minus that of the true parameters. For an exact posterior this
  gap is near 0: in a Gaussian check with 18 parameters, 90% of data sets fall between -4 and +6
  (`exact_gap_band` in the script).

  | test simulations | median gap | range |
  |---|---|---|
  | `c < 1.2` | -3,178 | -24,625 to -60 |
  | `1.2 <= c < 4` | -133 | -3,446 to -18 |
  | `c >= 8` | -34 | -899 to -7 |

  Coverage averaged over the prior hides this, because most simulated surfaces are noisy and their posteriors wide.
  SPX has `c` near 1.

![SPX posterior](twofactor-figures/spx-posterior.png)

**The model part of the fit.** The network's posterior-mean model prices miss the quotes by 7.3 half-spreads RMS (lag-1
0.08, mean over maturities of the correlation at adjacent strikes). Under the exact posterior, the model prices alone miss by 54 half-spreads, because the discrepancy carries the
surface. This is the confounding found by maximum likelihood in `../misspecification-kernels/`, now in the exact
posterior. With an amplitude prior that allows a few hundred basis points, the two-factor model plus a discrepancy does
not describe SPX with a small correction.

![SPX residuals of the posterior-mean model prices](twofactor-figures/spx-residuals.png)

## What follows

1. **The discrepancy needs an informative prior on its amplitude**, for example a half-normal with a scale of 30 basis
   points, or a constraint that keeps it orthogonal to what the model can explain. The plan of 1 December called for an
   amplitude "of tens of basis points"; this run allowed up to 300.
2. **The network needs to resolve informative data.** Options are a noise prior closer to SPX (`c` in [0.5, 3] instead
   of [0.25, 30]), training rounds focused near the observation (sequential neural posterior estimation), or using the
   network only as a proposal for MCMC.
3. **The two-factor posterior has at least two modes.** A reference that passes the gates needs more chains and longer
   runs, or tempering.

## Files

- `bank.json`: the simulation record. The bank itself is outside git.
- `runs/twofactor/`: `training.json`, `history.json`, `evaluation-best.json` (coverage, SPX posterior quantiles,
  residuals, comparison with NUTS), `draws-best.npz` (network draws for the panel cases, every second one of 4,000, and the NUTS draws of chains 1 to 3) and
  `resolution.json` (network draws against the truth on simulations with little and much noise).
- `nuts-starts-market.json`: the starting points of the NUTS chains.
- `twofactor-figures/`: the figures above.
- The NUTS reference is in `../misspecification-nuts/references/twofactor-market/`.

## Reproduce

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment:

```bash
python scripts/misspecification_twofactor.py bank
python scripts/misspecification_twofactor.py train --epochs 120
python scripts/misspecification_twofactor.py evaluate --test-rows 500 --test-draws 200
python scripts/misspecification_twofactor.py starts
python scripts/misspecification_nuts.py reference --model twofactor --case market \
    --start evidence/pilot-results/2026-12-13/misspecification-twofactor/nuts-starts-market.json \
    --tune 1000 --draws 1000 --init adapt_full
python scripts/misspecification_twofactor.py compare --exclude-chains 0   # adds the NUTS comparison to the evaluation
python scripts/misspecification_twofactor.py resolution
python scripts/misspecification_twofactor.py figures
```
