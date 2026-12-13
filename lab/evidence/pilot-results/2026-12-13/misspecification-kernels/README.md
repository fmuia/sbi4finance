# Discrepancy kernels on the SPX surface (13 December 2026)

## Question

The discrepancy models D1 and D2 describe the model error with a Gaussian process in standardized moneyness
`z = log(K/F)/sqrt(T)`, with a squared-exponential (SE) kernel. This record asks two questions.

1. Does a heavier-tailed or rougher kernel describe the SPX residuals better?
2. Does the choice of kernel change how much of the surface the model itself has to explain?

## Method

The discrepancy is `delta = a * s * g`, where `s` is the Black vega per basis point of each quote. Its covariance is
`a^2 (s s^T) * K`, with `K = k(|z_i - z_j|) * (omega + (1 - omega) * 1[same maturity])`. Five choices of `k` are compared:

| kernel | k(r) |
|---|---|
| squared exponential (SE) | exp(-r^2 / (2 l^2)) |
| rational quadratic (RQ) | (1 + r^2 / (2 alpha l^2))^(-alpha), alpha estimated |
| Matern 5/2 | (1 + sqrt(5) r/l + 5 r^2/(3 l^2)) exp(-sqrt(5) r/l) |
| Matern 3/2 | (1 + sqrt(3) r/l) exp(-sqrt(3) r/l) |
| exponential (Matern 1/2) | exp(-r/l) |

Each kernel is combined with two mean models:

- Heston (5 parameters, the tutorial's prior box);
- two-factor Heston with Kou jumps (14 parameters, in the coordinates of the two-factor network,
  `../misspecification-twofactor/`).

For each pair, `scripts/misspecification_kernels.py fit` computes three criteria.

1. The joint maximum likelihood over the model parameters, the noise multiplier `c` and the discrepancy parameters
   `(a, l, omega[, alpha])`, with AIC and BIC. The search is L-BFGS-B with JAX gradients from five starts. The bounds
   are wider than the network priors: `a` in [1, 1000] bp and `l` in [0.02, 5].
2. The leave-one-quote-out log predictive density at that optimum (Rasmussen and Williams, 2006, section 5.4.2). This
   measures interpolation within a maturity.
3. Leave one maturity out. Everything is refitted without the maturity. Its nine quotes are then predicted from the
   model prices plus the Gaussian-process conditional mean, with the conditional covariance. The record keeps the
   summed log density and the RMS error in half-spreads.

The record also reports the RMS error of the model part alone at the joint optimum, without the discrepancy.

## Results

![Criteria relative to the squared exponential](kernel-figures/kernel-comparison-market.png)

| mean model | kernel | max log-lik | AIC | BIC | leave-one-quote-out | leave-one-maturity-out | held-out RMS (hs) | model part alone, RMS (hs) | a (bp) | l | omega |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Heston | SE | -86.9 | 191.8 | 211.1 | -49.3 | -152.8 | 8.6 | 42.0 | 272 | 0.27 | 0.987 |
| Heston | RQ | -79.6 | 179.2 | 200.6 | -6.1 | -131.3 | 10.9 | 100.5 | 387 | 0.52 | 0.971 |
| Heston | Matern 5/2 | -78.0 | 174.1 | 193.3 | -3.3 | -109.7 | 23.0 | 99.8 | 379 | 0.53 | 0.976 |
| Heston | Matern 3/2 | -76.8 | 171.5 | 190.8 | -2.7 | -101.5 | 12.7 | 91.3 | 333 | 0.84 | 0.964 |
| Heston | exponential | -93.5 | 205.1 | 224.4 | -49.3 | -107.6 | 7.0 | 61.8 | 218 | 3.98 | 0.933 |
| two-factor + jumps | SE | -31.4 | 98.8 | 137.3 | -3.4 | -200.2 | 8.9 | 57.3 | 337 | 0.64 | 0.999 |
| two-factor + jumps | RQ | -25.1 | 88.2 | 128.9 | 5.0 | -192.1 | 9.5 | 60.1 | 593 | 2.17 | 0.999 |
| two-factor + jumps | Matern 5/2 | -25.3 | 86.5 | 125.1 | 4.2 | -185.8 | 9.2 | 59.4 | 547 | 1.83 | 0.999 |
| two-factor + jumps | Matern 3/2 | -23.8 | 83.5 | 122.1 | 7.8 | -181.6 | 9.7 | 57.8 | 512 | 3.58 | 0.998 |
| two-factor + jumps | exponential | -36.3 | 108.5 | 147.1 | 6.2 | -378.9 | 7.9 | 55.0 | 169 | 5.00 | 0.993 |

"hs" is half-spreads. The fitted RQ exponent is 0.19 for Heston. In the two-factor fits, `theta_2` and the jump
intensity sit at a bound of the box; in the exponential-kernel fits, `c` (and for the two-factor model `l`) also sit at
a bound.

![Held-out maturities](kernel-figures/heldout-maturities-market.png)

## Findings

1. Matern 3/2 is the best kernel on all three log-density criteria, for both mean models. The squared exponential is
   dominated: the SPX residual is rougher in `z` than the squared exponential allows.
2. The two-factor model raises the maximum log-likelihood by 53 to 57 units under every kernel. By likelihood, Matern
   3/2 is first and the exponential kernel last for both mean models.
3. With every kernel, the held-out errors concentrate at the shortest maturity (T = 0.019) and the longest maturity
   (T = 0.89). For the two-factor model, the summed held-out log density is worse than for Heston. The difference comes
   from the shortest maturity: the two-factor prediction there has a similar RMS error but a much lower log density, so
   its predictive distribution is too narrow. A likely reason is that omega is close to 1, so the component shared
   across maturities dominates the prediction.
4. The discrepancy and the model are confounded. At the joint optimum the amplitude `a` is 170 to 600 basis points of
   implied volatility. The model part alone then misses the quotes by 42 to 100 half-spreads (Heston) and by 55 to 60
   half-spreads (two-factor model). Least squares without a discrepancy gives 13.4 and 3.6. The Gaussian process absorbs
   structure that the model could explain, and the model parameters lose their meaning. This is the identifiability
   problem of Kennedy-O'Hagan calibration (Brynjarsdottir and O'Hagan, 2014).
5. A better kernel therefore does not solve the misspecification problem by itself. To keep the discrepancy a small
   correction, its amplitude needs an informative prior, or the discrepancy needs a constraint that keeps it orthogonal
   to the directions the model can explain (Plumlee, 2017).

## Update, 13 December afternoon: the same fits with an informative prior

The squared-exponential fits were repeated with the amplitude capped at 50 bp and the noise multiplier at 3 (the
informative prior of `../misspecification-prior-fix/`). An earlier attempt at capped fits had stalled; the cause was a
bug in the construction of the starting points, now fixed.

| mean model | prior | max log-lik | a (bp) | c | omega | model part alone, RMS (hs) | held out, model alone (hs) | held out, model + GP (hs) | leave-one-maturity-out density |
|---|---|---|---|---|---|---|---|---|---|
| Heston | wide | -86.9 | 272 | 1.22 | 0.99 | 42.0 | 45.6 | 8.6 | -152.8 |
| Heston | informative | -133.9 | 50 (cap) | 2.63 | 0.71 | 21.1 | 22.2 | 12.9 | -164.0 |
| two-factor + jumps | wide | -31.4 | 337 | 0.80 | 1.00 | 57.3 | 54.1 | 8.9 | -200.2 |
| two-factor + jumps | informative | -61.2 | 26 | 0.39 | 0.14 | 4.1 | 7.2 | 7.2 | -309.7 |

1. **With the cap, the two-factor model keeps its meaning.** The amplitude settles at 26 bp, inside the cap, and the
   model part alone misses the quotes by 4.1 half-spreads (least squares: 3.6). On held-out maturities the model alone
   misses by 7.2 half-spreads pooled, close to the 7.6 of least squares.
2. **Heston cannot live with the cap.** The amplitude sits at the cap and `c` near its upper bound of 3: the misfit
   shows up as parameters pressing against the informative bounds, which is itself a usable alarm.
3. **The capped two-factor prediction is too confident at the shortest maturity.** Its held-out RMS there is 15.4
   half-spreads, as for least squares, but with `c` = 0.39 and a small amplitude the predictive distribution is narrow,
   so the log density of that fold is -208. The discrepancy is mostly maturity-specific (`omega` = 0.14), so it carries
   little information from one maturity to another.

## Files

- `kernels-market.json`: every fit, with the optimum, the criteria and the seven leave-one-maturity-out folds.
- `kernel-figures/`: the two figures above.

## Reproduce

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment:

```bash
python scripts/misspecification_kernels.py fit --models heston twofactor
python scripts/misspecification_kernels.py figures
```

The likelihoods use the JAX pricers of `scripts/misspecification_nuts.py`, which match the notebook pricer to within
4e-6 half-spreads in the posterior region (`../misspecification-nuts/validation.json`).

## References

- Brynjarsdottir, J. and O'Hagan, A. (2014). Learning about physical parameters: the importance of model discrepancy.
  Inverse Problems 30, 114007.
- Kennedy, M. C. and O'Hagan, A. (2001). Bayesian calibration of computer models. JRSS B 63, 425-464.
- Plumlee, M. (2017). Bayesian calibration with orthogonal discrepancy. JASA 112, 1143-1155.
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press.
