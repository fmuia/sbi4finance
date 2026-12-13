# Model expansion, 30 November 2026: run record

This record is the model-expansion step of [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md). The [ablation](../../2026-11-29/misspecification-ablation/README.md) found that the best Heston surface misses the 63 SPX quotes by one smile-shaped curve shared by all maturities, and the [discrepancy record](../../2026-11-29/misspecification-discrepancy/README.md) modelled that curve with a Gaussian process. This step asks whether a richer pricing model removes the curve, and with it the need for the discrepancy term. All code is in [`scripts/misspecification_expansion.py`](../../../../scripts/misspecification_expansion.py). The fits ran on two CPUs. Nothing here is an acceptance claim.

## Models and fits

- **Rough Heston** (El Euch and Rosenbaum, 2019) nests Heston at Hurst exponent $H = 1/2$. Its characteristic function solves a fractional Riccati equation, here with the product-trapezoidal Adams rule and 400 time steps; prices come from the Lewis formula with Gauss–Legendre panels up to $u = 80/\sqrt{T}$. The scheme is the Fourier benchmark of the 2609.31570 reproduction, adapted to forwards and discount factors.
- **Heston with Kou jumps** adds double-exponential jumps in the log price: an intensity $\lambda$, a probability $p$ that a jump is upward, and rates $\eta_+$ and $\eta_-$, the inverse mean sizes of upward and downward log-jumps. Prices come from the tutorial's control-variate Fourier pricer with 4,096 nodes and cutoff 800, as in the [known-truth benchmark](../misspecification-benchmark/README.md).
- **Fits.** Weighted least squares with weights $1/b$, from two to five starts per model, inside the bounds recorded in [`fits.json`](fits.json). The first jump fit stopped at the lower bound of $\eta_-$ (1.5); with the bound at 0.5 the optimum is interior.
- **Structure left in the residual.** With the model parameters held at the fit, the residual is scored under i.i.d. noise $c\,b\,\varepsilon$ and under the GP discrepancy of the discrepancy record, each at its maximum over the noise parameters. The gap between the two log-likelihoods measures the structure that remains.

**Pricer checks** ([`validation.json`](validation.json)). At $H = 1/2$ the rough pricer matches the notebook's Heston pricer within 0.015 half-spreads; with the cutoff at $40/\sqrt{T}$ the error is 1.03, so the cutoff matters. At $H = 0.1$, 400 steps differ from 800 steps by at most 0.051 half-spreads (200 steps: 0.20; 100 steps: 0.64).

## Summary

1. **Jumps explain most of the SPX misfit; rough volatility does not.** The RMS misfit is 13.37 half-spreads for Heston, 12.50 for rough Heston and 5.62 for Heston with jumps. Under i.i.d. noise this is a log-likelihood gain of 4.2 for one extra parameter and of 54.6 for four.
2. **Rough volatility leaves the shared curve in place.** The fit picks $H = 0.32$. The lag-1 residual correlation stays at 0.51, and the residual's GP fit still puts 95% of the discrepancy in the shape shared by all maturities.
3. **Jumps remove the shared curve.** The jump fit has rare, large downward jumps (0.029 a year, mean log size 0.85) and small upward ones (0.083 a year, mean log size 0.047). After it, the residual's GP fit has amplitude 27 basis points instead of 117, and only 4% of it is shared across maturities. The remaining noise multiplier is 1.35, the size of quote noise. Some structure remains: the lag-1 correlation is 0.43.
4. **The fits do not invent structure.** On the synthetic market-like control, which is Heston data, rough Heston returns $H = 0.499$, the jump fit degenerates to tiny jumps at the bound of $\eta_+$, the RMS misfit stays at 0.83 to 0.85, and the GP gains are below 1.
5. **The generic discrepancy still fits SPX better than jumps alone.** Heston with the GP discrepancy gains 80.1 in log-likelihood over Heston with i.i.d. noise, with three extra parameters; Heston with jumps gains 54.6 with four. The fitted jump rates are risk-neutral: the short-dated SPX puts price a small chance of a crash, which a diffusion cannot produce.

## Results

### 1. Residuals by model

The SPX residual of each fit in basis points of implied volatility, against standardized log-moneyness, one line per maturity. Heston and rough Heston leave the same curve at every maturity: about +200 to +380 basis points in the put wing, a dip below the money and a bump just above it. With jumps the residual stays within about ±50 basis points, except at the shortest maturity.

![Residuals by model](expansion-figures/spx-residuals-by-model.png)

### 2. Misfit and structure

Left: the RMS misfit of each model on SPX and on the control. Right: the log-likelihood gain of the GP discrepancy over i.i.d. noise on the residual, with the fitted amplitude $a$ and shared share $\omega$.

![Summary](expansion-figures/expansion-summary.png)

| Case | Model | RMS misfit (half-spreads) | Lag-1 | Energy in the 26 noise directions | Max log-likelihood, i.i.d. noise | Residual GP gain | Residual GP $a$ (bp), $\omega$, $c$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPX | Heston | 13.37 | 0.55 | 1.5% | −166.85 | 42.2 | 117, 0.88, 2.73 |
| SPX | rough Heston | 12.50 | 0.51 | 1.8% | −162.62 | 52.6 | 149, 0.95, 2.23 |
| SPX | Heston + jumps | 5.62 | 0.43 | 7.1% | −112.26 | 29.5 | 27, 0.04, 1.35 |
| control | Heston | 0.85 | −0.02 | 40.8% | 6.85 | 0.9 | — |
| control | rough Heston | 0.85 | −0.02 | 41.1% | 6.94 | 0.8 | — |
| control | Heston + jumps | 0.83 | −0.04 | 42.9% | 8.32 | 0.4 | — |

The fitted parameters, the residuals and every start are in [`fits.json`](fits.json).

## Limitations

- There is one market observation, and the fits are point estimates without posteriors. The jump parameters are weakly identified: the first fit ran into a bound, and the control fit sits on another.
- `fits.json` also records joint maximum-likelihood fits of each model with the GP discrepancy. For Heston the joint fit reproduces the discrepancy record's gain (80.1 against 78.8). For rough Heston (−65.8) and for jumps (−71.0) the Powell search stopped at its budget of 4,000 evaluations, and the jump fit drove $c$ to 0.012. These two numbers are lower bounds on the joint maxima, not results.
- The plan named rough Bergomi. It was fitted by simulation on 1 December; see the update below.

## Reproduction

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment, and the ablation payload (its least-squares cache and noise directions) at `<ablation payload>`:

```sh
S="pixi run --locked -e core-reference python scripts/misspecification_expansion.py"
E=evidence/pilot-results/2026-11-30/misspecification-expansion
$S validate --evidence $E --ablation-payload <ablation payload>
$S fit --evidence $E --ablation-payload <ablation payload>       # about 25 minutes on two CPUs
$S figures --evidence $E
```

## Update, 1 December 2026: rough Bergomi, a second variance factor and held-out maturities

Three further candidates were fitted the same way, and the cheap ones were compared out of sample.

- **Rough Bergomi** (Bayer, Friz and Gatheral, 2016): $v_t = \xi_0(t) \exp(\eta Y_t - \eta^2 \operatorname{Var} Y_t / 2)$ with $Y$ a Volterra process of Hurst exponent $H$, correlation $\rho$ with the price, and a forward-variance curve $\xi_0$ that is either flat or piecewise constant between the seven maturities. Also with Kou jumps. The pricer is in [`scripts/misspecification_rbergomi.py`](../../../../scripts/misspecification_rbergomi.py): the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017) on 200 steps per maturity, conditional Monte Carlo given the variance driver (Romano and Touzi, 1997), the timer-option control variate of McCrickerd and Pakkanen (2018), and scrambled Sobol points with a principal-component path construction (16,384 points and their antithetic pairs). With jumps, the path average of the conditional characteristic function is inverted with the Lewis formula. Fits use fixed random numbers. **The diagnostics below come from an independent check pricing** with other random numbers, 400 steps and twice the paths.
- **Two-factor Heston with Kou jumps** (Christoffersen, Heston and Jacobs, 2009): two independent Heston variance factors, so the characteristic function is the product of two of the tutorial's Heston functions and one jump factor. With an empty second factor it reproduces the tutorial's one-factor pricer within 0.004 half-spreads.
- **Leave one maturity out**: Heston, Heston with jumps and the two-factor model were refitted to six maturities and priced on the seventh, for each of the seven maturities ([`holdout.json`](holdout.json)). Rough Bergomi was left out at first because each of its fits takes 5 to 15 minutes; it was added on 13 December (below).

**Rough Bergomi pricer checks** ([`rbergomi-validation.json`](rbergomi-validation.json)). The variance of the simulated $Y_T$ is within 0.9% of $T^{2H}$ at every maturity for $H$ from 0.05 to 0.5. With $\eta = 0$ the pricer reproduces Black–Scholes to $3 \times 10^{-9}$ half-spreads, and the two pricing routes agree within 0.021 half-spreads on the same paths. At $H = 0.1$, $\eta = 1.9$ and $\rho = -0.9$ the standard error of the fitting pricer is 0.31 half-spreads at the median and 1.26 at most. Prices with 100 or 400 steps differ from 200 steps by up to 4.3 and 3.3 half-spreads on single quotes, more than the random error explains, so discretization adds errors of a few half-spreads on single quotes. The jump factor agrees with the tutorial pricer within 0.14 half-spreads on puts and with a numerical-integration reference within 0.01 on calls. The fitted residuals therefore carry an error of about half a half-spread at the median and a few half-spreads on single quotes: the fit and check pricings of the same parameters differ by 0.4 to 1.6 half-spreads at the median.

### Results

| Model | Parameters | RMS misfit (half-spreads) | Lag-1 | Energy in the noise directions | Residual GP gain ($a$, $\omega$, $c$) | Control RMS |
| --- | --- | --- | --- | --- | --- | --- |
| Heston | 5 | 13.37 | 0.55 | 1.5% | 42.2 (117 bp, 0.88, 2.73) | 0.85 |
| rough Heston | 6 | 12.50 | 0.51 | 1.8% | 52.6 (149 bp, 0.95, 2.23) | 0.85 |
| rough Bergomi, flat $\xi_0$ | 4 | 27.85 | 0.54 | 0.6% | 101.4 (206 bp, 0.43, 0.82) | — |
| rough Bergomi, $\xi_0$ curve | 10 | 9.84 | 0.60 | 2.6% | 36.5 (123 bp, 0.35, 0.97) | 11.79 |
| Heston + jumps | 9 | 5.62 | 0.43 | 7.1% | 29.5 (27 bp, 0.04, 1.35) | 0.83 |
| two-factor Heston + jumps | 14 | 3.60 | 0.22 | 24.4% | 13.0 (31 bp, 0.37, 0.89) | 0.79 |
| rough Bergomi + jumps | 14 | 3.77 | 0.36 | 5.1% | 12.6 (28 bp, 0.00, 1.56) | — |

Simulated holdouts under i.i.d. noise have lag-1 correlations of at most 0.27 and 28% to 79% of their energy in the noise directions.

1. **Rough Bergomi alone does not remove the misfit.** With a forward-variance curve it reaches 9.8 half-spreads ($H = 0.13$, $\eta = 2.4$, $\rho = -0.78$); with a flat curve, 27.9 with $\rho$ at its bound. Its residual keeps the smile shape at the short maturities: both wings are priced too low. It also misses the Heston control by 11.8, so it is an alternative to Heston rather than an expansion of it.
2. **Jumps are the ingredient that matters.** Each model with jumps beats each model without them. Adding a second variance factor or rough volatility to the jump model lowers the misfit further, from 5.6 to 3.6 and 3.8 half-spreads; the difference between those two is within the rough Bergomi pricing error.
3. **The two-factor model with jumps leaves the least structure.** Its lag-1 correlation (0.22) is in the range of i.i.d. noise, and 24% of its residual energy lies in the noise directions. The residual GP fit splits the rest into a 31 bp discrepancy, mostly specific to each maturity, and quote noise with $c = 0.89$. Its parameters are weakly identified: three starts end at different parameters with RMS 3.60 to 3.67, one with frequent small downward jumps and one with rare crashes.
4. **The ranking holds out of sample, but the errors double.** Pooled over the seven held-out maturities the RMS error is 16.9 half-spreads for Heston, 10.2 for Heston with jumps and 7.6 for the two-factor model. The errors are largest when the shortest (15.4 to 22.2) or the longest maturity (8.0 to 23.2) is held out, where the fit must extrapolate. Interior maturities are priced within 1.1 to 6.0 half-spreads by the two-factor model.

![Residuals by model](expansion-figures/spx-residuals-rbergomi.png)

![Misfit and structure for all models](expansion-figures/expansion-summary-all.png)

![Held-out maturities](expansion-figures/holdout-by-maturity.png)

Reproduction, from `lab/` as above:

```sh
R="pixi run --locked -e core-reference python scripts/misspecification_rbergomi.py"
$R validate --evidence $E
$R fit --evidence $E --cases market --models rbergomi-flat rbergomi --starts 3                     # about 15 minutes
$R fit --evidence $E --cases market --models rbergomi-jumps --starts 1 --max-nfev 80               # about 16 minutes
$R fit --evidence $E --cases synthetic-market-like --models rbergomi --starts 1 --output rbergomi-fits-control.json
$S fit --evidence $E --models svj2
$S holdout --evidence $E                                                                          # about 6 minutes
$S figures --evidence $E && $R figures --evidence $E
```

## Update, 13 December 2026: rough Bergomi with jumps on held-out maturities

Rough Bergomi with jumps was refitted to six maturities and priced on the seventh, for each maturity
([`rbergomi-holdout.json`](rbergomi-holdout.json)). Two choices differ from the other models' holdout.

- **The held-out segment of the forward-variance curve is tied to its neighbour.** Without the seventh maturity, the
  level of its own segment is constrained only through its sum with the next segment. It is set equal to the next level
  (the previous level for the longest maturity). Without this tie, the first fold missed the shortest maturity by 55
  half-spreads.
- **Cheaper fits.** Each fold starts from the full-data fit and stops after 20 least-squares iterations, with half the
  paths of the full fit (8,192 Sobol points and their antithetic pairs), so its Monte Carlo error is about 1.4 times
  that of the full fit. The folds took 4 to 13 minutes each.

| Held-out maturity | 0.019 | 0.038 | 0.082 | 0.164 | 0.222 | 0.471 | 0.890 | pooled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Heston | 22.2 | 10.9 | 15.1 | 11.2 | 19.6 | 10.9 | 23.2 | 16.9 |
| Heston + jumps | 18.3 | 6.4 | 5.9 | 4.1 | 8.6 | 2.4 | 14.6 | 10.2 |
| two-factor Heston + jumps | 15.4 | 5.9 | 4.3 | 1.1 | 6.0 | 3.8 | 8.0 | 7.6 |
| rough Bergomi + jumps | 10.7 | 2.3 | 4.4 | 3.5 | 8.1 | 7.5 | 17.4 | 9.1 |

RMS error of the held-out quotes, in half-spreads.

1. **Rough Bergomi with jumps extrapolates best to short maturities.** It misses the shortest maturity by 10.7
   half-spreads, against 15.4 for the two-factor model, and the second shortest by 2.3 against 5.9.
2. **It extrapolates worst of the jump models to the longest maturity.** There it misses by 17.4, against 8.0 for the
   two-factor model.
3. **Pooled, the two-factor model stays ahead.** The pooled error is 7.6 for the two-factor model and 9.1 for rough
   Bergomi with jumps, with the same number of parameters. On the interior maturities, neither model is better at every
   maturity.

The figure [`expansion-figures/holdout-by-maturity.png`](expansion-figures/holdout-by-maturity.png) above now includes
rough Bergomi with jumps.

```sh
$R holdout --evidence $E --model rbergomi-jumps        # about 50 minutes; --paths 8192 and --max-nfev 20 are the defaults
$S figures --evidence $E
```

## Contents

| Path | Content |
| --- | --- |
| `validation.json` | Rough Heston pricer against the notebook's Heston pricer at $H = 1/2$, and step convergence at $H = 0.1$ |
| `fits.json` | Bounds, starts, fitted parameters, residuals, diagnostics and likelihoods for Heston, rough Heston, Heston with jumps and the two-factor model with jumps |
| `rbergomi-validation.json` | Checks of the rough Bergomi pricer |
| `rbergomi-fits.json`, `rbergomi-fits-control.json` | Rough Bergomi fits on SPX and on the control, with the check pricing's residuals and standard errors |
| `holdout.json` | Leave-one-maturity-out fits and held-out residuals |
| `rbergomi-holdout.json` | The same for rough Bergomi with jumps (13 December) |
| `expansion-figures/` | The figures on this page |
