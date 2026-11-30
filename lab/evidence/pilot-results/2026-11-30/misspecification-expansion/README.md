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
- The plan named rough Bergomi. Rough Heston was fitted instead, because its semi-closed form makes least squares cheap; a rough Bergomi fit by simulation remains open.

## Reproduction

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment, and the ablation payload (its least-squares cache and noise directions) at `<ablation payload>`:

```sh
S="pixi run --locked -e core-reference python scripts/misspecification_expansion.py"
E=evidence/pilot-results/2026-11-30/misspecification-expansion
$S validate --evidence $E --ablation-payload <ablation payload>
$S fit --evidence $E --ablation-payload <ablation payload>       # about 25 minutes on two CPUs
$S figures --evidence $E
```

## Contents

| Path | Content |
| --- | --- |
| `validation.json` | Rough Heston pricer against the notebook's Heston pricer at $H = 1/2$, and step convergence at $H = 0.1$ |
| `fits.json` | Bounds, starts, fitted parameters, residuals, diagnostics and likelihoods for each case and model |
| `expansion-figures/` | The two figures on this page |
