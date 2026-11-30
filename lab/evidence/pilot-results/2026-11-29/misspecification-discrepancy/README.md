# Structured discrepancy for the SPX quotes, 29 November 2026: run record

This record is step 3 of [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md). The [ablation](../misspecification-ablation/README.md) showed that the Heston misfit to the SPX quotes is structured, so i.i.d. quote noise of any size cannot reproduce it. This step adds a structured discrepancy term to the simulator, keeps an exact PyMC reference, and tests whether the SPX quotes then lie on the simulator's support and whether the network agrees with PyMC. All code is in [`scripts/misspecification_discrepancy.py`](../../../../scripts/misspecification_discrepancy.py); it reuses the ablation's bank of 64,000 clean surfaces. The runs are at reduced scale on two CPUs. Nothing here is an acceptance claim.

## Model

The quotes are $y = P(\theta) + \delta + \varepsilon$, with $\varepsilon_i \sim \mathcal{N}(0, c^2 b_i^2)$ and $\delta = a\, s \odot g$. Here $s_i$ is the Black vega of quote $i$ per basis point of volatility, at the SPX implied volatility, so $a$ is measured in basis points of implied volatility. The shape $g$ is a Gaussian process over standardized log-moneyness $z = \log(K/F)/\sqrt{T}$:

$$k(i,j) = \exp\!\left(-\frac{(z_i - z_j)^2}{2\ell^2}\right)\left(\omega + (1-\omega)\,\mathbb{1}[T_i = T_j]\right).$$

$\omega$ is the share of the discrepancy that has the same shape at every maturity. The likelihood stays Gaussian, $y \sim \mathcal{N}\big(P(\theta),\, c^2\,\mathrm{diag}(b^2) + a^2 (s s^\top) \odot K\big)$, so PyMC gives an exact reference. The priors are the notebook's Heston bounds, $\log c \sim \mathcal{U}[\log 0.25, \log 30]$, $\log a \sim \mathcal{U}[\log 10, \log 1000]$, $\log \ell \sim \mathcal{U}[\log 0.1, \log 2]$ and $\omega \sim \mathcal{U}[0,1]$. The half-spreads $b$ and vegas $s$ are fixed design constants ([`design.json`](design.json)). A half-spread is 6.4 basis points of volatility at the median (2.5 to 28).

The units were chosen by maximum likelihood on the SPX quotes ([`units.json`](units.json)). Over i.i.d. noise, volatility units with the SPX vegas improve the log-likelihood by 79, price units scaled by the half-spreads by 39, and vegas at a flat 20% volatility by 23.

## Summary

1. **A smooth volatility discrepancy with one shape for all maturities explains the SPX misfit.** The maximum-likelihood fit gives $a = 263$ basis points, $\ell = 0.26$ and $\omega = 0.96$. The noise multiplier falls from 13.4 to 0.59, the size of quote noise. The fitted discrepancy is the same curve in $z$ at every maturity: about +500 basis points in the deep put wing, crossing zero near $z = -0.2$ and negative above the money.
2. **The exact posterior changes the Heston answer.** Under the discrepancy model PyMC gives $\nu = 0.85$ (90%: 0.57 to 1.16) instead of 1.83 under i.i.d. noise, and the Heston standard deviations are 1.3 to 4.7 times larger. On the synthetic control, which has no discrepancy, $a$ stays at the bottom of its prior (14 basis points). The Heston means move by less than one standard deviation there, but the standard deviations grow by 1.0 to 5.5 times, because the prior does not allow less than 10 basis points of discrepancy.
3. **The SPX quotes are now close to the simulator's support.** In posterior predictive checks of residual smoothness and of where the residual lives, the i.i.d. model gives p = 0.00 for both. The discrepancy model gives p = 0.025 and 0.08. The SPX input sits at the 11th percentile of the training distribution's Mahalanobis distance.
4. **The network now gets the noise level right, but not the discrepancy.** At 300 epochs its $c$ is 0.52 (PyMC 1.0). Its means of $v_0$, $\kappa$ and $\rho$ are within about one PyMC standard deviation, $\theta$ is 2.0 away and $\nu$ 3.0. It underestimates $a$ (97 against 253 basis points) and $\omega$ (0.78 against 0.97), and overestimates $\nu$ (1.39 against 0.85).
5. **The $a$ and $\omega$ gaps are network error; at this scale the $\nu$ gap looked specific to SPX.** On 100 data sets simulated from the model at PyMC posterior draws for SPX, the network has the same bias in $\log a$ and $\omega$ (median errors of $-2.2$ and $-4.7$ PyMC standard deviations), but recovers $\nu$ (0.2). On SPX the $\nu$ gap is 3.1. The [full-scale repeat](../misspecification-full-scale/README.md) revises this reading: with 300,000 surfaces the gaps in $a$, $\omega$ and $\nu$ fall to 0.64, 0.65 and 1.15.

## What was run

| Step | Size | Time |
| --- | --- | --- |
| Design constants and maximum-likelihood fits (`design.json`) | i.i.d. and discrepancy models, three panel cases | 4 min |
| PyMC reference, SPX quotes, first run (`references/market/`) | 4 chains, 4,000 tuning and 10,000 retained draws each, 9 parameters | 1,597 s |
| PyMC reference, synthetic market-like quotes (`references/synthetic-market-like/`) | as above | 1,399 s |
| PyMC reference, SPX quotes, longer run (`references/market-long/`) | 4 chains, 6,000 tuning and 20,000 retained draws each | 2,170 s |
| D1 and D1-e300 (`runs/<run>/`) | 100 and 300 epochs; fresh noise and discrepancy draws in every batch; ZCA | 297 s and 889 s |
| Holdout evaluation, panel cases and local test | 300 holdouts; 4,096 draws per case; 100 local data sets | about 4 min each |

None of the three references passes the repository's gates ($\hat R \le 1.01$, ESS $\ge 400$). DEMetropolisZ mixes slowly in nine dimensions: in the longer SPX run the four chain means differ by up to half a posterior standard deviation, so $\hat R$ stays between 1.014 and 1.033 and bulk ESS between 370 and 885 ([diagnostics](references/market-long/diagnostics.json)). The chains are unimodal and overlap. The two SPX runs agree within 0.07 posterior standard deviations in every mean and within 5% in every standard deviation. The control run has $\hat R$ up to 1.014 and bulk ESS of at least 653 ([diagnostics](references/synthetic-market-like/diagnostics.json)). The comparisons below use the longer SPX run and the control run descriptively; the gaps they show are much larger than this uncertainty.

## Results

### 1. The discrepancy and what remains

The left panel shows the SPX residual of the maximum-likelihood fit, in basis points of volatility, with the fitted discrepancy. The right panel shows what remains, in half-spreads: noise with RMS 0.31 and no visible pattern.

![SPX discrepancy](discrepancy-figures/spx-discrepancy.png)

A residual that is the same function of $z = \log(K/F)/\sqrt{T}$ at every maturity has a slope in $\log K$ that scales like $T^{-1/2}$. Heston's skew does not have this term structure; rough-volatility models are built to produce a power-law skew. This is an interpretation, not a test, and it suggests the model-expansion step below.

### 2. Posteriors on SPX and on the control

The top row shows SPX: the network at 100 and 300 epochs, PyMC under the discrepancy model, and, dotted, PyMC under i.i.d. noise with $c \le 30$. The bottom row shows the synthetic control.

![Posteriors](discrepancy-figures/posteriors.png)

### 3. Support

The left panel checks residual smoothness: the mean lag-1 correlation of residuals across adjacent strikes, for replicated data and for SPX, both relative to the same posterior draw of $\theta$. The right panel checks the share of residual energy in the 26 directions where Heston surfaces barely vary.

![Predictive checks](discrepancy-figures/predictive-checks.png)

### 4. Gaps to PyMC

Gaps of the network to PyMC on SPX and on the control, per parameter, with the ablation's i.i.d. arm A5 for comparison. The network's intervals for $\ell$ and $\omega$ are 4 to 10 times wider than PyMC's on SPX.

![Gaps](discrepancy-figures/gaps.png)

### 5. Local test near the SPX posterior

Each grey point is one data set simulated from the discrepancy model at a PyMC posterior draw for SPX: true value against the network's median. The red point is SPX itself: the PyMC median against the network's median, with 90% intervals. This test resembles posterior SBC ([Säilynoja et al., 2025](https://arxiv.org/abs/2502.03279)), but it is not the same check: it measures the network's error where the SPX posterior lives, on data that lie on the simulator's support by construction.

![Local test](discrepancy-figures/local-test.png)

### 6. Calibration on simulated holdouts

Coverage on 300 holdouts drawn from the discrepancy prior. The maximum coverage error falls from 0.20 to 0.16 for $v_0$ and stays within 0.13 for the other parameters at 300 epochs. The network identifies $\log a$ and $\log c$ well on holdouts (correlation of posterior mean and truth 0.91 and 0.89 at 100 epochs), $\log \ell$ moderately (0.67) and $\omega$ poorly (0.48).

![Holdout coverage](discrepancy-figures/holdout-coverage.png)

## Limitations

- The networks saw 6.4 and 19 million training examples. More training moved them towards PyMC on SPX ($a$ from 60 to 97 basis points, $\omega$ from 0.60 to 0.78) without closing the gap.
- The prior lower bound $a \ge 10$ basis points is not small against quote noise of about 6 basis points. The model therefore cannot nest the i.i.d. model, which widens the control's Heston posterior.
- The references do not pass the convergence gates; more chains or a gradient-based sampler with a differentiable pricer would be needed.
- The vega profile uses the SPX implied volatilities. It is a fixed design constant, like the half-spreads, but it is derived from the observed quotes.
- There is one market observation.

## Contents

| Path | Content |
| --- | --- |
| `design.json` | Model, priors, design constants and maximum-likelihood fits |
| `references/<case>/` | Run record, initialization, diagnostics and 2,000 display draws of each PyMC reference, in the sampled coordinates |
| `runs/<run>/` | Training record and loss history; evaluation and draws; local test |
| `results.json`, `discrepancy-figures/` | The numbers on this page, and the figures |

The models and full chains stay outside Git; their SHA-256 identities are in the training and reference records.
