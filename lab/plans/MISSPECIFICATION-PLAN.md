# Misspecification study: the Heston SPX notebook

**Status, 29 November 2026.** The reduced-scale ablation is complete ([record](../evidence/pilot-results/2026-11-29/misspecification-ablation/README.md)). Step 3, a structured discrepancy term, has a first round at reduced scale ([record](../evidence/pilot-results/2026-11-29/misspecification-discrepancy/README.md)). Its nine-parameter PyMC references are stable across runs but do not pass the convergence gates. The full-scale repeat (300,000 surfaces, 300 epochs) ran on a laptop ([record](../evidence/pilot-results/2026-11-29/misspecification-full-scale/README.md)).

## The problem

The [Heston SPX notebook](../notebooks/heston_spx_calibration.py) compares the amortized posterior with a PyMC reference on three observations. On the two simulated observations the gaps are small: at most about one reference standard deviation in the posterior mean. On the 63 SPX quotes the gaps are large. The posterior means differ by 2 to 37 reference standard deviations, and 21% of the draws put the noise multiplier $c$ above its prior bound of 2 ([saved evaluation](../evidence/pilot-results/2026-11-09/heston-spread-baseline/revised-grid/recovery-bank-independent/300k-300/evaluation/evaluation.json)).

Two parts of the recipe were suspected: the rescaling of each quote by its half-spread, $x_i = y_i/b_i$, and the whitening of the rescaled quotes. This study tests both, and two further candidates: the fixed noise bank with the final checkpoint, and the noise prior $c \sim \mathcal{U}[0.5, 2]$.

## Hypotheses

1. **The rescaling cannot matter.** With fixed half-spreads, $x = D^{-1} y$ with $D = \mathrm{diag}(b)$. A per-feature standardization removes $D$ exactly. ZCA whitening removes it up to an orthogonal matrix: if $z_x = (x - \bar x) W_x$ and $z_y = (y - \bar y) W_y$, then $z_x = z_y R$ with $R = W_y^{-1} D^{-1} W_x$ and $R R^\top = I$, as long as no eigenvalue is floored.
2. **No invertible preprocessing changes the target.** For any invertible map $g$, $p(\theta \mid g(y)) = p(\theta \mid y)$. Preprocessing can only change how well a finite network learns the posterior and how it behaves on inputs unlike its training data.
3. **The SPX quotes conflict with the noise prior.** If the best Heston surface misses the quotes by more than two half-spreads, the exact posterior piles up at $c = 2$, and the network must answer for an input it never saw during training.
4. **A noise prior that contains the misfit restores agreement.** With $c$ allowed to reach the size of the misfit, the SPX input becomes an ordinary training input, and the amortized posterior should match PyMC as well as it does on simulated quotes.

## Design

The study reuses the notebook's task, pricer, network and optimizer. It changes one factor at a time.

- **Bank.** One shared bank of clean surfaces from the physical prior: 64,000 training, 4,096 validation and 512 test surfaces. The noise is drawn with common random numbers, so arms with the same noise policy see the same quote noise. The notebook used 300,000 training surfaces.
- **Training.** FlowMatching with a 3×128 MLP and dropout 0.1, the BasicWorkflow default optimizer, batch size 256 and 100 epochs. The best-validation state is saved and reloaded for evaluation. The notebook trained for 300 epochs and reported its final state.
- **Noise priors.** *Narrow:* $c \sim \mathcal{U}[0.5, 2]$, as in the notebook. *Wide:* $\log c \sim \mathcal{U}[\log 0.5, \log 30]$, with the network inferring $\log c$.
- **References.** For the narrow prior, the notebook's DEMetropolisZ references. For the wide prior, new DEMetropolisZ references on the SPX and synthetic market-like quotes, with the same likelihood, sampler helper and data-only initialization.

| Arm | Rescale by $b_i$ | Standardization | Noise | Prior on $c$ | Question |
| --- | --- | --- | --- | --- | --- |
| A1 | yes | ZCA | fixed bank | narrow | The notebook recipe at reduced scale |
| A2 | no | ZCA | fixed bank | narrow | Does the rescaling matter? |
| A3 | yes | diagonal | fixed bank | narrow | Does full whitening matter? |
| A4 | yes | ZCA | fresh each batch | narrow | Does the fixed noise bank matter? |
| A5 | yes | ZCA | fresh each batch | wide | Does the noise prior matter? |
| A6 | yes | diagonal | fresh each batch | wide | Does whitening matter once the input is in range? |
| A7 | yes | ZCA | fixed bank | narrow | A1 with another network seed: the seed-to-seed spread |
| A8 | yes | none | fixed bank | narrow | Does standardization help training? |

**Metrics.** On 300 simulated holdouts from each arm's own prior: the coverage of central intervals and the error of the posterior mean. On the three panel observations: the gap between the amortized and PyMC posterior means in PyMC standard deviations, the ratio of central 90% widths, and the share of draws outside the prior. On the inputs: the squared Mahalanobis distance of each panel observation in the whitened coordinates, and the RMS residual of the best Heston surface in half-spreads.

## Reproduction

From `lab/`, with `PYTHONPATH=.` and the locked `core-reference` environment:

```sh
S="pixi run --locked -e core-reference python scripts/misspecification_study.py"
P=<payload directory outside Git>; E=evidence/pilot-results/2026-11-29/misspecification-ablation
$S bank --payload $P --evidence $E --workers 2
$S preprocessing --payload $P --evidence $E
$S reference --case market --prior wide --payload $P/references --evidence $E/references
$S reference --case synthetic-market-like --prior wide --payload $P/references --evidence $E/references
$S train --arm A1-tutorial --payload $P --evidence $E        # likewise A2 ... A8
$S evaluate --arm A1-tutorial --payload $P --evidence $E
$S report --payload $P --evidence $E
```

## Results

1. **Hypothesis 1 holds.** The rescaling cancels exactly after diagonal standardization ($2\times10^{-14}$) and up to an orthogonal rotation after ZCA. A1 and A2 reach the same validation loss to $10^{-5}$.
2. **Hypothesis 3 holds.** The best Heston surface misses the SPX quotes by 13.4 half-spreads RMS; simulated noise with $c \le 2$ stays below about 2.3. PyMC pins $c$ at 2.0. With $c$ up to 30, PyMC finds $c = 14.0$ (90%: 12.1 to 16.4), the same Heston means, and standard deviations 7 times larger. The notebook's reference is therefore itself overconfident on the SPX quotes.
3. **No preprocessing, noise policy, seed or training length removes the SPX gap under $c \le 2$.** The largest gap over the Heston parameters is 25 to 39 PyMC standard deviations in all eight narrow-prior runs. On simulated observations it is 3.5 to 9.5 at 100 epochs and 1.1 to 2.8 at 300 epochs. Standardization helps training, and ZCA is needed to learn $c$.
4. **Hypothesis 4 holds only in part.** With $c$ up to 30, the Heston means of the networks agree with PyMC within 1.5 standard deviations, as on the simulated control. The networks' $c$ is 3.1 to 3.4 against PyMC's 14.1, also at 300 epochs. Their Heston intervals on SPX are mostly 0.3 to 0.6 times as wide as PyMC's, while on simulated data they are too wide.
5. **The misfit is structured.** Its residuals have the same shape at every maturity, with lag-1 correlation 0.56 across strikes; simulated holdouts never exceed 0.27. Only 1.5% to 6.5% of its energy lies in directions where Heston surfaces do not vary, against 28% to 79% for simulated noise. An i.i.d. noise model, at any level, cannot produce it.
6. **Global input distances do not flag the SPX quotes; a least-squares check does.** The Mahalanobis distance is at the 99th percentile under $c \le 2$ and at the 33rd under $c \le 30$. The ratio of the least-squares noise level to the network's $c$ is 4.4 to 11 on SPX and below 2.5 on every simulated holdout.

## Step 3: structured discrepancy

The simulator becomes $y = P(\theta) + \delta + \varepsilon$, where $\delta = a\, s \odot g$ is a smooth discrepancy in implied-volatility units. $s$ holds the Black vegas per basis point at the SPX volatilities, and $g$ is a Gaussian process over $z = \log(K/F)/\sqrt{T}$ with length scale $\ell$ and a share $\omega$ that is common to all maturities. The likelihood stays Gaussian, so PyMC remains exact. The network infers $\theta$, $\log c$, $\log a$, $\log \ell$ and $\omega$.

First-round results:

1. Maximum likelihood on SPX gives $a = 263$ basis points of volatility, $\ell = 0.26$, $\omega = 0.96$ and $c = 0.59$. The misfit is one smile-shaped curve in $z$, shared by all maturities, and the remaining noise has quote size. A shape shared in $z$ means a residual skew that scales like $T^{-1/2}$, a term structure that Heston lacks and rough-volatility models produce.
2. The exact posterior under the discrepancy model moves $\nu$ from 1.83 to 0.85 and widens the Heston standard deviations 1.3 to 4.6 times. On the synthetic control, $a$ stays at its lower bound, but the Heston standard deviations still grow, because the prior's lower bound of 10 basis points is close to the quote noise.
3. Posterior predictive p-values for residual structure rise from 0.00 to 0.025 and 0.08. The SPX quotes are close to the support, not fully inside it.
4. The network gets $c$ right but underestimates $a$ and $\omega$ and overestimates $\nu$. A local test on data simulated near the SPX posterior shows the same bias in $a$ and $\omega$, but not in $\nu$. The $a$ and $\omega$ gaps are network error in that region; the $\nu$ gap is specific to SPX.

## Full-scale repeat

1. The notebook recipe reproduces the notebook's failure: on SPX the largest Heston gap is 16.7 PyMC standard deviations and 23% of the draws put $c$ above 2.
2. Wider i.i.d. noise stays overconfident: $c$ is 3.3 against 14.1, and the Heston intervals are 0.22 to 0.46 times as wide as PyMC's.
3. With the GP discrepancy, the network agrees with PyMC on SPX: the five Heston means are within 1.15 standard deviations, the widths are 0.69 to 1.43 times PyMC's, and $a$ is 215 against 253 basis points. The length scale $\ell$ is not learned, and $c$ is 0.43 against 1.0.
4. The discrepancy network is the best calibrated of the three on simulated holdouts (largest coverage error 0.12, and at most 0.06 for eight of nine parameters).
5. The reduced-scale gaps in $a$, $\omega$ and $\nu$ were a training-budget problem; the $\nu$ gap is not specific to SPX.

## Next steps

1. **Converged reference.** DEMetropolisZ with 4 × 20,000 draws still gives $\hat R$ up to 1.03 in nine dimensions. Run more chains on a larger machine, or use a gradient-based sampler with a differentiable pricer.
2. **Nest the i.i.d. model.** Lower the prior bound of $a$ to about 1 basis point, so data without discrepancy keep the i.i.d. precision.
3. **Network accuracy near the observed posterior.** At full scale the remaining gaps are in $\ell$ and $c$, and 57% of the $\omega$ draws exceed 1. Infer $\omega$ on a logit scale, and judge a truncated second round near the SPX posterior by the local test.
4. **Discrepancy family.** Add a shared low-order polynomial in $z$ (skew and curvature) to the Gaussian process, and check whether the $\nu$ gap and the predictive p-values improve.
5. **Model expansion.** Fit rough Bergomi to the same quotes and check whether the discrepancy amplitude collapses.
6. **Notebook check.** Report the least-squares checks of the ablation ($c_{LS}$ and the lag-1 residual correlation) next to every amortized posterior on real quotes.
7. **Known-truth benchmark.** Fit Heston to surfaces simulated from rough Bergomi or SVJ, where the structured misfit is known, and measure coverage of the pseudo-true parameters with and without the discrepancy term.
