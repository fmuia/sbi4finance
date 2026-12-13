# Misspecification study: the Heston SPX notebook

**Status, 30 November 2026.** The reduced-scale ablation is complete ([record](../evidence/pilot-results/2026-11-29/misspecification-ablation/README.md)). Step 3, a structured discrepancy term, has a first round at reduced scale ([record](../evidence/pilot-results/2026-11-29/misspecification-discrepancy/README.md)) and a full-scale repeat on a laptop ([record](../evidence/pilot-results/2026-11-29/misspecification-full-scale/README.md)). On 30 November three further steps ran: a revised discrepancy prior, D2 ([record](../evidence/pilot-results/2026-11-30/misspecification-d2/README.md)); a known-truth benchmark with two jump laws ([record](../evidence/pilot-results/2026-11-30/misspecification-benchmark/README.md)); and model expansion with rough Heston and with jumps ([record](../evidence/pilot-results/2026-11-30/misspecification-expansion/README.md)).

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

1. Maximum likelihood on SPX gives $a = 263$ basis points of volatility, $\ell = 0.26$, $\omega = 0.96$ and $c = 0.59$. The misfit is one smile-shaped curve in $z$, shared by all maturities, and the remaining noise has quote size. A shape shared in $z$ means a residual skew that scales like $T^{-1/2}$, a term structure that Heston lacks. The model expansion below shows that jumps, not rough volatility, remove it.
2. The exact posterior under the discrepancy model moves $\nu$ from 1.83 to 0.85 and widens the Heston standard deviations 1.3 to 4.6 times. On the synthetic control, $a$ stays at its lower bound, but the Heston standard deviations still grow, because the prior's lower bound of 10 basis points is close to the quote noise.
3. Posterior predictive p-values for residual structure rise from 0.00 to 0.025 and 0.08. The SPX quotes are close to the support, not fully inside it.
4. The network gets $c$ right but underestimates $a$ and $\omega$ and overestimates $\nu$. A local test on data simulated near the SPX posterior shows the same bias in $a$ and $\omega$, but not in $\nu$. The $a$ and $\omega$ gaps are network error in that region; the $\nu$ gap is specific to SPX.

## Full-scale repeat

1. The notebook recipe reproduces the notebook's failure: on SPX the largest Heston gap is 16.7 PyMC standard deviations and 23% of the draws put $c$ above 2.
2. Wider i.i.d. noise stays overconfident: $c$ is 3.3 against 14.1, and the Heston intervals are 0.23 to 0.46 times as wide as PyMC's.
3. With the GP discrepancy, the network agrees with PyMC on SPX: the five Heston means are within 1.15 standard deviations, the widths are 0.69 to 1.43 times PyMC's, and $a$ is 215 against 253 basis points. The length scale $\ell$ is not learned, and $c$ is 0.43 against 1.0.
4. The discrepancy network is the best calibrated of the three on simulated holdouts (largest coverage error 0.12, and at most 0.06 for eight of nine parameters).
5. The reduced-scale gaps in $a$, $\omega$ and $\nu$ were a training-budget problem; the $\nu$ gap is not specific to SPX.

## Revised discrepancy prior (D2)

D2 lowers the prior floor of $a$ from 10 to 1 basis point and lets the network infer $\operatorname{logit}\omega$. Everything else is as in the full-scale D1 run.

1. The exact posterior now nests the i.i.d. model: on the synthetic control $a$ is 2.1 basis points and the Heston intervals are 1.0 to 1.8 times as wide as the exact i.i.d. posterior (D1: 1.1 to 5.4). On SPX the D2 and D1 references agree.
2. The control reference passes the convergence gates; the SPX reference passes $\hat R$ ($\le 1.0087$) and bulk ESS but misses the tail ESS of $\log c$ by 28 draws.
3. No network draw of $\omega$ leaves $[0, 1]$ (D1: 57%). On SPX the network agrees with PyMC as well as D1 does, and $\ell$ is still not learned.
4. The network narrows on the control but stays 2.0 to 9.4 times wider than the exact i.i.d. posterior, and its holdout calibration of the Heston parameters is worse (largest error 0.16 against 0.12). It does not yet reach the narrow posteriors of the small-amplitude region.
5. Near the SPX posterior both networks recover $\ell$ (90% coverage 0.83 and 0.90), so the $\ell$ gap on SPX is specific to SPX: the SPX misfit is not exactly a squared-exponential GP draw.

## Known-truth benchmark

Sixty surfaces per law from Heston with Kou jumps on the 63-quote grid, with known noise: law A has frequent moderate jumps, law B rare crashes. The Heston misfits span 2 to 22 half-spreads RMS with lag-1 correlations of 0.3 to 0.7, around the SPX values.

1. The i.i.d. networks predict only $P(\vartheta)$: their median price error is 6.8 to 11.8 half-spreads, and their 90% intervals cover 21% to 31% of the true prices.
2. The discrepancy networks predict the true prices within 1.5 to 2.8 half-spreads at the median. D1 covers 78.5% (law A) and 87.9% (law B) of them; D2 covers 74.2% and 81.1%.
3. The least-squares noise level (1.7 to 30.9) measures the misfit, not the noise ($c \le 1$). The discrepancy networks recover $c$ within 2% to 11% at the median; the i.i.d. networks overstate it 1.4 to 2.4 times.
4. Coverage of the least-squares pseudo-true parameter is mostly better with a discrepancy term but below nominal; that parameter depends on the assumed noise model, so price coverage is the cleaner test.

## Model expansion

Weighted least-squares fits to the SPX quotes, with the structure left in each residual scored by the GP discrepancy.

1. Rough Heston picks $H = 0.32$ and reduces the RMS misfit only from 13.4 to 12.5 half-spreads; the shared curve stays.
2. Heston with Kou jumps reduces it to 5.6, with rare large downward jumps (0.029 a year, mean log size 0.85). The shared curve disappears; a smaller, maturity-specific residual remains (GP amplitude 27 basis points, lag-1 correlation 0.43).
3. On the synthetic control both expansions return Heston ($H = 0.499$; tiny jumps).
4. The GP discrepancy on Heston still fits SPX better than jumps alone: a log-likelihood gain of 80 with three extra parameters, against 54.6 with four.
5. Update, 1 December. Rough Bergomi with a forward-variance curve reaches 9.8 half-spreads and keeps the smile-shaped residual at short maturities; it also misses the Heston control by 11.8. With jumps, rough Bergomi reaches 3.8 and a two-factor Heston reaches 3.6, whose residual is close to i.i.d. noise (lag-1 0.22) and splits into a 31 bp discrepancy and quote noise with $c = 0.89$.
6. Leaving one maturity out keeps the ranking (pooled RMS 16.9 Heston, 10.2 with jumps, 7.6 two-factor with jumps), with the largest errors at the shortest and longest maturities.

## Converged references, kernels and the expanded model (13 December)

Evidence: `evidence/pilot-results/2026-12-13/` (`misspecification-nuts/`, `misspecification-kernels/`,
`misspecification-twofactor/`) and the rough Bergomi update in `2026-11-30/misspecification-expansion/`.

1. **NUTS references.** JAX pricers (Lewis formula, cutoff $240/\sqrt{T}$) match the notebook pricer within $4 \times 10^{-6}$ half-spreads in the posterior regions. PyMC NUTS with JAX gradients passes the gates for D1 on SPX ($\hat R = 1.008$), for both controls, and for D2 on SPX with 8 chains and target acceptance 0.95 ($\hat R = 1.005$). The DEMetropolisZ references agree in the bulk (medians within 0.2 NUTS standard deviations). D2 on SPX has a thin tail at long length scales ($\ell \approx 1$, below 4% of the mass) that DEMetropolisZ never visited; the full-scale networks put 64% of their draws there, and their $\log \ell$ medians are 3.6 to 5.3 standard deviations off.
2. **Kernels.** Matérn 3/2 beats the squared exponential on joint likelihood, leave-one-quote-out and leave-one-maturity-out density, for Heston and for the two-factor model. At the joint optimum the amplitude is 170 to 600 bp and the model part alone misses by 42 to 100 half-spreads: discrepancy and model are confounded.
3. **Amortized expanded model.** A FlowMatching network for two-factor Heston with jumps and a discrepancy capped at 300 bp (18 parameters, log-scale prior, 300,000 simulations) is calibrated on held-out simulations (90% coverage 0.88 to 0.93) but fails on SPX: its draws have log-likelihoods around $-2500$, against $-42$ for NUTS. It fails the same way on simulated data with little noise ($c < 1.2$), so the problem is resolution of informative data, not an out-of-distribution observation. The exact posterior puts $a$ at 238 bp with $\omega = 0.995$, and the model prices alone then miss SPX by 54 half-spreads.
4. **Rough Bergomi with jumps out of sample.** With the held-out segment of the forward-variance curve tied to its neighbour, the pooled held-out error is 9.1 half-spreads, against 7.6 for the two-factor model. Rough Bergomi is best at the two shortest maturities and worst of the jump models at the longest.

## Informative discrepancy prior (13 December, afternoon)

Evidence: `evidence/pilot-results/2026-12-13/misspecification-prior-fix/`. The amplitude of the two-factor discrepancy is capped at 50 bp (and 25 bp in a variant) and the noise multiplier at 3; nothing else changes.

1. **The model part becomes meaningful again.** Under the caps, the posterior-mean model prices miss SPX by 4.7 to 11.5 half-spreads, against 54 with the 300 bp cap (least squares: 3.6). The maximum-likelihood fit leaves 4.1 and prices held-out maturities within 7.2 pooled.
2. **The jump mechanism is not identified.** The exact posterior has two modes that NUTS does not cross: rare crashes of about 23% with a shared discrepancy (higher likelihood, model misfit 7.6 to 11.5), and small or no jumps with a fast, high vol-of-vol factor and a maturity-specific discrepancy (model misfit 4.7 to 5.7).
3. **The network fails more, not less.** It is calibrated marginally on simulations (90% coverage 0.88 to 0.94), but its draws lie 600 to 5,500 log-likelihood units below the truth on its own test simulations and around -13,000 on SPX. Narrowing the noise prior made every simulated surface informative, and the network resolves none of them.

## Next steps

1. **Identify the jump mechanism.** Add information that separates rare crashes from small jumps: several days, VIX options or very short maturities, or a jump-size prior taken from history. Then repeat the NUTS reference with the informative discrepancy prior.
2. **Network as initializer.** Start short NUTS runs from network draws (they converge quickly), or train in rounds near the observation; a single amortized pass does not resolve informative quotes.
3. **Joint calibration checks.** Report the log-likelihood of network draws on low-noise simulations, or a classifier two-sample test against reference draws, next to marginal coverage.
4. **Discrepancy kernel and structure.** Use Matérn 3/2, and test an orthogonal discrepancy against the cap.
5. **Multimodal references.** Use more chains, tempering or SMC to weigh the two modes.
6. **More market days and the notebook check**, as before.
7. **Done.** Converged NUTS references for D1 and D2; rough Bergomi with and without jumps; the amortized expanded model; the informative discrepancy prior (13 December).
