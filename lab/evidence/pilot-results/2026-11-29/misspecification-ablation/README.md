# Misspecification ablation, 29 November 2026: run record

This record supports [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md). The study asks why the amortized posterior of the [Heston SPX notebook](../../../../notebooks/heston_spx_calibration.py) disagrees with PyMC on the 63 SPX quotes, while it agrees on simulated quotes. All code is in [`scripts/misspecification_study.py`](../../../../scripts/misspecification_study.py). The runs used that file before its first commit; later edits changed only the report, output paths and the extra holdout summaries, not training or the metrics. The `code_revision` fields therefore name the parent commit, `17c4bc9`. The runs are at reduced scale on two CPUs. No checkpoint, model or tutorial asset is promoted, and nothing here is an acceptance claim.

## Summary

1. **The half-spread rescaling cannot cause the problem.** After diagonal standardization, inputs with and without the rescaling agree to $2\times10^{-14}$. After ZCA whitening they differ by an exact rotation. Training with and without the rescaling gives the same validation loss to $10^{-5}$.
2. **The SPX quotes conflict with the noise prior $c \le 2$.** The best Heston surface misses the quotes by 13.4 half-spreads RMS. Simulated noise with $c \le 2$ never exceeds about 2.3. PyMC therefore pins $c$ at 2.0, and its posterior is about 7 times narrower than under a prior that allows the misfit.
3. **With $c \le 2$, every arm disagrees with PyMC on the SPX quotes.** The largest gap over the five Heston parameters is 31 to 39 PyMC standard deviations, for every choice of rescaling, standardization, noise policy and seed. On the two simulated observations it is 3.6 to 9.3.
4. **With $c$ allowed up to 30, PyMC finds $c \approx 14$ and the Heston parameters agree.** The largest gap falls to 1.5 standard deviations. The network's noise multiplier stays wrong: 3.1 against PyMC's 14.1.
5. **The misfit has the shape of Heston variation.** 93.5% to 98.5% of its energy lies in the directions along which Heston surfaces vary. In the remaining directions the SPX residual is only 2.6 to 4.2 half-spreads RMS, close to the networks' estimates of $c$. Simulated noise never has this shape, at any $c$, so a larger noise prior alone cannot bring the SPX quotes onto the simulator's support.
6. **Global distance checks miss this; one least-squares fit catches it.** The whitened Mahalanobis distance of the SPX input is at the 99th percentile under $c \le 2$ and at the 33rd under $c \le 30$. The lag-1 correlation of the least-squares residuals is 0.56; on 200 simulated holdouts it never exceeds 0.27.

## What was run

| Step | Size | Time |
| --- | --- | --- |
| Shared bank of clean surfaces (`bank.json`) | 64,000 train, 4,096 validation, 512 test; no pricing failures | 354 s on 2 workers |
| Preprocessing checks (`preprocessing.json`) | ZCA and diagonal fits on the first 10,000 noisy training rows | about 1 min |
| PyMC reference, SPX quotes, $\log c \sim \mathcal{U}[\log 0.5, \log 30]$ | 4 chains, 3,000 tuning and 8,000 retained draws each | 1,328 s |
| PyMC reference, synthetic market-like quotes, same prior | as above | pending |
| Eight arms A1 to A8 (`arms/<arm>/`) | 100 epochs each; best-validation state reloaded | about 4 min each |
| Repeats of A1, A4 and A5 at 300 epochs (`arms/<arm>-e300/`) | 300 epochs | pending |

The wide-prior SPX reference passed the repository's gates: $\hat R \le 1.006$, bulk ESS $\ge 1{,}289$ and tail ESS $\ge 1{,}501$ ([diagnostics](references/market-wide/diagnostics.json)). The narrow-prior references are the notebook's ([record](../../2026-11-11/heston-actual63-notebook/README.md)).

| Arm | Rescale | Standardization | Noise | Prior on $c$ | Selected epoch | Validation loss |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | yes | ZCA | fixed | $\mathcal{U}[0.5,2]$ | 100 | 0.2154 |
| A2 | no | ZCA | fixed | $\mathcal{U}[0.5,2]$ | 100 | 0.2154 |
| A3 | yes | diagonal | fixed | $\mathcal{U}[0.5,2]$ | 86 | 0.3092 |
| A4 | yes | ZCA | fresh | $\mathcal{U}[0.5,2]$ | 100 | 0.2088 |
| A5 | yes | ZCA | fresh | $\log$-$\mathcal{U}[0.5,30]$ | 86 | 0.2138 |
| A6 | yes | diagonal | fresh | $\log$-$\mathcal{U}[0.5,30]$ | 100 | 0.2478 |
| A7 | yes | ZCA | fixed | $\mathcal{U}[0.5,2]$, seed 2 | 94 | 0.2180 |
| A8 | yes | none | fixed | $\mathcal{U}[0.5,2]$ | pending | pending |

## Results

### 1. The rescaling cancels

With fixed half-spreads, $x = y D^{-1}$ with $D = \mathrm{diag}(b)$. Diagonal standardization removes $D$ exactly. ZCA removes it up to $R = W_y^{-1} D^{-1} W_x$, and $R$ is orthogonal: its singular values equal 1 within $7\times10^{-10}$. No eigenvalue reached the whitening floor in either fit.

![Rescaling identity](ablation-figures/rescaling-identity.png)

### 2. The SPX quotes look typical globally but sit far from every Heston surface

The left panels show the squared Mahalanobis distance of each input under the training distribution. The SPX input is unremarkable under both priors. The right panel shows the RMS residual of the best Heston surface in half-spreads. The SPX residual, 13.4, is six times the largest simulated noise level under $c \le 2$.

![Input distance](ablation-figures/input-distance.png)

The SPX residual has the same shape at every maturity: positive in the put wing, a dip below the money, a spike just above it, and negative in the call wing. The synthetic residual has no such pattern.

![Residuals](ablation-figures/market-residuals.png)

### 3. With $c \le 2$, the gap is large for every arm

The top panel shows the largest gap over the five Heston parameters, in PyMC standard deviations. The SPX gap is large for every arm; the simulated gaps are much smaller. At this reduced scale the simulated gaps are larger than in the notebook, whose network saw 14 times more training examples. The bottom panel shows the noise multiplier on the SPX quotes. The ZCA arms put 79% to 96% of their draws above the prior bound of 2. The diagonal arm A3 returns roughly its prior for $c$: it never learned $c$ (holdout RMSE of $c$ is 0.98 prior standard deviations, against 0.36 for A1).

![Gap summary](ablation-figures/gap-summary.png)

The SPX answer is not reproducible across arms that agree on simulated data. A1, A2 (a rotation of A1's inputs) and A7 (another seed) differ from PyMC in $v_0$ by 15.0, 0.7 and 1.5 standard deviations.

![Market posteriors](ablation-figures/market-posteriors.png)

### 4. With $c$ up to 30, PyMC finds $c \approx 14$

The PyMC posterior median of $c$ is 14.0, with a 90% interval of 12.1 to 16.4. The Heston means move by at most 0.2 of the new standard deviations, which are 6.9 to 7.4 times larger than under $c \le 2$. The bottom row of the figure above shows the two networks trained with the wide prior. Their Heston marginals overlap the PyMC marginals; the largest gap is 1.5 standard deviations. Their noise multiplier is 3.1 (A5) and 3.3 (A6).

### 5. Why the network's $c$ stays low

The figure sorts the 63 directions of the input by how much clean Heston surfaces vary along them. Simulated noise spreads its energy evenly over all directions. The SPX residual puts 80% of its energy in the first ten directions. Under $c \le 2$, 26 directions carry almost no surface variation; the SPX residual has 1.5% of its energy there (RMS 2.6), against 28% to 54% for simulated noise. Under $c \le 30$ the numbers are 42 directions and 6.5% (RMS 4.2), against 52% to 79%. The networks' estimates of $c$ (2.1 to 2.3 and 3.1 to 3.3) are close to these RMS values, which suggests that the networks infer $c$ from these directions. The exact likelihood instead uses the total residual and finds 14.

![Misfit directions](ablation-figures/misfit-directions.png)

### 6. Two cheap checks

Both checks need one least-squares Heston fit per observation, which takes about a second. The left panel compares the least-squares noise level, $c_{LS} = \sqrt{\mathrm{RSS}/(63-5)}$, with the network's median $c$. On simulated holdouts, $c_{LS}/c_{\text{true}}$ lies between 0.81 and 1.17. The right panel shows the lag-1 correlation of the least-squares residuals across adjacent strikes.

![Predictive check](ablation-figures/predictive-check.png)

### 7. Training and calibration at this scale

All arms are too wide on simulated holdouts for the five Heston parameters: empirical coverage exceeds nominal by up to 0.34 for $v_0$ and 0.14 to 0.25 for the others. Coverage of $c$ is within 0.05 of nominal. ZCA arms reach lower loss than diagonal ones. A3 estimates the five Heston parameters slightly better than A1, but it does not learn $c$, which is identified only by the low-variance directions that ZCA scales up. Fresh noise per batch made no difference at 100 epochs: A1 did not overfit within 100 epochs.

![Holdout coverage](ablation-figures/holdout-coverage.png)

![Training curves](ablation-figures/training-curves.png)

## Limitations

- The networks saw 6.4 million training examples, against 90 million in the notebook. They are under-trained and conservative on simulated data.
- There is one market observation. The residual pattern is typical of Heston on short-dated SPX smiles, but this record does not test other dates.
- The wide prior is log-uniform and the network infers $\log c$; the narrow arms infer $c$, as in the notebook.
- Panel draws are thinned to at most 2,048 per case; reference display draws are 2,000 per case.

## Contents

| Path | Content |
| --- | --- |
| `bank.json`, `preprocessing.json` | Bank identity and timings; rescaling identity and input distances |
| `references/<case>-wide/` | Run record, initialization, diagnostics and 2,000 display draws of each new PyMC reference |
| `arms/<arm>/` | Training record, loss history, evaluation and stored draws of each arm |
| `results.json`, `ablation-figures/` | Summary of all numbers in this page and the figures |

The bank (about 70 MB), the models and the full chains stay outside Git. Their SHA-256 identities are in `bank.json`, `arms/<arm>/training.json` and `references/<case>-wide/run.json`. To reproduce, follow the commands in the plan.
