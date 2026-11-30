# Full-scale repeat, 29–30 November 2026: run record

This record repeats the three runs that carry the conclusions of [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md) with the notebook's budget: 300,000 training surfaces and 300 epochs. The reduced-scale runs used 64,000 surfaces. The three runs are:

- **notebook recipe** (`arms/A1-tutorial-full/`): $c \sim \mathcal{U}[0.5, 2]$, fixed noise bank, ZCA;
- **i.i.d. noise, $c \le 30$** (`arms/A5-wide-c-full/`): $\log c \sim \mathcal{U}[\log 0.5, \log 30]$, fresh noise in every batch, ZCA;
- **GP discrepancy** (`runs/D1-discrepancy-full/`): the [discrepancy model](../misspecification-discrepancy/README.md), with fresh noise and discrepancy draws in every batch, ZCA.

Each run is compared with the PyMC reference of its own model: the notebook's narrow-prior references, the ablation's wide-prior references and the discrepancy record's references (the longer SPX run). Nothing here is an acceptance claim.

## How it ran

The runs used [`scripts/misspecification_full_scale.sh`](../../../../scripts/misspecification_full_scale.sh) at commit `5ccf794`, with `WORKERS=6`, on a MacBook Pro (osx-arm64) with the locked `core-reference` environment (Python 3.12.16, BayesFlow 2.1.0, JAX 0.11.1, Keras 3.15.1, NumPy 2.5.3). The bank of 311,000 surfaces took 251 s. The three trainings ran in parallel with one CPU thread each and took 3,903 s, 3,595 s and 3,832 s. The figures and [`results.json`](results.json) come from [`scripts/misspecification_full_scale_report.py`](../../../../scripts/misspecification_full_scale_report.py).

## Summary

1. **The notebook recipe reproduces the notebook's failure at full scale.** On SPX the largest Heston gap is 16.7 PyMC standard deviations (the notebook's own network: 26.9), and 23% of the draws put $c$ above its bound of 2 (notebook: 21%). On the synthetic control the gap is 1.7.
2. **Wider i.i.d. noise stays overconfident at full scale.** The Heston means are within 1.0 standard deviation of PyMC, but the network puts $c$ at 3.3 against PyMC's 14.1, and its intervals are 0.23 to 0.46 times as wide as PyMC's.
3. **With the GP discrepancy, the full-scale network agrees with PyMC on SPX.** All five Heston means are within 1.15 PyMC standard deviations, and the interval widths are 0.69 to 1.43 times PyMC's. The discrepancy amplitude is 215 basis points (90%: 86 to 484) against PyMC's 253 (163 to 437). Two gaps remain: the length scale $\ell$ (6.1 standard deviations; the network's posterior for $\ell$ stays close to its prior) and the noise multiplier (0.43 against 1.0, a gap of 1.6).
4. **The discrepancy network is also the best calibrated on simulated data.** Its largest coverage error on 300 holdouts is 0.12 ($\rho$); for the other eight parameters it is at most 0.06. The notebook recipe still misses by 0.23 on $v_0$.
5. **The reduced-scale gaps of the discrepancy network in $a$, $\omega$ and $\nu$ were a training-budget problem.** They fall from 3.3, 6.6 and 3.0 standard deviations at 64,000 surfaces to 0.64, 0.65 and 1.15 at 300,000. This revises the reduced-scale reading that the $\nu$ gap was specific to SPX.

## Results

### 1. Gaps by scale

The largest gap over the five Heston parameters, on SPX and on the synthetic market-like control, at 64,000 and at 300,000 surfaces. Each model is compared with its own PyMC reference. A small mean gap alone does not mean agreement: the i.i.d. model's posterior on SPX is far too narrow (section 2).

![Gaps by scale](full-scale-figures/gaps-by-scale.png)

### 2. SPX posteriors

One row per model. Grey: PyMC. Light blue: 64,000 surfaces. Dark blue: 300,000 surfaces. In the first row, PyMC pins $c$ at 2 and the network cannot follow. In the second row, the network puts $c$ near 3 while PyMC puts it near 14, so the network's Heston marginals are 2 to 4.5 times too narrow. In the third row, the full-scale network overlaps PyMC on the Heston parameters and puts $c$ at quote-noise size.

![SPX posteriors](full-scale-figures/spx-posteriors.png)

### 3. Discrepancy parameters on SPX

The amplitude $a$ moves from about 94 basis points at 64,000 surfaces to about 215 at 300,000, close to PyMC's 253. The shared share $\omega$ concentrates near 1, as in PyMC, but 57% of the network's draws have $\omega > 1$, because the flow is unbounded; together with $\ell > 2$ (2%) and $c < 0.25$ (4%), 59% of the draws violate a prior bound. The length scale $\ell$ is not learned.

![Discrepancy parameters](full-scale-figures/spx-discrepancy-parameters.png)

### 4. Calibration on simulated holdouts

The largest coverage error per parameter, on 300 holdouts from each model's own prior, at both scales.

![Holdout coverage](full-scale-figures/holdout-coverage-by-scale.png)

## Limitations

- The PyMC references of the discrepancy model do not pass the convergence gates ($\hat R$ up to 1.03); see the [discrepancy record](../misspecification-discrepancy/README.md).
- The local test of the discrepancy record was not repeated at full scale: the full-scale models stay on the machine that trained them.
- There is one market observation.

## Contents

| Path | Content |
| --- | --- |
| `bank.json` | Identity and timing of the 311,000-surface bank (300,000 / 10,000 / 1,000) |
| `arms/<arm>/`, `runs/<run>/` | Training record, loss history, evaluation and stored draws of each run |
| `results.json`, `full-scale-figures/` | The numbers on this page, and the figures |

The bank and the models stay outside Git; their SHA-256 identities are in `bank.json` and the training records.
