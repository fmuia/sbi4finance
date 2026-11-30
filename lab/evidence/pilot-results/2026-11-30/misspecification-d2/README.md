# Revised discrepancy prior (D2), 30 November 2026: run record

This record follows next steps 2 and 3 of [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md) after the [full-scale repeat](../../2026-11-29/misspecification-full-scale/README.md). D2 changes two things in the discrepancy model D1 of the [discrepancy record](../../2026-11-29/misspecification-discrepancy/README.md):

1. The prior floor of the amplitude falls from 10 to 1 basis point: $\log a \sim \mathcal{U}[\log 1, \log 1000]$. Data without a discrepancy are then representable, so the model nests the i.i.d. model in practice. A half-spread is 6.4 basis points of volatility at the median.
2. The network infers $\operatorname{logit}\omega$ instead of $\omega$, so its draws respect $[0, 1]$.

Everything else is as in the full-scale D1 run: the same bank of 300,000 surfaces, 300 epochs, ZCA, and fresh noise and discrepancy draws in every batch. The code is [`scripts/misspecification_discrepancy.py`](../../../../scripts/misspecification_discrepancy.py) with `--variant D2`; the figures and [`results.json`](results.json) come from [`scripts/misspecification_d2_report.py`](../../../../scripts/misspecification_d2_report.py). Nothing here is an acceptance claim.

## How it ran

The jobs ran on the MacBook Pro through [`scripts/misspecification_queue.sh`](../../../../scripts/misspecification_queue.sh), with the locked `core-reference` environment.

| Step | Size | Time |
| --- | --- | --- |
| PyMC reference, SPX quotes (`references/D2-market/`) | DEMetropolisZ, 4 chains, 6,000 tuning and 20,000 retained draws each | 1,520 s |
| PyMC reference, synthetic market-like quotes (`references/D2-synthetic-market-like/`) | as above | 1,808 s |
| Training (`runs/D2-discrepancy-full/`) | 300 epochs; best validation loss 0.538 at epoch 257 | 3,079 s |
| Evaluation and local test | 300 holdouts, 4,096 draws per case; 100 data sets near the SPX posterior | about 3 min |
| Local test of the full-scale D1 network (`runs/D1-discrepancy-full/`) | 100 data sets near the SPX posterior, against the D1 reference | about 2 min |

Training started at commit `de81654`; the records name `aa9b67c`, the commit checked out when they were written. `misspecification_discrepancy.py` and `misspecification_study.py` are identical at both commits. The full-scale record could not run the D1 local test, because the D1 model stays on the machine that trained it; it ran here. Paths to the local payload directory are written as `<payload>` in the records.

## Summary

1. **The exact posterior now nests the i.i.d. model.** On the synthetic control, which has no discrepancy, PyMC under D2 puts $a$ at 2.1 basis points (90%: 1.1 to 5.2) instead of 12.5 under D1. Its Heston intervals are 1.0 to 1.8 times as wide as the exact i.i.d. posterior, against 1.1 to 5.4 times under D1. On SPX the two references agree: $\nu = 0.88$ (90%: 0.60 to 1.18) against 0.85, and $a = 246$ basis points against 253.
2. **The references pass the gates, or nearly.** The control reference passes ($\hat R \le 1.0043$, bulk ESS $\ge 1{,}065$, tail ESS $\ge 1{,}229$). The SPX reference has $\hat R \le 1.0087$ and bulk ESS $\ge 428$, but the tail ESS of $\log c$ is 372, short of 400. Under D1, $\hat R$ reached 1.033.
3. **The network's draws now respect the bounds of $\omega$.** On SPX no draw has $\omega$ outside $[0, 1]$ (D1: 57%), and 5.1% of the draws violate some prior bound (D1: 59%).
4. **On SPX the D2 network agrees with PyMC as well as D1 does.** The five Heston means are within 1.38 PyMC standard deviations ($\nu$), and the widths are 0.61 to 1.47 times PyMC's. The length scale is still not learned (6.0 standard deviations).
5. **On the control the network narrows but stays too wide.** Its Heston intervals are 2.0 to 9.4 times as wide as the exact i.i.d. posterior (D1 network: 3.2 to 15.6), and 2.1 to 5.3 times as wide as its own reference.
6. **Calibration on simulated data is worse for the Heston parameters.** On 300 holdouts the largest coverage error is 0.07 to 0.16 for the Heston parameters (D1: 0.03 to 0.12) and at most 0.033 for $c$, $a$, $\ell$ and $\omega$. Near the SPX posterior the two networks behave alike: 90% coverage is 0.67 to 0.95 for the Heston parameters and $c$, but 0.60 to 0.65 for $a$ and $\omega$, which both networks underestimate (D2 median errors $-1.9$ and $-2.8$ PyMC standard deviations).
7. **The length-scale gap is specific to SPX.** Near the SPX posterior the networks recover $\ell$ (90% coverage 0.83 for D1 and 0.90 for D2; median errors $-0.21$ and $-0.37$ standard deviations). On SPX itself their $\ell$ lies 6 PyMC standard deviations from PyMC's. The SPX misfit is therefore not exactly a draw from the squared-exponential discrepancy, which the predictive p-values of the discrepancy record (0.025 and 0.08) also suggest.
8. **On the known-truth benchmark D2 covers fewer true prices than D1.** It covers 74.2% (law A) and 81.1% (law B), against 78.5% and 87.9%; the shortfall is largest when the misfit is small ([benchmark record](../misspecification-benchmark/README.md)).

D2 fixes the prior and the bounds, and its references behave better. Its network does not yet reach the narrow posteriors that the prior now contains when the amplitude is small. On simulated data with little or no discrepancy this costs calibration; on SPX it changes nothing.

## Results

### 1. Posteriors on SPX and on the control

Medians and 90% intervals of the nine parameters. Grey: the notebook's exact posterior under i.i.d. noise with $c \in [0.5, 2]$; on SPX it pins $c$ at 2. Orange: D1, PyMC (thick) and network (thin). Blue: D2, PyMC (thick) and network (thin).

![Intervals](d2-figures/d2-intervals.png)

### 2. Calibration on simulated data

Left: the largest coverage error per parameter on 300 holdouts from each model's prior. Right: 90% coverage on 100 data sets simulated at PyMC posterior draws for SPX.

![Calibration](d2-figures/d2-calibration.png)

## Contents

| Path | Content |
| --- | --- |
| `references/D2-<case>/` | PyMC run record, initialization, diagnostics and thinned draws |
| `runs/D2-discrepancy-full/` | Training record, loss history, evaluation, stored draws and local test |
| `runs/D1-discrepancy-full/` | Local test of the full-scale D1 network |
| `results.json`, `d2-figures/` | The numbers and figures on this page |

The model and the full chains stay outside Git; their SHA-256 identities are in the training and reference records.
