# Known-truth benchmark, 30 November 2026: run record

This record is the known-truth benchmark of [`lab/plans/MISSPECIFICATION-PLAN.md`](../../../../plans/MISSPECIFICATION-PLAN.md). The SPX quotes have no ground truth, so the study's comparisons there are with PyMC under each assumed model. This benchmark draws option surfaces from Heston with Kou double-exponential jumps, which Heston cannot reproduce, on the same 63-quote grid and with quote noise of known size. The four full-scale networks are applied to them, and because the noiseless prices are known, the record measures whether each network's intervals cover the truth. All code is in [`scripts/misspecification_benchmark.py`](../../../../scripts/misspecification_benchmark.py). Nothing here is an acceptance claim.

## Design

- **Two jump laws, 60 data sets each.** The Heston parameters are uniform inside the networks' prior box: $v_0 \in [0.015, 0.05]$, $\kappa \in [1, 6]$, $\theta \in [0.02, 0.08]$, $\nu \in [0.8, 2.5]$, $\rho \in [-0.85, -0.5]$. The jump parameters are uniform on the ranges below; the noise multiplier $c$ is uniform on $[0.4, 1]$, and $y = P_{\text{SVJ}} + c\, b \odot \varepsilon$.

  | Law | Evidence | Jumps a year | Probability up | Mean upward log-jump | Mean downward log-jump |
  | --- | --- | --- | --- | --- | --- |
  | A, frequent moderate jumps | this folder | 0.3 to 2.5 | 0.1 to 0.4 | 0.02 to 0.05 | 0.04 to 0.125 |
  | B, rare crashes | [`../misspecification-benchmark-crash/`](../misspecification-benchmark-crash/) | 0.05 to 0.2 | 0.6 to 0.9 | 0.033 to 0.067 | 0.4 to 1.0 |

  Law B was added after the [model expansion](../misspecification-expansion/README.md) found that the jump fit to SPX has rare, large downward jumps (0.029 a year, mean log size 0.85).
- **Pricer.** The tutorial's control-variate Fourier pricer with 4,096 nodes and cutoff 800. Doubling both changes the prices by at most 0.005 half-spreads (five checks per law).
- **Pseudo-true parameter.** $\vartheta^*$ is the weighted least-squares fit of Heston to the noiseless surface, inside the prior box.
- **Networks.** The full-scale notebook recipe (A1, $c \le 2$), i.i.d. noise with $c \le 30$ (A5), the GP discrepancy (D1) and the revised discrepancy prior ([D2](../misspecification-d2/README.md)). Each network gives 1,000 posterior draws per data set.
- **Metrics.** The share of data sets whose $\vartheta^*$ lies in the central 90% interval. The share of quotes whose true noiseless price lies in the 90% interval of the predicted signal: $P(\vartheta)$ for the i.i.d. networks, and $P(\vartheta) + \delta$ for the discrepancy networks, with $\delta$ drawn from its Gaussian conditional given the data (100 draws). The RMS error of the mean predicted signal, and the posterior median of $c$.

## Summary

1. **The benchmark misfit resembles the SPX misfit.** The best Heston surfaces miss the noiseless prices by 2.0 to 20.8 half-spreads RMS under law A and 3.0 to 21.7 under law B (5% to 95%); the lag-1 residual correlation is 0.30 to 0.69 and 0.36 to 0.63. SPX has 13.4 and 0.56.
2. **The i.i.d. networks cannot recover the prices.** Their predicted signal is $P(\vartheta)$, so its error grows with the misfit: the median error is 6.8 to 11.8 half-spreads, and their 90% intervals cover 21% to 31% of the true prices.
3. **The discrepancy networks recover the prices.** D1 has a median error of 1.5 (law A) and 2.8 (law B) half-spreads and covers 78.5% and 87.9% of the true prices. D2 covers 74.2% and 81.1%. Their coverage does not fall as the misfit grows.
4. **The least-squares noise level measures the misfit, not the noise.** It ranges from 1.7 to 30.9 while the true $c$ lies between 0.4 and 1. The i.i.d. networks put $c$ 1.4 to 2.4 times too high (A5 up to 9.6); the discrepancy networks put it within 2% to 11% of the truth at the median.
5. **Coverage of $\vartheta^*$ is mostly better with a discrepancy term but stays below nominal.** Over the five parameters and both laws it is 18% to 98% for D1 and 40% to 95% for D2, against 3% to 85% for the i.i.d. networks. The weakest parameter of the discrepancy networks is $\nu$ under law B (18% and 40%). The closest Heston parameter depends on the assumed noise model, and $\vartheta^*$ is the closest one under i.i.d. noise, so this is the weaker test.

## Results

| Law | Network | True prices in the 90% interval | Median RMS error of the predicted prices (half-spreads) | Median interval width (half-spreads) | $\vartheta^*$ in the 90% interval ($v_0$, $\kappa$, $\theta$, $\nu$, $\rho$) | Median of $c$ / true $c$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | notebook recipe (A1) | 31.2% | 11.8 | 4.6 | 68%, 32%, 30%, 25%, 12% | 2.37 |
| A | i.i.d., $c \le 30$ (A5) | 24.6% | 8.9 | 3.5 | 80%, 40%, 48%, 58%, 85% | 2.13 |
| A | GP discrepancy (D1) | 78.5% | 1.5 | 3.2 | 88%, 67%, 50%, 70%, 80% | 0.95 |
| A | revised prior (D2) | 74.2% | 2.1 | 3.8 | 95%, 72%, 60%, 75%, 82% | 1.02 |
| B | notebook recipe (A1) | 22.3% | 8.1 | 3.0 | 37%, 42%, 35%, 38%, 3% | 1.71 |
| B | i.i.d., $c \le 30$ (A5) | 21.0% | 6.8 | 2.6 | 73%, 47%, 57%, 55%, 47% | 1.44 |
| B | GP discrepancy (D1) | 87.9% | 2.8 | 7.8 | 98%, 82%, 62%, 18%, 95% | 1.06 |
| B | revised prior (D2) | 81.1% | 2.5 | 5.4 | 93%, 87%, 80%, 40%, 93% | 1.11 |

Price coverage by tercile of the misfit (smallest to largest): under law A, D1 76%, 78%, 81% and D2 65%, 76%, 82%; under law B, D1 85%, 86%, 93% and D2 75%, 77%, 91%. The i.i.d. networks stay between 15% and 46% in every tercile.

### 1. The misfit (law A)

Left: the size of the misfit. Middle: its structure. Right: the least-squares noise level against the true $c$.

![Benchmark misfit](benchmark-figures/benchmark-misfit.png)

### 2. Coverage (law A)

![Benchmark coverage](benchmark-figures/benchmark-coverage.png)

### 3. Per data set (law A)

Left: price coverage per data set against the size of the misfit, with tercile means. Middle: the error of the predicted prices; the i.i.d. networks lie on or above the line where the error equals the misfit. Right: the recovered noise level.

![Per data set, law A](benchmark-figures/benchmark-by-dataset.png)

The same three figures for law B are in [`../misspecification-benchmark-crash/benchmark-figures/`](../misspecification-benchmark-crash/benchmark-figures/).

![Per data set, law B](../misspecification-benchmark-crash/benchmark-figures/benchmark-by-dataset.png)

## How it ran

The jobs ran on the MacBook Pro through [`scripts/misspecification_queue.sh`](../../../../scripts/misspecification_queue.sh), with the locked `core-reference` environment. Law A was simulated at `de81654` in 58 s; its first evaluation failed on a pickling detail fixed in `80d9bc9`, and A1, A5 and D1 were evaluated at that commit. Law B was simulated and evaluated at `aa9b67c` in 63 s. D2 was evaluated on both laws at `aa9b67c`; the report at `aa9b67c` drew the figures and `results.json`. Each evaluation took 103 to 139 s. The benchmark arrays used for the evaluations are copied in `benchmark-data.npz`; the payload copies stay outside Git, with their SHA-256 in `benchmark.json`. Paths to the local payload directory are written as `<payload>` in the records.

## Limitations

- Each law has 60 data sets, so a coverage share has a standard error of a few percentage points.
- Both laws are Kou jumps on top of Heston. A misfit of another kind, such as rough volatility, is not covered here.
- Price coverage is computed per quote and averaged over quotes and data sets; quotes within a data set are correlated.

## Contents

| Path | Content |
| --- | --- |
| `benchmark.json` | The law, the pricer check, timing and summary statistics of the misfit |
| `benchmark-data.npz` | The 60 data sets: Heston and jump parameters, $c$, noiseless prices, observations, $\vartheta^*$, misfit, $c_{LS}$ and lag-1 |
| `evaluations/<network>.json`, `.npz` | Per network: coverage, errors, per-data-set price coverage and error, posterior summaries |
| `results.json`, `benchmark-figures/` | The numbers and figures on this page |
