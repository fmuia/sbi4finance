# Known-truth benchmark, law B (rare crashes), 30 November 2026

This folder holds law B of the known-truth benchmark: Heston with Kou jumps that are rare and large on the downside (0.05 to 0.2 jumps a year, 60% to 90% of them upward, mean upward log-jump 0.033 to 0.067, mean downward log-jump 0.4 to 1.0). The law was chosen after the [model expansion](../misspecification-expansion/README.md) found that the jump fit to the SPX quotes has rare, large downward jumps. The design, the results for both laws and their reading are in the [benchmark record](../misspecification-benchmark/README.md).

It was run from `lab/` with:

```sh
S="pixi run --locked -e core-reference python scripts/misspecification_benchmark.py"
E=evidence/pilot-results/2026-11-30/misspecification-benchmark-crash
$S simulate --count 60 --jump-ranges 0.05,0.2,0.6,0.9,15,30,1,2.5 --payload <payload>/benchmark-crash --evidence $E
$S evaluate --model <model directory> --kind iid --prior narrow --name A1-notebook-recipe --evidence $E   # likewise A5, D1, D2
$S report --evidence $E
```

| Network | True prices in the 90% interval | Median RMS error of the predicted prices (half-spreads) |
| --- | --- | --- |
| notebook recipe (A1) | 22.3% | 8.1 |
| i.i.d., $c \le 30$ (A5) | 21.0% | 6.8 |
| GP discrepancy (D1) | 87.9% | 2.8 |
| revised prior (D2) | 81.1% | 2.5 |

![Per data set](benchmark-figures/benchmark-by-dataset.png)
