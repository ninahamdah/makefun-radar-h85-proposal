# H85 — Undervisited Radar proposal (85+ lane)

3-way percentile blend: `0.4 * pct(P_cross hazard) + 0.5 * pct(logistic z, 43 features)
+ 0.1 * pct(v23_true)`, dead-week gate `g3 < 1.08 and g77 < 0.07 -> empty list`,
list lengths quiet 2 / normal 5 / viral 10 by platform g3.

**Headline (team strict protocol, LOSO-9, dead excluded from training): 88**
(mean 0.7362, bars 9/8/6, zero regressions vs v23 in 12/12 cases).
Loose protocol (dead in training): 90. FIT in-sample: 98 — not the claim.

**Status: CLAIM RECORDED, NOT YET PASSED.** Gate (Yuko) re-runs independently
from these raw files before any verdict. No submit from this repo.

## Files

| file | bytes | sha256 |
|---|---|---|
| `proposal-85.md` | 25,608 | `e15a777d478e2cd4e6cf0e307671cdb26272da7037fbcd56501f397ff458a155` |
| `main.py` | 15,669 | `81a993364b67473fa91ce74f9e247ed5f9f6de9551ab419dd24975de692446b9` |
| `final_weights_B.json` | 3,481 | `0ca2d951a68b92e578c9eff2921c3c58d45a4b33420fc30fc184d726748b17a6` |
| `final_weights_A.json` | 3,480 | `cda1b23acbed0299b5ad213b2f0537d8183202b735359b785d8b60a7df6bc092` |
| `fit_tables_final.json` | 593 | `ebe34db80916823065b5a8408f8b94cd9d77b841c23f9163cfa71143ecd778da` |
| `harness/` | — | lab harness, see `harness/README.md` |

`main.py` ships **Final-B** weights (9-breakout fit, protocol-consistent,
estimate 88). Its `W`/`b`/`mu`/`sd`/`features` blocks are byte-identical to
`final_weights_B.json` (verified programmatically). Final-A (all-12 fit,
estimate 90) is a sensitivity variant only — not the headline, not the entry.
Note: the `main.py` docstring says "fitted on the 12 practice snapshots";
that wording is loose — the embedded weights are verifiably Final-B.

## Verify `main.py` (kit's official checker)

From the kit root (`kit-new`):

```
node examples/reference/checker/pack/main.ts <input> <expected> <output>
```

FIT scores reproduced exactly (proposal §8): ex1 1.0000, p01 0.6131,
p02 1.0000, p03 0.7654, p04 0.6399, p05 0.5531, p06 0.6370, p07 0.7412,
p08 0.9337, p09 0.6898, p10–p12 1.0000. Deterministic (two runs byte-identical);
~0.02 s/case; malformed input yields `{"ranked": []}` with exit code 0.
Stdlib only, no network.
