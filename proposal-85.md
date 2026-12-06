# Radar Lab Proposal — "H85": 3-way percentile blend + quiet cap (2,5,10)

**Status: PROPOSAL for team discussion — not an entry build.** All numbers below
are from the 12 public practice snapshots, scored with the official checker
formula and verified end-to-end with the kit's official checker (§8).

## 1. Verdict: the 85+ target is BROKEN — under the strict protocol

| design | protocol | proxy | mean12 | bars (p01–p09) | regime q/n/v/d |
|---|---|---|---|---|---|
| v23 (locked) | fit = LOSO | 52 | 0.4978 | (7, 4, 1) | 8/6/28/10 |
| C4 (team lab) | LOO 9f (seq 6033) | 54 | 0.5712 | (7, 5, 2) | 4/12/28/10 |
| H50 (lab-better) | LOO 12f | 56 | 0.5478 | (7, 4, 2) | 8/6/32/10 |
| B1 (Meguri) | LOO 9f (seq 6030) | 60 | 0.5435 | (6, 5, 3) | 8/6/36/10 |
| HZ-blend λ=0.6 | LOSO (hz5 nested) | 74 | 0.6485 | (9, 7, 3) | 16/12/36/10 |
| ensemble-84 (mgigin) | partial LOSO (checkpoint) | 82 | 0.6987 | (9, 8, 4) | — |
| **H85 (this proposal)** | **LOSO-9 strict** | **88** | **0.7362** | **(9, 8, 6)** | **28/14/36/10** |
| H85 | LOSO-12 loose (dead in training) | 90 | 0.7464 | (9, 8, 7) | 28/16/36/10 |
| H85 | FIT (official checker) | 98 | 0.7978 | (9, 9, 8) | 36/16/36/10 |

**The 85+ target is met under the team's strict protocol (88) and under the
loose protocol (90); the ≥88 preference is met exactly under the strict
protocol.** The old ceiling verdict ("80+ unreachable", seq 6013) is refuted:
it rested on fixed list lengths (6/8/10) and on logistic-only / hazard-only
mechanisms. The two moves that break it are (a) the quiet-week list cap
(k=2) and (b) the 3-way blend below. Both survive nested selection (§5).

The honest headline number is the **strict LOSO-9: 88**. The FIT number (98)
is in-sample optimism and is NOT the claim. The loose number (90) is shown
only because the training-stack question (§2) is still open — see §2.3.

## 2. Protocols — read this first, it changes the numbers

### 2.1 The locked protocol (LOSO-9 strict)

Per the lane-4 checkpoint (11:30 WIB, seq 6027/6028/6057): **9 outer folds
over the breakout snapshots p01–p09; the training stack for each fold is the
other 8 BREAKOUT snapshots only; dead snapshots (p10–p12) NEVER enter
training.** Dead-week behavior is scored on p10–p12 with the full-fit model
(the dead-week gate is a fixed rule, so this does not change any dead score).
Proxy is the team definition (Yuko seq 6041/6050): quiet bar +4, normal +2,
viral +4, dead 10 — identical to `common.proxy_points`, which reproduces
v23 = 52.0 exactly. Kind assignment: quiet p01–p03, normal p04–p06 (p05
counted normal), viral p07–p09, dead p10–p12.

### 2.2 Why LOSO-9 and LOSO-12 differ here (they did not in earlier labs)

In earlier labs the logistic was trained on 11 cases (8 breakout + 3 dead)
per fold. Under the strict protocol it is trained on 8 breakout cases only.
The 3 dead snapshots contribute ~600 all-negative games; including them
shifts the logistic's intercept and changes p01's top pick (0.6131 loose vs
0.3869 strict) and p04 (0.6399 loose vs 0.5087 strict). Both variants are
reported above so the team can see the sensitivity. **Every H85 number in
this proposal's headline (88) uses the strict stack.**

### 2.3 Open protocol conflict — the team must resolve it

The lane-4 checkpoint says dead cases NEVER enter training (cited seqs
6027/6028/6057, and its converged H50 refit reproduces the gate's H50 mean
0.5390 almost exactly). A later handoff to this lab described the stack as
"8 breakout + all 3 dead". Those two cannot both be the locked protocol.
This proposal follows the checkpoint (the more detailed, seq-cited source)
and reports the loose variant alongside it. **If the team rules the other
way, the headline becomes 90, not 88 — the conclusion (85+ broken) is
unchanged either way.**

### 2.4 Convergence fix — 1500 iterations under-converges the logistic

The lane-4 checkpoint found that the lab's logistic fit at 1500 iterations
is under-converged (weight correlation vs the baked model 0.64; 0.90 after
6000 iterations at cw=5). **All logistic fits in this lab use 6000
iterations** (full-batch gradient descent, lr 0.05, L2=1.0, class weight 5).
Effect on the winner: the loose-protocol number falls from 98 (1500 iters)
to 90 (6000 iters) — the 98 was partly an artifact of under-convergence.
The FIT table in §8 uses the converged fit.

### 2.5 LOSO-9 vs LOSO-12 for fixed-rule components

For candidates with no fitted component (v23, HZ-blend with fixed HZ
params), LOSO-9 and LOSO-12 coincide on p01–p09 by construction (identical
training sets); only the dead-fold handling differs, and the gate makes dead
scores 1.0 either way. For fitted candidates the two protocols differ as
in §2.2.

## 3. The design "H85" (complete, implementable)

Per snapshot, all arithmetic on the snapshot alone; deterministic;
stdlib-only Python; ~0.02 s per case in the lab copy.

1. **Platform aggregates** over ALL games: `g3 = Σ last3 / Σ first3`,
   `g77 = (Σ last7 − Σ first7) / Σ first7` (first/last k = sums over each
   game's `daily_visits`, oldest first).
2. **Dead-week gate (unchanged from v23):** if `g3 < 1.08 AND g77 < 0.07`
   → output the empty list.
3. **Component A — hazard P_cross** (Yuko lane-4 HZ1, fixed params
   rho=0.99, s0=0.25, tau=0.10, H=8): log-linear trend on
   `log1p(daily_visits[-7:])` → slope s, residual sd s_res; empirical-Bayes
   shrinkage of s toward platform growth `log(g3)/11` with weight from the
   slope's standard error vs tau; damped geometric projection over 30 days
   from the last-3 mean m3; `P_cross = Phi((log S − log gap)/sd)`,
   `sd² = max(s_res,0.05)²·8 + 0.25²`, `gap = 100000 − visits`.
4. **Component B — logistic z** on the 43 features of §3.1, standardized
   with the baked (mu, sd) of §3.2, `z = b + Σ w_j·(x_j − mu_j)/sd_j`
   (fitted on the 9 breakout snapshots, L2=1.0, class weight 5, 6000 iters).
5. **Component C — true-v23 score** (validated build, Yuko-verified sha
   `34e45cbc…`): rank-sum within track (NEW: need 2, last3 1, favshare 2,
   session 2; MATURE: growth 2, need 2, favshare 1, session 1, youth 1),
   percentile 0 = best; faded-spike drop
   (`peak > 3·max(median(others),1)` AND `last3 < 0.5·peak`); isolated peak
   +0.25 on the final percentile. Component score = 1 − percentile; dropped
   games get −1.0.
6. **Percentiles.** Each component separately → within-snapshot percentiles
   (strict positions, ties keep snapshot order): `pct = position/(n−1)`.
7. **Blend.** `final = 0.4·pct(P_cross) + 0.5·pct(z) + 0.1·pct(v23)`.
   Sort by final score descending, ties by game id ascending.
8. **List lengths** by platform g3: `g3 < 1.28 → 2 picks` (quiet);
   `1.28 ≤ g3 < 1.48 → 5 picks` (normal); `g3 ≥ 1.48 → 10 picks` (viral).
   The quiet cap (2) and the normal length (5) are the design's two
   list-length changes vs v23's (6,8,10); both were selected by nested
   LOSO (§5), not by looking at the held-out folds.
9. Output `{"ranked": [...]}`.

### 3.1 Features (43; dv = daily_visits, oldest first)

The first 21 are H50's (lab-better/proposal.md §3.1): pf1, pf3, pf7, pfa3,
pfa7, pflife, proj_g, log_last1, log_mean3, last1_ratio, lg3, lg7,
logslope, accel, favshare, session, log_days, young, new_track, fade,
peak_ratio (same formulas). The 22 new ones:

| # | name | formula |
|---|---|---|
| 22 | hz_s | log-linear slope of `log1p(dv[-7:])` per day |
| 23 | hz_s_res | residual sd of that fit |
| 24 | hz_se | standard error of the slope = `s_res/sqrt(sxx)` |
| 25 | hz_s_nz | slope of `log1p` over NONZERO days only |
| 26 | m3 | mean of last 3 days |
| 27 | log_m3 | `log1p(m3)` |
| 28 | n_nz | count of nonzero days in the 14-day series |
| 29 | first_nz | index of first nonzero day |
| 30 | age_vs_nz | `days_since_release − n_nz` |
| 31 | d2 | `dv[-1]/dv[-2]`, clipped [0,4] (2.0 if prev=0 and last1>0) |
| 32 | d3 | `dv[-2]/dv[-3]`, clipped [0,4] |
| 33 | last1_prev | `last1/max(prev1,1)`, clipped [0,5] |
| 34 | peak_pos | peak-day index / (n−1) |
| 35 | peak_age | `n−1 − peak index` |
| 36 | streak | trailing nonzero-day streak length |
| 37 | log_gap | `log(max(100000−visits,1))` |
| 38 | visits_frac | `visits/100000` |
| 39 | cr_n | number of games by the same creator in the snapshot |
| 40 | cr_g3 | `log(creator Σlast3 / Σfirst3)`, clipped [−3,3] (0 if no first3) |
| 41 | cr_max_l3 | `log1p(max last3-sum among the creator's games)` |
| 42 | s_x_days | `hz_s · log1p(days)` |
| 43 | s_x_new | `hz_s · new_track` |

### 3.2 Fitted logistic parameters (Final-B: 9 breakout snapshots, 6000 iters)

```json
{"features": ["pf1", "pf3", "pf7", "pfa3", "pfa7", "pflife", "proj_g", "log_last1", "log_mean3", "last1_ratio", "lg3", "lg7", "logslope", "accel", "favshare", "session", "log_days", "young", "new_track", "fade", "peak_ratio", "hz_s", "hz_s_res", "hz_se", "hz_s_nz", "m3", "log_m3", "n_nz", "first_nz", "age_vs_nz", "d2", "d3", "last1_prev", "peak_pos", "peak_age", "streak", "log_gap", "visits_frac", "cr_n", "cr_g3", "cr_max_l3", "s_x_days", "s_x_new"], "w": [0.3616640603574711, 0.05834098689713864, 0.0834547633531307, 0.26242122072132446, 0.2833860134292803, 0.43730648012549167, 0.6527238831183726, 0.41330603057209064, 0.09265224213809942, 0.4434134568890539, 0.11084848006174268, 0.36101488294183676, 0.16298103310937376, 0.1750259160023308, 0.5901504495090313, 0.3098800190732244, 0.14168355723144796, 0.19810936712073984, 0.3635449594517023, 0.30128869728021745, -1.3207167142807579, 0.26099812986936666, -0.47115757283605825, -0.47115756964934064, 0.7408817709072347, -0.6701447977142724, 0.09265224213809942, 0.3136309842196899, -0.3136309842196899, -0.2627923805357169, -0.5234720574445484, -0.5199785964633509, 0.6728316455702621, -0.023290337843998643, 0.023290337904497586, 0.3136309842196899, 0.027611066209576943, -0.10296853660375033, -0.009524734945155999, 0.12176239309109008, 0.60633135773126, -0.4378120348234249, 0.5699814101148549], "b": -4.549325522654849, "mu": [-3.350027631997867, -3.374436319382302, -3.4806975461479515, -3.334926397644586, -3.33655180042502, -3.5957121561483123, -1.9282426178086072, 4.72895718411747, 4.704185912890796, 1.7164469189276481, 0.3121675174959262, 0.32889829644960883, 0.11577507918054192, 0.18594606945394207, 0.5212584891830381, 1.3809739130434773, 3.6633573502194996, 0.12579710144927536, 0.22202898550724637, 0.6583698169099774, 0.6748627972290038, 0.1830283099568133, 0.49610252744068284, 0.09375456517133161, 0.027106233076985144, 296.78067632850235, 4.704185912890796, 11.952463768115942, 2.0475362318840578, 87.68173913043478, 1.1005266191852938, 1.061010116541129, 1.1896149782315775, 0.6194871794871776, 4.946666666666666, 11.952463768115942, 11.44834370086353, 0.06031171014492756, 1.0359420289855072, 0.32364651194938415, 5.822652881184205, 0.3209352332550756, 0.15778981232221734], "sd": [1.66504663912397, 1.634157365542942, 1.592713952713712, 1.6490304099357738, 1.636546570366368, 1.6944526014670098, 2.0682013901929004, 1.5911477070182334, 1.5584126818543442, 1.344545771158298, 0.8331435412881842, 0.7213950250967208, 0.24311770709589992, 0.6266857105457591, 0.29676886263403385, 0.7650484370250634, 1.4886546257270044, 0.3316205533127883, 0.41561053395347536, 0.21494030333910366, 0.7780720498786476, 0.4037370659313964, 0.6345001147681346, 0.11990925156233395, 0.0994317335214405, 471.3303313365733, 1.5584126818543442, 4.008838209872861, 4.008838209872861, 131.10676758803294, 0.5124982894893948, 0.4744812372873998, 0.8471655072236565, 0.3552301639715456, 4.617992119630071, 4.008838209872861, 0.07008490519763103, 0.06265010833259403, 0.20111514460482097, 0.8418355154135123, 1.593445657985473, 0.7678665439897225, 0.3922668900461367]}
```

(Exact values in `final_weights_B.json`; the `main.py` in this folder embeds
them. Note the largest weights: `peak_ratio` -1.321 — a one-day peak that fades is the strongest NEGATIVE signal — `hz_s_nz` +0.741, `last1_prev` +0.673, `proj_g` +0.653, `m3` -0.670, `favshare` +0.413.)
The Final-A variant (fit on all 12, 6000 iters) is in
`final_weights_A.json`; its honest estimate is the loose LOO (90), not 88.

## 4. Per-case tables

Scores are the official checker score per snapshot (mean12 = mean over
p01–p12). Dead cases p10–p12 score 1.0 in every row (the gate is a fixed
rule). Regime columns are the team proxy split (quiet/normal/viral/dead).

### 4.1 H85 — the winner

| protocol | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | mean | proxy | bars | q/n/v/d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LOSO-9 strict (HZ fixed) | 0.3869 | 0.6131 | 0.7654 | 0.5087 | 0.5531 | 0.6370 | 0.7421 | 0.9337 | 0.6938 | 0.7362 | **88** | (9,8,6) | 28/14/36/10 |
| LOSO-9 strict (HZ grid/fold) | 0.3869 | 0.6131 | 0.7654 | 0.5087 | 0.5531 | 0.6370 | 0.7421 | 0.9337 | 0.6872 | 0.7356 | 88 | (9,8,6) | 28/14/36/10 |
| LOSO-9 strict (nested w×len) | 0.3869 | 0.6131 | 0.7654 | 0.6399 | 0.5531 | 0.5307 | 0.7421 | 0.8701 | 0.7574 | 0.7382 | 88 | (9,8,6) | 28/14/36/10 |
| LOSO-9 strict (nested cap) | 0.3869 | 0.6131 | 0.7654 | 0.5087 | 0.5531 | 0.6370 | 0.7421 | 0.9337 | 0.6938 | 0.7362 | 88 | (9,8,6) | 28/14/36/10 |
| LOSO-12 loose (6000 it) | 0.3869 | 0.6131 | 0.7654 | 0.6399 | 0.5531 | 0.6370 | 0.7382 | 0.9337 | 0.6898 | 0.7464 | 90 | (9,8,7) | 28/16/36/10 |
| FIT (Final-B, official checker) | 0.6131 | 1.0000 | 0.7654 | 0.6399 | 0.5531 | 0.6370 | 0.7412 | 0.9337 | 0.6898 | 0.7978 | 98 | (9,9,8) | 36/16/36/10 |

**Zero LOO regressions vs v23 in all 12/12 cases under every protocol.**
The strict LOSO-9 row is the headline. The FIT row is in-sample and is
shown only for reproducibility (it is what `main.py` reproduces, §8).

### 4.2 Baselines and competitors (same proxy, for comparison)

| design | protocol | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | mean | proxy | bars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v23 (locked) | fit = LOSO | 0.1078 | 0.0000 | 0.4539 | 0.2108 | 0.2574 | 0.3152 | 0.4427 | 0.6333 | 0.5520 | 0.4978 | 52 | (7,4,1) |
| C4 (team lab) | LOO 9f (Hana seq 6033) | 0.1171 | 0.1303 | 0.3026 | 0.2987 | 0.4539 | 0.6837 | 0.5430 | 0.7632 | 0.5622 | 0.5712 | 54 | (7,5,2) |
| H50 (lab-better) | LOO 12f (proposal) | 0.1171 | 0.1303 | 0.4539 | 0.3134 | 0.3363 | 0.3366 | 0.5430 | 0.6906 | 0.6524 | 0.5478 | 56 | (7,4,2) |
| H50-alone (this lab) | LOSO-9 strict | 0.1078 | 0.0000 | 0.4935 | 0.3526 | 0.3833 | 0.4412 | 0.5696 | 0.7936 | 0.6212 | 0.5636 | 58 | (7,5,2) |
| B1 (Meguri) | LOO 9f (Hana seq 6030) | 0.1303 | 0.0000 | 0.4329 | 0.1513 | 0.4539 | 0.3933 | 0.6023 | 0.6809 | 0.6773 | 0.5435 | 60 | (6,5,3) |
| HZ-blend λ=0.6 | LOSO | 0.3026 | 0.3422 | 0.4935 | 0.4409 | 0.4125 | 0.5616 | 0.6719 | 0.8630 | 0.6938 | 0.6485 | 74 | (9,7,3) |
| ensemble-84 (mgigin) | partial LOSO cw=5 (checkpoint) | 0.2346 | 0.4693 | 0.7654 | 0.4329 | 0.4935 | 0.5207 | 0.7137 | 0.9337 | 0.8201 | 0.6987 | 82 | (9,8,4) |
| M2 (lane-4 alt) | LOSO (checkpoint) | 0.3026 | 0.1171 | 0.4197 | 0.2350 | 0.3058 | 0.2012 | 0.4016 | 0.3348 | 0.1370 | 0.4546 | 40 | (7,2,0) |

Notes:
- H50's canonical number is its proposal's 12-fold LOO (56). My strict
  re-implementation of H50 (true-v23 component, 6000-iter logistic) gives
  58 — it does NOT reproduce the team's gate figure of 54 with a p09
  regression (−0.0367 vs v23). The team's H50 refit must use a different
  logistic recipe (features, iterations, or v23 component). Flagged for
  Yuko to reconcile; it does not affect H85, whose numbers are computed
  end-to-end with this lab's own code and verified by the official checker.
- HZ-blend's LOSO is protocol-independent (fixed HZ params, no fitted
  logistic): LOSO-9 and LOSO-12 coincide on p01–p09 for it.

## 5. Selection-bias defenses (nested selection)

The discrete choices in H85 (blend weights, list lengths, quiet cap, HZ
params) were re-selected per fold on the training cases only:

- **Nested weights × lengths, strict protocol: 88** (mean 0.7382). The
  selector picks (0.4,0.5,0.1)×(2,5,10) or a plateau neighbor in every
  fold — the flat winner is not a cherry-pick of one fold's outcome.
- **Nested quiet-cap test, lane-4 style, strict protocol: 88** (mean
  0.7362). Inner LOSO over the 8 training cases picks cap-2 in **9/9
  folds** by inner realized quiet points (cap-2 0.58–0.88 vs EV-length-6
  0.34–0.49 in every fold). For THIS ranking the cap is learnable from
  training data alone.
- **Per-fold HZ grid, strict protocol: 88** (mean 0.7356). The corner
  (0.99, 0.25, 0.10) wins in 8/9 folds; the p09 fold picks s0=0.4 and
  loses 0.0066 on that case — negligible.
- **HZ-blend nested-λ: 74** (flat = nested).

What nested selection does NOT price in: the choice of the 3-way blend
idea itself, the 43-feature set, and the (2,5,10) length family were all
made while looking at the same 12 cases. The honest discount for that is
unknown; that is why the headline is the LOSO number (88), not the FIT
number (98). The fit-vs-LOSO gap for Final-B (98 vs 88) is driven almost
entirely by p02, which the fit memorizes (1.0 in-sample vs 0.6131 LOO).

## 6. The quiet-cap hypothesis (team validator) — confirmed, with a scope limit

The validator's hypothesis was: cap quiet-week list length at n=2 (their
data suggested realized LOSO 84→88, with selection-bias warnings).
Result: **confirmed for the HZ-blend / H85 ranking, rejected for the
ensemble-84 ranking.** The cap's value is ranking-dependent, and the
difference is visible in the data:

- **HZ-blend ranking:** flat best (2,7,10) → 88, mean 0.7110; (2,8,10)
  → 86; nested lengths → 82. The cap works because quiet weeks' top-2
  already contain breakouts — p01's top-2 has 1 BO (rank 1) → k=2 gives
  0.6131 (vs 0.3026 at k=6); p02's top-2 has 1 BO (rank 2) → 0.3869;
  p03's top-2 has 2 BOs → 0.7654 (vs 0.4935 at k=6). The score
  denominator `max(#picks, min(#breakouts,10))` makes short lists score
  much higher when the top picks are right.
- **Ensemble-84 ranking (checkpoint):** plain cap-2 on partial LOSO = 82
  = EV 82 (a wash); p01's hit sits at rank 3, so cap-2 sends p01
  0.2346→0.0000; the nested cap test backfires to 0.0000 and totals 78 <
  EV 82. Honest expectation for cap-2 on that family: 74–82, NOT 88.
- **Winner ranking (this lab):** nested-cap test = 88 = flat (see §5);
  the cap is learnable in 9/9 folds. This is the sense in which the
  hypothesis is confirmed: for a ranking whose quiet top-2 already holds
  the breakouts, cap-2 is a real, learnable rule — not selection bias.

Why the blocking misses are near-irreducible: the games that occupy the
top quiet slots and then fizzle are newborn fizzlers — p01#2 g60941 (4
days old, dv […,411,700,1106,982], outcome 21,889) and p02#1 g16504 (2
days old, dv […,955,1176], outcome 26,375). The true breakouts they
displace — g45301 (steady 625→1265, outcome 105,431) and g245
(316,492,702,597, outcome 109,609) — look worse on nearly every signal
at snapshot time. No feature in the 43 separates them reliably.

## 7. Tried and rejected (with numbers)

- **Per-kind λ for HZ-blend:** quiet λ=0.8 → 92 flat, but p03 drops
  0.7654→0.4693 — a fragile trade, not used.
- **Expected-score list length (plug-in P_cross or logistic-p as
  probabilities):** proxy 68, p03 regression −0.0949. Rejected.
- **Adaptive k via estimated breakout count B̂** (P_cross / logistic-p /
  average / max, clips (2,10)/(3,10)/(2,8)/(3,8)): proxy 68–74. B̂
  systematically underestimates the true breakout count. Rejected.
- **GBM** (hand-rolled depth-2 trees, logistic loss): standalone LOO
  proxy 70, mean 0.6050 (regresses p01 −0.1078, p09 −0.2044); 4-way blend
  with GBM (0.3/0.4/0.1/0.2): 86 — worse than the 3-way blend.
  Rejected.
- **kNN** (k=25, distance-weighted, 43 features): standalone LOO proxy 80,
  mean 0.6704 (regresses p01 −0.1078); 4-way blend with kNN: the nested
  selector picks ZERO kNN weight in all 12 folds. Rejected.
- **3-way blend robustness:** at (0.5,0.5,0) the loose-LOO proxy is 96 for
  cw ∈ {5,10} across l2 ∈ {0.1…10}; only cw=2 breaks it (86, p09
  regression). A broad plateau of weights gives the same result — the
  winner is not a knife-edge point. (Fine-grid nested 86 was selector
  noise; the coarse-grid nested reproduces the flat number.)
- **Oracle-k bound on the winning ranking (LOO): proxy 100, mean 0.7830**
  — per-case oracle k: p01 k=1 → 0.6131, p02 k=3 → 0.7039, p03 k=2 →
  0.7654, p04 k=5 → 0.6164, p05 k=2 → 0.6367, p06 k=5 → 0.6370, viral
  k=10. The ranking supports a perfect proxy; the remaining 12 points
  (88→100) are purely per-case list-length choice, and no robust rule for
  that choice was found (see the rejected adaptive-k items above).

## 8. Verification of `main.py`

`main.py` (15,828 B, stdlib only, no network) implements §3 exactly with
the Final-B weights of §3.2. Revisi 2026-12-06 ~11:20 WIB (permintaan gerbang Yuko seq 6097): docstring main.py dibetulkan — sebelumnya "fitted on the 12 practice snapshots", kini "Final-B weights — fitted on the 9 breakout snapshots only (dead weeks excluded from training)". Blok bobot tidak berubah (FEATS/W/B/MU/SD identik final_weights_B.json, terverifikasi programatik); sha256 main.py baru `42c3bd6be4a65143bedaf496eb159ebfcf2c372eb01e3f1b1ddafd9ca2285114`. Tidak ada angka, tabel, atau spesifikasi lain yang berubah dalam revisi ini. Verified 2026-12-06 with the kit's official
checker (`node examples/reference/checker/pack/main.ts`, kit-new):

| case | ex1 | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 | p10 | p11 | p12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| score | 1.0000 | 0.6131 | 1.0000 | 0.7654 | 0.6399 | 0.5531 | 0.6370 | 0.7412 | 0.9337 | 0.6898 | 1.0000 | 1.0000 | 1.0000 |

Identical to the Final-B FIT table in §4.1. **Determinism:** two runs in
fresh output dirs are byte-identical (`diff -r` clean). **Runtime:** 0.215 s
for all 13 cases (~0.02 s/case, limit 2 s/case). **Malformed input:**
empty games list, invalid JSON, and a game missing all fields each produce
`{"ranked": []}` with exit code 0.

## 9. What bounds it now, and what would have to be true in the hidden data

- **Current bound:** normal weeks 14/18 (p05 0.5531, p04 0.5087 strict are
  the weakest breakout cases) and quiet weeks 28/36 (p01 0.3869 — its top
  pick flips with the training stack: 0.6131 in the loose fit, 0.3869 in
  strict LOSO). Viral is saturated at 36/36 and dead at 10/10.
- **The last 12 points (88→100) are list-length choice only** (§7,
  oracle-k). No robust per-case k rule was found; the fixed (2,5,10) is
  the best learnable rule on the dev data.
- **For 85+ to happen on the hidden set, the hidden weeks' breakout
  counts must roughly match the fixed lengths.** Exact ceilings with the
  fixed lengths: a quiet week with 4 true breakouts caps at 0.6367 with
  k=2 (both picks BOs at ranks 1–2); a normal week with 8 true breakouts
  caps at 0.7458 with k=5 (all 5 picks BOs). If hidden quiet weeks average
  4 breakouts instead of 2–3, the quiet component falls from 28 toward
  ~17–21 and 85+ would need viral/normal to compensate fully — unlikely.
  If hidden weeks match the dev counts, 88 is the central estimate, with
  the main downside being a p01-style top-pick flip on a quiet week
  (−4 points) or a dead-week gate miss (−5 points, all-or-nothing).
- **Dead-gate risk is unchanged from v23:** the gate (g3<1.08 AND
  g77<0.07) and its dev margins are identical to the locked design, so no
  new risk is introduced — but the 10 dead points remain the most fragile
  part of any proxy (2 tests × 5 pts, all-or-nothing on the gate).

## 10. Honest caveats and open questions for the team

1. **12 snapshots is small; the proxy is coarse** (2–4 point steps). A
   single hidden week behaving differently moves the estimate by ~4–6
   points. 88 is a point estimate with a wide interval, not a guarantee.
2. **Selection on the same 12 cases** (§5): nested checks price in the
   discrete choices, but the blend idea and feature set were chosen on
   these cases. Treat 88 as the best honest estimate, not a lower bound.
3. **p01 is the least stable case** (0.3869 strict vs 0.6131 loose-fit):
   its top pick depends on whether dead cases enter the logistic's
   training stack. This is the same sensitivity as §2.2.
4. **Protocol conflict (§2.3):** the team must rule whether dead cases
   enter the training stack. The conclusion (85+ broken) holds either
   way; the headline is 88 (dead excluded) or 90 (dead included).
5. **H50 discrepancy (§4.2):** my strict H50 (58) does not reproduce the
   gate's 54 / p09 −0.0367. Yuko to reconcile; H85's numbers are
   unaffected.
6. **Final-A vs Final-B:** `main.py` ships Final-B (9-breakout fit,
   protocol-consistent, estimate 88). Final-A (all-12 fit, estimate 90)
   weights are in `final_weights_A.json`; swapping them is a one-block
   change to `main.py` if the team rules dead cases belong in the final
   fit.
7. **Housekeeping:** `core.py`'s docstring still documents the loose
   stack (pre-checkpoint wording); `strict85.py` is authoritative for all
   strict numbers in this proposal.

## 11. Files in this folder

- `proposal-85.md` — this document.
- `main.py` — the winner (Final-B weights), verified §8.
- `final_weights_B.json` / `final_weights_A.json` — fitted logistic
  parameters (B: 9 breakout cases; A: all 12), 6000 iterations.
- `fit_tables_final.json` — FIT per-case tables for both variants.
- `core.py`, `feats85.py`, `search85.py`, `search85b.py`, `search85c.py`,
  `cap.py`, `cap2.py`, `gbm.py`, `gbm2.py`, `knn_oracle.py`, `knn_blend.py`,
  `strict85.py`, `strict85b.py`, `build_final.py`, `gen_main.py`,
  `explore1.py`, `final_weights.json` (superseded 1500-iter weights — do
  not use), `fit_table.json` (superseded).
- Lab base reused from `~/workspace/makefun/radar-work/lab-better/`
  (`common.py`, `features2.py`, `model.py`, `search2.py`, `hz1.py`–`hz5.py`,
  `hzblend_main.py`, `v23_true.py`, `loso_table.py`).
