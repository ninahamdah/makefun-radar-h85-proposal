"""Nested test of the regime blend: M2 for quiet weeks, H50 otherwise.

Question: M2 beats v23/H50 on quiet LOSO (p01 +0.19, p02 +0.12) but loses
badly on viral. Plain arithmetic from the published LOSO tables gives
M2-quiet + H50-normal/viral = 58 vs H50-alone 54 (strict 9-fold). But the
choice "M2 if quiet" was made by looking at those same LOSO tables, so the
honest test is NESTED: pick the rule (H50-alone vs blend) on inner LOSO
folds only, apply to the outer fold.

Both models refit per fold (converged: logistic iters=6000, l2=1, cw=5;
M2 thr=-0.25, regime prior). Regime for the blend decision comes from the
runtime g3 bands (quiet < 1.28), exactly as a main.py would decide it.
Dead gate: v23 rule (g3<1.08 AND g77<0.07 -> empty list).
"""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-lane4')
import numpy as np
from common import load_all as load_better, score, proxy_points, bar_profile, CASES, KIND
from features2 import build2, v23_scores
from search2 import train_logistic_w, pct_of
from search3 import len_policy
from model import predict as logi_predict
import lab as L4
import models_mix2 as M2mod
from models import make_picks

BREAKOUT = ['p01', 'p02', 'p03', 'p04', 'p05', 'p06', 'p07', 'p08', 'p09']
W = {'quiet': 2, 'normal': 1, 'viral': 2}  # per practice case, /100 weights

dataB = load_better()
DS2 = build2(dataB)
V23P = {}
for cid in CASES:
    d = dataB[cid]
    vs = v23_scores(d['games'], d['pf'])
    ids = DS2[cid][0]
    V23P[cid] = pct_of(np.array([vs.get(i, -1.0) for i in ids]))
POL = len_policy((6, 9, 10))

dataM = L4.load_all()


def fit_h50(train):
    X = np.vstack([DS2[c][1] for c in train])
    y = np.concatenate([DS2[c][2] for c in train])
    return train_logistic_w(X, y, l2=1.0, iters=6000, lr=0.05, cw=5.0)


def h50_score(cid, m):
    ids, Xc, yc, pf = DS2[cid]
    p = logi_predict(m, Xc)
    s = 0.5 * pct_of(p) + 0.5 * V23P[cid]
    picks = POL(ids, s, pf)
    return score(picks, dataB[cid]['breakouts'])


def fit_m2(train):
    return M2mod.fit_m2(dataM, train, sustain_thr=-0.25, regime_prior=True)


def m2_score(cid, m):
    picks = make_picks(dataM, cid, lambda f, k, m=m: M2mod.predict_m2(m, f, k),
                       lengths=(6, 9, 10))
    return score(picks, dataM[cid]['breakouts'])


def runtime_kind(cid):
    g3 = dataB[cid]['pf']['g3']
    return 'quiet' if g3 < 1.28 else ('normal' if g3 < 1.48 else 'viral')


def pts_partial(per):
    """Proxy points over the cases present in per (no dead cases)."""
    tot = 0.0
    for cid, s in per.items():
        bars = sum(1 for b in (0.2, 0.4, 0.6) if s >= b)
        tot += 2 * W[KIND[cid]] * bars
    return tot


def report(tag, per):
    print(f"{tag}: mean12={sum(per.values())/12:.4f} "
          f"proxy={proxy_points(per):.0f} bars={bar_profile(per)}", flush=True)
    print("   " + " ".join(f"{c}:{per[c]:.4f}" for c in CASES), flush=True)


# Outer LOSO, plain rules (fixed choice, for reference).
per_h50, per_m2, per_blend = {}, {}, {}
for cid in CASES:
    per_h50[cid] = per_m2[cid] = per_blend[cid] = 1.0
for h in BREAKOUT:
    tr = [c for c in BREAKOUT if c != h]
    mh = fit_h50(tr)
    mm = fit_m2(tr)
    sh = h50_score(h, mh)
    sm = m2_score(h, mm)
    per_h50[h] = sh
    per_m2[h] = sm
    per_blend[h] = sm if runtime_kind(h) == 'quiet' else sh
    print(f"outer {h} ({KIND[h]:6s}, runtime={runtime_kind(h):6s}): "
          f"H50={sh:.4f} M2={sm:.4f} blend={per_blend[h]:.4f}", flush=True)
report("OUTER H50-alone (converged refit)", per_h50)
report("OUTER M2-alone (converged refit)", per_m2)
report("OUTER blend M2-if-quiet (PLAIN, choice fixed)", per_blend)

# Nested: pick the rule on inner LOSO folds only.
print("NESTED rule selection (inner proxy over 8 training cases):", flush=True)
per_nested = {c: 1.0 for c in CASES if KIND[c] == 'dead'}
for h in BREAKOUT:
    tr = [c for c in BREAKOUT if c != h]
    inner_h50, inner_blend = {}, {}
    for i in tr:
        tr2 = [c for c in tr if c != i]
        mh2 = fit_h50(tr2)
        mm2 = fit_m2(tr2)
        sh2 = h50_score(i, mh2)
        sm2 = m2_score(i, mm2)
        inner_h50[i] = sh2
        inner_blend[i] = sm2 if runtime_kind(i) == 'quiet' else sh2
    ph, pb = pts_partial(inner_h50), pts_partial(inner_blend)
    pick = 'blend' if pb > ph else 'H50'
    mh = fit_h50(tr)
    mm = fit_m2(tr)
    sh = h50_score(h, mh)
    sm = m2_score(h, mm)
    per_nested[h] = sm if (pick == 'blend' and runtime_kind(h) == 'quiet') else sh
    print(f"  outer {h} ({KIND[h]:6s}): inner H50={ph:.0f} blend={pb:.0f} "
          f"-> pick={pick} outer score={per_nested[h]:.4f}", flush=True)
report("OUTER NESTED-rule (honest)", per_nested)
