"""STRICT team protocol (seq 6027/6028/6057, checkpoint lane 4):
- LOSO-9 over breakout cases p01-p09 ONLY; training stack = the other 8
  BREAKOUT cases; dead cases NEVER enter training.
- Logistic refit per fold with 6000 iterations (1500 was under-converged).
- HZ params grid-selected per fold on the 8 training breakout cases.
- Dead cases scored with the full-fit model (gate is a fixed rule -> 1.0).
Sanity target: H50-alone under this protocol should land ~52-54 (gate 0.5390).
"""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
import numpy as np
from core import *
from hz1 import prep_case, pcross, V23, H_FIXED
from v23_true import v23_true_scores
from search2 import train_logistic_w
from feats85 import rich_features, FEAT85

BO = ['p01','p02','p03','p04','p05','p06','p07','p08','p09']
GRID = [(rho, s0, tau) for rho in (0.95, 0.97, 0.99)
        for s0 in (0.25, 0.4, 0.6) for tau in (0.05, 0.1, 0.2)]

def build_strict():
    data = load_all()
    out = {}
    for cid in CASES:
        d = data[cid]
        prep = prep_case(d['games'], d['pf'])
        rf = rich_features(d['games'], d['pf'])
        ids = [r['id'] for r in prep['rows']]
        X = np.array([[rf[i][k] for k in FEAT85] for i in ids], float)
        y = np.array([1.0 if i in set(d['breakouts']) else 0.0 for i in ids])
        out[cid] = {'ids': ids, 'X': X, 'y': y, 'prep': prep,
                    'pf': d['pf'], 'bo': d['breakouts'], 'games': d['games']}
    return out

def hz_scores(out, cid, params):
    prep = out[cid]['prep']
    for r in prep['rows']:
        r['g_plat'] = prep['g_plat']
    return {r['id']: pcross(r, *params, H_FIXED) for r in prep['rows']}

def logi_z(out, cid, model):
    w, b, mu, sd = model
    Xs = (out[cid]['X'] - mu)/sd
    return Xs @ w + b

def pct(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n <= 1: return np.full(n, 0.5)
    order = np.argsort(v, kind='stable')
    r = np.empty(n); r[order] = np.arange(n)/(n-1)
    return r

def blend(out, cid, hz, z, w):
    ids = out[cid]['ids']
    vs = v23_true_scores(out[cid]['games'])
    ph = pct([hz[i] for i in ids])
    pl = pct(z)
    pv = pct([vs.get(i, -1.0) for i in ids])
    return w[0]*ph + w[1]*pl + w[2]*pv

def picks(out, cid, s, lengths):
    ids = out[cid]['ids']
    return score(picks_from_scores(ids, list(s), out[cid]['pf'], lengths), out[cid]['bo'])

def fit_log(out, train_cases, iters=6000):
    X = np.vstack([out[c]['X'] for c in train_cases])
    y = np.concatenate([out[c]['y'] for c in train_cases])
    return train_logistic_w(X, y, l2=1.0, cw=5.0, iters=iters)

def main():
    out = build_strict()
    # --- sanity: H50-alone under strict protocol ---
    print('== H50-alone (logi + true-v23, lam=0.5, len 6/9/10), STRICT LOSO-9 ==')
    per = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        m = fit_log(out, tr)
        z = logi_z(out, cid, m)
        s = blend(out, cid, {i: 0.0 for i in out[cid]['ids']}, z, (0.0, 0.5, 0.5))
        # blend() with hz=0 gives pct of zeros (ties -> order) -- wrong; do it directly:
        ids = out[cid]['ids']
        vs = v23_true_scores(out[cid]['games'])
        pl = pct(z); pv = pct([vs.get(i, -1.0) for i in ids])
        s = 0.5*pl + 0.5*pv
        per[cid] = picks(out, cid, s, (6, 9, 10))
    for c in ('p10','p11','p12'): per[c] = 1.0
    summarize('H50-alone STRICT LOSO-9', per)
    # --- winner under strict protocol ---
    print('== WINNER (0.4,0.5,0.1) x len (2,5,10), STRICT LOSO-9 ==')
    # per-fold HZ grid selection on the 8 training breakout cases
    per_w, chosen = {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        # select HZ params on training mean (using HZ-only ranking for speed? no:
        # select on the full blend with the fold's logistic)
        m = fit_log(out, tr)
        best, best_m = None, -1
        for params in GRID:
            tot = 0.0
            for c in tr:
                hz = hz_scores(out, c, params)
                z = logi_z(out, c, m)
                s = blend(out, c, hz, z, (0.4, 0.5, 0.1))
                tot += picks(out, c, s, (2, 5, 10))
            tot /= len(tr)
            if tot > best_m: best_m, best = tot, params
        chosen[cid] = best
        hz = hz_scores(out, cid, best)
        z = logi_z(out, cid, m)
        s = blend(out, cid, hz, z, (0.4, 0.5, 0.1))
        per_w[cid] = picks(out, cid, s, (2, 5, 10))
    for c in ('p10','p11','p12'): per_w[c] = 1.0
    print('  HZ params/fold:', chosen)
    summarize('WINNER STRICT LOSO-9 (per-fold HZ grid)', per_w)
    # same but HZ params FIXED at the known corner
    print('== WINNER, HZ params FIXED (0.99,0.25,0.1), STRICT LOSO-9 ==')
    per_f = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        m = fit_log(out, tr)
        hz = hz_scores(out, cid, (0.99, 0.25, 0.1))
        z = logi_z(out, cid, m)
        s = blend(out, cid, hz, z, (0.4, 0.5, 0.1))
        per_f[cid] = picks(out, cid, s, (2, 5, 10))
    for c in ('p10','p11','p12'): per_f[c] = 1.0
    summarize('WINNER STRICT LOSO-9 (HZ fixed)', per_f)
    # --- nested (weights x lengths) under strict protocol ---
    print('== NESTED (w x len) STRICT ==')
    WGRID = [(0.4,0.5,0.1),(0.5,0.5,0.0),(0.6,0.4,0.0),(0.45,0.45,0.1),(0.5,0.3,0.2)]
    LENS = [(2,5,10),(2,7,10),(3,7,10),(2,8,10)]
    nest = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        m = fit_log(out, tr)
        best, best_m = None, -1
        for w in WGRID:
            for L in LENS:
                tot = 0.0
                for c in tr:
                    hz = hz_scores(out, c, (0.99, 0.25, 0.1))
                    z = logi_z(out, c, m)
                    s = blend(out, c, hz, z, w)
                    tot += picks(out, c, s, L)
                tot /= len(tr)
                if tot > best_m: best_m, best = tot, (w, L)
        nest[cid] = picks(out, cid, blend(out, cid, hz_scores(out, cid, (0.99, 0.25, 0.1)),
                                          logi_z(out, cid, m), best[0]), best[1])
        print('  hold %s -> %s train-mean=%.4f -> %.4f' % (cid, best, best_m, nest[cid]))
    for c in ('p10','p11','p12'): nest[c] = 1.0
    summarize('WINNER NESTED (w x len) STRICT', nest)

if __name__ == '__main__':
    main()
