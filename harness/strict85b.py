"""Disentangle: loose protocol (dead in training) with 6000-iter logistic.
Plus the lane-4-style nested cap test for the winner under the strict protocol.
"""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
import numpy as np
from core import *
from strict85 import build_strict, hz_scores, logi_z, pct, blend, picks, fit_log, BO
from search2 import train_logistic_w

def main():
    out = build_strict()
    # --- 1. loose protocol, 6000 iters ---
    print('== WINNER, LOOSE protocol (dead in training), 6000 iters ==')
    per = {}
    for cid in CASES:
        tr = [c for c in CASES if c != cid]
        X = np.vstack([out[c]['X'] for c in tr]); y = np.concatenate([out[c]['y'] for c in tr])
        m = train_logistic_w(X, y, l2=1.0, cw=5.0, iters=6000)
        hz = hz_scores(out, cid, (0.99, 0.25, 0.1))
        z = logi_z(out, cid, m)
        s = blend(out, cid, hz, z, (0.4, 0.5, 0.1))
        per[cid] = picks(out, cid, s, (2, 5, 10))
    summarize('WINNER LOOSE-12 (6000 iters)', per)
    # --- 2. nested cap test, lane-4 style, strict protocol ---
    print('== NESTED cap test (inner LOSO over 8 training cases, pick by inner quiet pts) ==')
    def inner_scores(train_cases, cap):
        # inner LOSO: for each case in train_cases, refit logistic on the other 7
        # breakout cases; HZ fixed; lengths (cap,5,10)
        tot_q = 0.0; n_q = 0
        for c in train_cases:
            tr2 = [x for x in train_cases if x != c]
            m = fit_log(out, tr2)
            hz = hz_scores(out, c, (0.99, 0.25, 0.1))
            z = logi_z(out, c, m)
            s = blend(out, c, hz, z, (0.4, 0.5, 0.1))
            sc = picks(out, c, s, (cap, 5, 10))
            if KIND[c] == 'quiet':
                tot_q += sc; n_q += 1
        return tot_q/max(n_q, 1)
    nest = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        vals = {}
        for cap, name in ((6, 'EV'), (2, 'cap2'), (3, 'cap3')):
            vals[name] = inner_scores(tr, cap)
        # tie -> EV (principled default, per checkpoint)
        best = max(vals, key=lambda k: (vals[k], 1 if k == 'EV' else 0))
        cap = {'EV': 6, 'cap2': 2, 'cap3': 3}[best]
        m = fit_log(out, tr)
        hz = hz_scores(out, cid, (0.99, 0.25, 0.1))
        z = logi_z(out, cid, m)
        s = blend(out, cid, hz, z, (0.4, 0.5, 0.1))
        nest[cid] = picks(out, cid, s, (cap, 5, 10))
        print('  hold %s inner quiet pts EV=%.3f cap2=%.3f cap3=%.3f -> %s (k=%d) -> %.4f' % (
            cid, vals['EV'], vals['cap2'], vals['cap3'], best, cap, nest[cid]))
    for c in ('p10','p11','p12'): nest[c] = 1.0
    summarize('WINNER NESTED-cap (lane-4 style) STRICT', nest)

if __name__ == '__main__':
    main()
