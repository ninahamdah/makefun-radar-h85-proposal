"""lab-85 shared harness.

Baselines (all team-verified, from ~/workspace/makefun/radar-work/lab-better):
- v23 (locked): v23_true_picks reproduces the locked table exactly.
- HZ-blend (lam=0.6, true v23, lengths 6/8/10): LOSO 74, mean 0.6485.
- H50 (lab-better proposal): LOO 56 under the 12-fold protocol.

Protocols implemented here:
- FIT: everything fitted/selected on all 12 snapshots.
- LOSO-12: for each held-out snapshot, refit/select on the other 11.
- LOSO-9 (team's strict protocol): for each held-out BREAKOUT snapshot
  (p01-p09), refit/select on the other 8 breakout + all 3 dead snapshots;
  dead cases are scored with the full-fit model (their score depends only
  on the fixed dead-week gate). NOTE: for breakout cases the LOSO-9 and
  LOSO-12 training sets are identical by construction; the two protocols
  therefore coincide on p01-p09, and differ only in how dead cases are
  handled (which does not change any score, since the gate is a fixed rule).
  Both are reported so the team can compare directly.
- NESTED variants: discrete choices (lambda, list lengths, quiet cap)
  are re-selected per fold on the training cases only, so selection bias
  is priced in.

Proxy (team definition, common.proxy_points): expected hidden points /100.
"""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND, median

V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108, 'p05': 0.2574,
       'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333, 'p09': 0.5520,
       'p10': 1.0, 'p11': 1.0, 'p12': 1.0}
BO_CASES = ['p01','p02','p03','p04','p05','p06','p07','p08','p09']
DEAD_CASES = ['p10','p11','p12']

def regime(per):
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per[c] >= bar)/len(cs)
    q = 12*sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    n = 6*sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    v = 12*sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    d = 10.0*sum(1 for c in DEAD_CASES if per[c] >= 1.0)/len(DEAD_CASES)
    return (q, n, v, d)

def summarize(name, per, extra=''):
    mean12 = sum(per[c] for c in CASES)/12
    q, n, v, d = regime(per)
    print('%-34s mean=%.4f proxy=%d bars=%s q/n/v/d=%d/%d/%d/%d %s' % (
        name, mean12, proxy_points(per), bar_profile(per), q, n, v, d, extra))
    print('     per-case:', {c: round(per[c], 4) for c in CASES})
    regr = {c: round(per[c]-V23[c], 4) for c in CASES if per[c] < V23[c]-1e-9}
    if regr:
        print('     regressions vs v23:', regr)
    return per

def kind_of(pf):
    g3 = pf['g3']
    return 'quiet' if g3 < 1.28 else ('normal' if g3 < 1.48 else 'viral')

def k_for(pf, lengths):
    g3 = pf['g3']
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def picks_from_scores(ids, s, pf, lengths):
    """s: per-game score aligned with ids. Dead gate + fixed lengths."""
    if dead_gate(pf):
        return []
    order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
    k = k_for(pf, lengths)
    return [ids[i] for i in order[:k]]
