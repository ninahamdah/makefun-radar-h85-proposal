"""Broader search: logistic variants on features2, per-kind, hybrids."""
import math
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND
from features2 import build2, pct_transform, v23_scores, FEAT2
from model import V23, make_picks, train_logistic, predict

def kind_of(pf):
    return 'quiet' if pf['g3'] < 1.28 else ('normal' if pf['g3'] < 1.48 else 'viral')

def train_logistic_w(X, y, l2=1.0, iters=1500, lr=0.05, cw=1.0, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu)/sd
    w = np.zeros(X.shape[1]); b = 0.0
    n = len(y)
    sw = np.where(y == 1, cw, 1.0)
    for it in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1/(1+np.exp(-z))
        err = (p - y)*sw
        grad = Xs.T @ err/sw.sum() + l2*w/n
        w -= lr*grad; b -= lr*err.sum()/sw.sum()
    return (w, b, mu, sd)

def eval_scorer(data, DS2, scorer_fn, policy):
    """scorer_fn(train_cases) -> f(cid) -> (ids, score_array). LOO + fit."""
    loo_per, fit_per = {}, {}
    full = scorer_fn(CASES)
    for cid in CASES:
        ids, s, pf = full(cid)
        fit_per[cid] = score(make_picks(ids, s, pf, policy), data[cid]['breakouts'])
    for cid in CASES:
        tr = [c for c in CASES if c != cid]
        f = scorer_fn(tr)
        ids, s, pf = f(cid)
        loo_per[cid] = score(make_picks(ids, s, pf, policy), data[cid]['breakouts'])
    return fit_per, loo_per

def report(name, fit_per, loo_per):
    def line(tag, per):
        return '%s mean=%.4f proxy=%.1f bars=%s' % (tag, sum(per.values())/12, proxy_points(per), bar_profile(per))
    print('%-34s | %s | %s' % (name, line('fit', fit_per), line('LOO', loo_per)))
    print('    LOO ', {c: round(loo_per[c], 4) for c in CASES})
    return loo_per

def pct_of(values):
    v = np.asarray(values, float)
    n = len(v)
    if n <= 1: return np.full(n, 0.5)
    order = np.argsort(v, kind='stable')
    ranks = np.empty(n)
    ranks[order] = np.arange(n)/(n-1)
    return ranks

def main():
    data = load_all()
    DS2 = build2(data)
    # v23 component percentile per case
    V23P = {}
    for cid in CASES:
        d = data[cid]
        vs = v23_scores(d['games'], d['pf'])
        ids = DS2[cid][0]
        arr = np.array([vs.get(i, -1.0) for i in ids])
        V23P[cid] = pct_of(arr)

    def scorer_logistic(l2, cw, pct_feats=False, per_kind=False):
        def make(train_cases):
            models = {}
            if per_kind:
                for kind in ('quiet','normal','viral'):
                    tc = [c for c in train_cases if kind_of(DS2[c][3]) == kind]
                    if not tc: continue
                    X = np.vstack([DS2[c][1] for c in tc]); y = np.concatenate([DS2[c][2] for c in tc])
                    if pct_feats: X = np.vstack([pct_transform(DS2[c][1]) for c in tc])
                    models[kind] = train_logistic_w(X, y, l2=l2, cw=cw)
            else:
                X = np.vstack([DS2[c][1] for c in train_cases]); y = np.concatenate([DS2[c][2] for c in train_cases])
                if pct_feats: X = np.vstack([pct_transform(DS2[c][1]) for c in train_cases])
                models['all'] = train_logistic_w(X, y, l2=l2, cw=cw)
            def f(cid):
                ids, X, y, pf = DS2[cid]
                m = models.get(kind_of(pf)) if per_kind else models['all']
                XX = pct_transform(X) if pct_feats else X
                return ids, predict(m, XX), pf
            return f
        return make

    results = {}
    for (l2, cw) in [(1.0, 1.0), (1.0, 5.0), (3.0, 5.0), (1.0, 10.0), (10.0, 5.0)]:
        for policy in ('v23len', 'expected'):
            fp, lp = eval_scorer(data, DS2, scorer_logistic(l2, cw), policy)
            results[f'logi2 l2={l2} cw={cw} {policy}'] = report(f'logi2 l2={l2} cw={cw} {policy}', fp, lp)
    for (l2, cw) in [(1.0, 5.0), (3.0, 5.0)]:
        for policy in ('v23len', 'expected'):
            fp, lp = eval_scorer(data, DS2, scorer_logistic(l2, cw, pct_feats=True), policy)
            results[f'logiPCT l2={l2} cw={cw} {policy}'] = report(f'logiPCT l2={l2} cw={cw} {policy}', fp, lp)
    for (l2, cw) in [(3.0, 5.0), (10.0, 5.0), (3.0, 1.0)]:
        for policy in ('v23len', 'expected'):
            fp, lp = eval_scorer(data, DS2, scorer_logistic(l2, cw, per_kind=True), policy)
            results[f'logiKIND l2={l2} cw={cw} {policy}'] = report(f'logiKIND l2={l2} cw={cw} {policy}', fp, lp)
    # hybrids: logistic (best-ish config) blended with v23 percentile
    for lam in (0.3, 0.5, 0.7):
        base = scorer_logistic(1.0, 5.0)
        def scorer_hybrid(train_cases, base=base, lam=lam):
            f0 = base(train_cases)
            def f(cid):
                ids, p, pf = f0(cid)
                s = lam*pct_of(p) + (1-lam)*V23P[cid]
                return ids, s, pf
            return f
        for policy in ('v23len', 'expected'):
            fp, lp = eval_scorer(data, DS2, scorer_hybrid, policy)
            results[f'hybrid lam={lam} {policy}'] = report(f'hybrid lam={lam} {policy}', fp, lp)

if __name__ == '__main__':
    main()
