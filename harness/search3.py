"""Fine search around the hybrid: lambda grid, logistic configs, list lengths,
per-kind lambda. Judged on LOO proxy + per-case regressions vs v23."""
import math
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND
from features2 import build2, v23_scores
from model import V23
from search2 import train_logistic_w, kind_of, pct_of

def len_policy(lengths):
    t1, t2 = 1.28, 1.48
    def pol(ids, s, pf):
        g3, g77 = pf['g3'], pf['g77']
        if g3 < 1.08 and g77 < 0.07: return []
        k = lengths[0] if g3 < t1 else (lengths[1] if g3 < t2 else lengths[2])
        order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
        return [ids[i] for i in order[:k]]
    return pol

def check(per):
    regs = {c: round(per[c]-V23[c], 4) for c in CASES if per[c] < V23[c]-0.005}
    return regs

def run(data, DS2, V23P, l2, cw, lam, lengths=(6,8,10), lam_kind=None):
    pol = len_policy(lengths)
    loo_per, fit_per = {}, {}
    for mode in ('fit', 'loo'):
        for cid in CASES:
            tr = CASES if mode == 'fit' else [c for c in CASES if c != cid]
            X = np.vstack([DS2[c][1] for c in tr]); y = np.concatenate([DS2[c][2] for c in tr])
            m = train_logistic_w(X, y, l2=l2, cw=cw)
            from model import predict
            ids, Xc, yc, pf = DS2[cid]
            p = predict(m, Xc)
            L = lam
            if lam_kind is not None:
                L = lam_kind[kind_of(pf)]
            s = L*pct_of(p) + (1-L)*V23P[cid]
            sc = score(pol(ids, s, pf), data[cid]['breakouts'])
            (fit_per if mode == 'fit' else loo_per)[cid] = sc
    return fit_per, loo_per

def main():
    data = load_all()
    DS2 = build2(data)
    V23P = {}
    for cid in CASES:
        d = data[cid]
        vs = v23_scores(d['games'], d['pf'])
        ids = DS2[cid][0]
        V23P[cid] = pct_of(np.array([vs.get(i, -1.0) for i in ids]))
    print('== lambda x logistic grid (lengths 6/8/10) ==')
    best = []
    for (l2, cw) in [(1.0, 5.0), (3.0, 5.0), (1.0, 10.0), (0.3, 5.0)]:
        for lam in (0.4, 0.45, 0.5, 0.55, 0.6):
            fp, lp = run(data, DS2, V23P, l2, cw, lam)
            regs = check(lp)
            tag = 'OK ' if not regs else 'REG'
            print('%s l2=%g cw=%g lam=%.2f | fit mean=%.4f proxy=%.0f bars=%s | LOO mean=%.4f proxy=%.0f bars=%s regs=%s' % (
                tag, l2, cw, lam, sum(fp.values())/12, proxy_points(fp), bar_profile(fp),
                sum(lp.values())/12, proxy_points(lp), bar_profile(lp), regs))
            best.append((proxy_points(lp), -len(regs), l2, cw, lam, lp))
    print()
    print('== per-kind lambda (base logistic l2=1 cw=5) ==')
    for lq in (0.3, 0.4, 0.5):
        for ln in (0.4, 0.5, 0.6):
            for lv in (0.5, 0.6, 0.7):
                lk = {'quiet': lq, 'normal': ln, 'viral': lv}
                fp, lp = run(data, DS2, V23P, 1.0, 5.0, None, lam_kind=lk)
                regs = check(lp)
                tag = 'OK ' if not regs else 'REG'
                print('%s lamK q=%.1f n=%.1f v=%.1f | fit proxy=%.0f bars=%s | LOO mean=%.4f proxy=%.0f bars=%s regs=%s' % (
                    tag, lq, ln, lv, proxy_points(fp), bar_profile(fp),
                    sum(lp.values())/12, proxy_points(lp), bar_profile(lp), regs))
    print()
    print('== list-length variants at lam=0.5, l2=1, cw=5 ==')
    for lengths in [(5,8,10),(6,7,10),(7,8,10),(6,9,10),(5,7,10),(6,8,9)]:
        fp, lp = run(data, DS2, V23P, 1.0, 5.0, 0.5, lengths=lengths)
        regs = check(lp)
        tag = 'OK ' if not regs else 'REG'
        print('%s len=%s | fit proxy=%.0f bars=%s | LOO mean=%.4f proxy=%.0f bars=%s regs=%s' % (
            tag, lengths, proxy_points(fp), bar_profile(fp),
            sum(lp.values())/12, proxy_points(lp), bar_profile(lp), regs))

if __name__ == '__main__':
    main()
