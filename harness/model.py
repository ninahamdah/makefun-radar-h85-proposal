"""Logistic / hybrid model search with leave-one-out CV for the Radar lab."""
import math
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND

V23 = {'p01':0.1078,'p02':0.0,'p03':0.4539,'p04':0.2108,'p05':0.2574,
       'p06':0.3152,'p07':0.4427,'p08':0.6333,'p09':0.5520,'p10':1.0,'p11':1.0,'p12':1.0}

def clip(x, lo, hi): return max(lo, min(hi, x))

def feat_vec(g, pf):
    f = g['_f']
    inf = float('inf')
    g3g = f['g3g']; g7g = f['g7g']
    lg3 = math.log(clip(g3g, 0.05, 20.0)) if g3g != inf else 0.0
    lg7 = math.log(clip(g7g, 0.05, 20.0)) if g7g != inf else 0.0
    v = [
        -f['log_need3'],                       # projected fraction of gap (last-3 rate)
        -f['log_need7'],                       # same, last-7 rate
        math.log1p(f['last1']),                # last-day level
        clip(f['last1_ratio'], 0, 5),          # last day vs own mean
        lg3,                                   # growth last3/first3
        lg7,                                   # growth last7/first7
        clip(f['slope'], -2, 2),               # normalized trend
        f['favshare']*10,                      # staying power
        f['session']/10.0,                     # session length
        f['log_days'],                         # age
        f['fade'],                             # spike fade (last3 mean / peak)
        clip(math.log(max(f['peak_ratio'], 1e-9)), -3, 3) if f['peak_ratio'] != inf else 3.0,
        f['new_track'],                        # first3 == 0
        math.log1p(f['mean3']),                # recent level
        clip(f['cv'], 0, 3),                   # volatility
        f['zero_days']/14.0,
    ]
    return v

FEAT_NAMES = ['nlog_need3','nlog_need7','log_last1','last1_ratio','log_g3g','log_g7g',
              'slope','favshare10','session10','log_days','fade','log_peak_ratio',
              'new_track','log_mean3','cv','zero_frac']

def build(data):
    """Returns dict cid -> (ids, X, y, pf). Eligible games only."""
    out = {}
    for cid in CASES:
        d = data[cid]
        ids, X, y = [], [], []
        for g in d['games']:
            if g['visits'] >= 25000: continue
            ids.append(g['id'])
            X.append(feat_vec(g, d['pf']))
            y.append(1 if g['_bo'] else 0)
        out[cid] = (ids, np.array(X, float), np.array(y, float), d['pf'])
    return out

def train_logistic(X, y, l2=1.0, iters=600, lr=0.1, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu)/sd
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]); b = 0.0
    n = len(y)
    for it in range(iters):
        z = Xs @ w + b
        p = 1/(1+np.exp(-clip_arr(z)))
        grad = Xs.T @ (p - y)/n + l2*w/n
        gb = (p - y).mean()
        w -= lr*grad; b -= lr*gb
    return (w, b, mu, sd)

def clip_arr(z): return np.clip(z, -30, 30)

def predict(model, X):
    w, b, mu, sd = model
    Xs = (X - mu)/sd
    return 1/(1+np.exp(-clip_arr(Xs @ w + b)))

W = [1.0/math.log2(i+2) for i in range(12)]  # rank weights
S = [0.0]
for x in W: S.append(S[-1] + x)

def choose_k_expected(probs_sorted, bhat):
    """Pick k in 0..10 maximizing plug-in expected score."""
    best_k, best_v = 0, 0.0
    for k in range(0, 11):
        num = sum(probs_sorted[i]*W[i] for i in range(k))
        m = max(k, min(bhat, 10.0))
        lo = int(math.floor(m)); frac = m - lo
        den = S[lo] + (frac*W[lo] if lo < 12 else 0.0)
        if den <= 0: continue
        v = num/den
        if v > best_v: best_v, best_k = v, k
    return best_k

def make_picks(ids, p, pf, policy):
    g3, g77 = pf['g3'], pf['g77']
    if g3 < 1.08 and g77 < 0.07:
        return []
    order = sorted(range(len(ids)), key=lambda i: (-p[i], ids[i]))
    if policy == 'v23len':
        k = 6 if g3 < 1.28 else (8 if g3 < 1.48 else 10)
    elif policy == 'ten':
        k = 10
    elif policy == 'expected':
        ps = [p[i] for i in order]
        bhat = float(sum(p))
        k = choose_k_expected(ps, bhat)
    elif isinstance(policy, tuple) and policy[0] == 'thr':
        tau = policy[1]
        k = sum(1 for i in order if p[i] >= tau)
        k = max(policy[2], min(10, k))
    else:
        raise ValueError(policy)
    return [ids[i] for i in order[:k]]

def evaluate(data, DS, train_cases, test_cases, l2, policy, seed=0):
    Xtr = np.vstack([DS[c][1] for c in train_cases])
    ytr = np.concatenate([DS[c][2] for c in train_cases])
    model = train_logistic(Xtr, ytr, l2=l2, seed=seed)
    per = {}
    for cid in test_cases:
        ids, X, y, pf = DS[cid]
        p = predict(model, X)
        picks = make_picks(ids, p, pf, policy)
        per[cid] = score(picks, data[cid]['breakouts'])
    return per

def loo(data, DS, l2, policy, seed=0):
    per = {}
    for cid in CASES:
        tr = [c for c in CASES if c != cid]
        per.update(evaluate(data, DS, tr, [cid], l2, policy, seed))
    return per

def fit_eval(data, DS, l2, policy, seed=0):
    return evaluate(data, DS, CASES, CASES, l2, policy, seed)

def summarize(name, per):
    mean12 = sum(per[c] for c in CASES)/12
    print('%-28s mean=%.4f proxy=%.1f bars(p01-09)=%s' % (
        name, mean12, proxy_points(per), bar_profile(per)))
    print('   ', {c: round(per[c], 4) for c in CASES})
    return per

if __name__ == '__main__':
    data = load_all()
    DS = build(data)
    print('v23 published: mean=%.4f proxy=%.1f bars=%s' % (
        sum(V23.values())/12, proxy_points(V23), bar_profile(V23)))
    for l2 in (0.3, 1.0, 3.0, 10.0):
        for policy in ('v23len', 'expected', 'ten'):
            per_fit = fit_eval(data, DS, l2, policy)
            per_loo = loo(data, DS, l2, policy)
            summarize(f'logistic L2={l2} fit {policy}', per_fit)
            summarize(f'logistic L2={l2} LOO {policy}', per_loo)
