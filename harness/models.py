"""Lane 4 candidates + LOSO evaluation.

Families (all generative/probabilistic, NOT logistic classification, NOT
percentile-rank blends):
  S1  lognormal survival:  log Y30 ~ OLS on snapshot features (+ regime
      intercepts); P(breakout) = P(Y30 >= gap); rank by P.
  S1h S1 with heteroscedastic sigma (per-game volatility from cv).
  S1r S1 with ridge shrinkage on slopes (lambda grid, disclosed).
  S3  day-level hazard with mean reversion: daily rate reverts from mean3
      toward lifetime rate visits/days; lognormal daily counts summed via
      Fenton-Wilkinson; P(S >= gap). rho calibrated by regression, not by score.
  S3r S3 + regime intercept shift.
Dead-week gate and faded-spike drop identical for all (team rules).
LOSO protocol (task): 9 folds over p01-p09; features computed once; only
fitted parameters refit per fold on the other 8 breakout cases; dead cases
score 1.0 via the gate for the proxy, never in training folds.
"""
import math
from lab import *

V23 = {'p01':0.1078,'p02':0.0,'p03':0.4539,'p04':0.2108,'p05':0.2574,
       'p06':0.3152,'p07':0.4427,'p08':0.6333,'p09':0.5520,
       'p10':1.0,'p11':1.0,'p12':1.0}

def lgc_ratio(l, f):
    """clipped log(l/f): f==0 & l>0 -> +3 (new track); both 0 -> 0."""
    if f <= 0:
        return 3.0 if l > 0 else 0.0
    if l <= 0:
        return -3.0
    return clip(math.log(l/f), -3.0, 3.0)

def s1_features(f, kind):
    return [math.log(max(f['mean3']*30, 1.0)),
            lgc_ratio(f['l3'], f['f3']),
            lgc_ratio(f['l7'], f['f7']),
            f['favshare'], f['session']/10.0, math.log1p(f['days']),
            1.0 if kind == 'normal' else 0.0,
            1.0 if kind == 'viral' else 0.0]

def fit_s1(data, train_cases, hetero=False, ridge=0.0):
    xs, ys = [], []
    for cid in train_cases:
        for g in data[cid]['games']:
            if g['visits'] >= 25000 or g['_y30'] <= 0: continue
            xs.append(s1_features(g['_f'], KIND[cid]))
            ys.append(math.log(g['_y30']))
    if ridge > 0.0:
        # ridge on slopes only: augment with pseudo-rows
        p = len(xs[0])
        mu = [sum(r[j] for r in xs)/len(xs) for j in range(p)]
        sd = [(sum((r[j]-mu[j])**2 for r in xs)/len(xs))**0.5 or 1.0 for j in range(p)]
        xs2 = [[(v-mu[j])/sd[j] for j, v in enumerate(r)] for r in xs]
        # standardize y too
        my = sum(ys)/len(ys)
        ys2 = [y-my for y in ys]
        # normal equations with ridge
        A = [[1.0]+r for r in xs2]
        n = len(A); pp = p+1
        XtX = [[sum(A[k][i]*A[k][j] for k in range(n)) for j in range(pp)] for i in range(pp)]
        XtY = [sum(A[k][i]*ys2[k] for k in range(n)) for i in range(pp)]
        for i in range(1, pp):
            XtX[i][i] += ridge*n
        M = [row[:] + [XtY[i]] for i, row in enumerate(XtX)]
        for c in range(pp):
            piv = max(range(c, pp), key=lambda r: abs(M[r][c]))
            M[c], M[piv] = M[piv], M[c]
            d = M[c][c]
            M[c] = [v/d for v in M[c]]
            for r in range(pp):
                if r != c and M[r][c] != 0:
                    ff = M[r][c]
                    M[r] = [a-ff*b for a, b in zip(M[r], M[c])]
        bstd = [M[i][pp] for i in range(pp)]
        beta = [bstd[0]+my - sum(bstd[j+1]*mu[j]/sd[j] for j in range(p))]
        beta += [bstd[j+1]/sd[j] for j in range(p)]
        pred = [beta[0]+sum(beta[j+1]*r[j] for j in range(p)) for r in xs]
        resid = [y-pp2 for y, pp2 in zip(ys, pred)]
        sd_res = (sum(r*r for r in resid)/max(len(ys)-p-1, 1))**0.5
        return {'beta': beta, 'sd': sd_res, 'xs': xs, 'resid': resid}
    beta, sd_res, r2, resid = ols(xs, ys)
    out = {'beta': beta, 'sd': sd_res, 'xs': xs, 'resid': resid}
    if hetero:
        # log-linear sigma model on cv: log|resid| ~ a + b*log(cv+0.1)
        xh = [[math.log(g['_f']['cv']+0.1)] for cid in train_cases for g in data[cid]['games']
              if g['visits'] < 25000 and g['_y30'] > 0]
        yh = [math.log(abs(r))+0.635 for r in resid]  # E log|N(0,s)| = log s - 0.635
        bh, sdh, _, _ = ols(xh, yh)
        out['sig_beta'] = bh
    return out

def predict_s1(model, f, kind, hetero=False):
    x = s1_features(f, kind)
    mu = model['beta'][0] + sum(b*v for b, v in zip(model['beta'][1:], x))
    if hetero:
        lsig = model['sig_beta'][0] + model['sig_beta'][1]*math.log(f['cv']+0.1)
        sg = math.exp(clip(lsig, math.log(0.3), math.log(2.5)))
    else:
        sg = model['sd']
    return 1.0 - norm_cdf((math.log(max(f['gap'], 1)) - mu)/sg)

# ---- S3: day-level mean-reversion hazard ----
def s3_total_mean(f, rho):
    L = f['visits']/max(f['days'], 1)
    m3 = f['mean3']
    if abs(rho-1.0) < 1e-9:
        return 30.0*m3
    return 30.0*L + (m3-L)*(1.0-rho**30)/(1.0-rho)

def fit_s3(data, train_cases, rho_grid=(0.80, 0.85, 0.90, 0.95, 0.98, 1.0), regime=False):
    best = None
    for rho in rho_grid:
        xs, ys = [], []
        for cid in train_cases:
            for g in data[cid]['games']:
                if g['visits'] >= 25000 or g['_y30'] <= 0: continue
                row = [math.log(max(s3_total_mean(g['_f'], rho), 1.0))]
                if regime:
                    row += [1.0 if KIND[cid] == 'normal' else 0.0,
                            1.0 if KIND[cid] == 'viral' else 0.0]
                xs.append(row); ys.append(math.log(g['_y30']))
        beta, sd_res, r2, resid = ols(xs, ys)
        if best is None or sd_res < best['sd']:
            best = {'rho': rho, 'beta': beta, 'sd': sd_res, 'regime': regime}
    return best

def predict_s3(model, f, kind):
    M = s3_total_mean(f, model['rho'])
    row = [math.log(max(M, 1.0))]
    if model['regime']:
        row += [1.0 if kind == 'normal' else 0.0, 1.0 if kind == 'viral' else 0.0]
    mu = model['beta'][0] + sum(b*v for b, v in zip(model['beta'][1:], row))
    # daily-count dispersion: FW approx on the reverted level path
    rho = model['rho']
    L = f['visits']/max(f['days'], 1)
    m3 = f['mean3']
    sig_d = clip(f['sig_log'], 0.30, 1.0)
    var = 0.0; tot = 0.0
    for t in range(30):
        rt = L + (m3-L)*(rho**t)
        rt = max(rt, 0.0)
        tot += rt
        var += rt*rt*(math.exp(sig_d*sig_d)-1.0)
    if tot <= 0:
        return 0.0
    s2 = math.log(1.0 + var/(tot*tot))
    # blend regression sigma with FW sigma (regression sigma dominates the
    # level uncertainty; FW captures the daily-path dispersion)
    sg = math.sqrt(model['sd']**2 + s2)
    return 1.0 - norm_cdf((math.log(max(f['gap'], 1)) - mu)/sg)

# ---- generic pick + evaluate ----
def make_picks(data, cid, scorefn, lengths=(6, 8, 10)):
    d = data[cid]
    if dead_gate(d['pf']):
        return []
    kind = KIND[cid]
    elig = eligible_games(d)
    ranked = sorted(elig, key=lambda g: (-scorefn(g['_f'], kind), g['id']))
    return [g['id'] for g in ranked[:list_len(d['pf']['g3'], lengths)]]

def evaluate(data, scorefn, lengths=(6, 8, 10)):
    per = {}
    for cid in CASES:
        picks = make_picks(data, cid, scorefn, lengths)
        per[cid] = score(picks, data[cid]['breakouts'])
    return per

def loso(data, fitfn, predfn, lengths=(6, 8, 10)):
    """fitfn(train_cases) -> model; predfn(model, f, kind) -> P."""
    per_fit = evaluate(data, lambda f, k: predfn(fitfn(BREAKOUT), f, k), lengths) \
        if False else None
    # fit model (all 9) once for the fit table
    model_all = fitfn(BREAKOUT)
    per_fit = evaluate(data, lambda f, k, m=model_all: predfn(m, f, k), lengths)
    per_loso = {}
    for h in BREAKOUT:
        train = [c for c in BREAKOUT if c != h]
        m = fitfn(train)
        picks = make_picks(data, h, lambda f, k, m=m: predfn(m, f, k), lengths)
        per_loso[h] = score(picks, data[h]['breakouts'])
    for c in ('p10', 'p11', 'p12'):
        per_loso[c] = 1.0  # gate: empty list
    return per_fit, per_loso

def report(name, per_fit, per_loso):
    def agg(per):
        m12 = sum(per[c] for c in CASES)/12
        m9 = sum(per[c] for c in BREAKOUT)/9
        return m12, m9, proxy_points(per), bar_profile(per)
    mf, m9f, pf, bf = agg(per_fit)
    ml, m9l, pl, bl = agg(per_loso)
    print('== %s ==' % name)
    print('  fit : mean12=%.4f mean9=%.4f proxy=%.1f bars=%s' % (mf, m9f, pf, bf))
    print('  LOSO: mean12=%.4f mean9=%.4f proxy=%.1f bars=%s' % (ml, m9l, pl, bl))
    print('  LOSO per-case:', ' '.join('%s=%.4f(%+.4f)' % (c, per_loso[c], per_loso[c]-V23[c]) for c in CASES))
    print('  worst LOSO regression vs v23: %.4f (%s)' % (
        min(per_loso[c]-V23[c] for c in CASES),
        min(CASES, key=lambda c: per_loso[c]-V23[c])))
    print('  fit  per-case:', ' '.join('%s=%.4f' % (c, per_fit[c]) for c in CASES))
    return per_fit, per_loso

if __name__ == '__main__':
    data = load_all()
    # S1 homoscedastic
    pf, pl = loso(data, lambda tr: fit_s1(data, tr), predict_s1)
    report('S1 lognormal survival (homo sigma)', pf, pl)
    # S1 hetero
    pf, pl = loso(data, lambda tr: fit_s1(data, tr, hetero=True),
                  lambda m, f, k: predict_s1(m, f, k, hetero=True))
    report('S1h lognormal survival (hetero sigma)', pf, pl)
    # S1 ridge
    for lam in (1.0, 10.0):
        pf, pl = loso(data, lambda tr, lam=lam: fit_s1(data, tr, ridge=lam), predict_s1)
        report('S1r ridge lambda=%.0f' % lam, pf, pl)
    # S3 mean-reversion hazard
    pf, pl = loso(data, lambda tr: fit_s3(data, tr), predict_s3)
    report('S3 mean-reversion day hazard', pf, pl)
    pf, pl = loso(data, lambda tr: fit_s3(data, tr, regime=True), predict_s3)
    report('S3r mean-reversion + regime', pf, pl)
