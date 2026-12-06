"""M2: mixture survival with improved generative state posterior.
State features (AUC-selected, all shape-only): fade, peak_pos, last1_ratio,
l3/l7, mean3/mean7, lg3, lg7, fav, ses. Variance floor on NB Gaussians.
Options: sustain threshold, regime-specific state priors, list lengths.
"""
import math
from lab import *

def lgc_ratio(l, f):
    if f <= 0:
        return 3.0 if l > 0 else 0.0
    if l <= 0:
        return -3.0
    return clip(math.log(l/f), -3.0, 3.0)

STATE_FEATS2 = ['fade', 'peak_pos', 'last1_ratio', 'l3_l7', 'mean3_mean7',
                'lg3', 'lg7', 'fav', 'ses']

def state_feats2(f):
    return {'fade': f['fade'], 'peak_pos': f['peak_pos'],
            'last1_ratio': clip(f['last1_ratio'], 0.0, 5.0),
            'l3_l7': clip(f['l3_l7'], 0.0, 3.0),
            'mean3_mean7': clip(f['mean3_mean7'], 0.0, 5.0),
            'lg3': lgc_ratio(f['l3'], f['f3']),
            'lg7': lgc_ratio(f['l7'], f['f7']),
            'fav': f['favshare'], 'ses': f['session']/10.0}

def out_features(f, kind):
    return [math.log(max(f['mean3']*30, 1.0)),
            lgc_ratio(f['l3'], f['f3']),
            lgc_ratio(f['l7'], f['f7']),
            f['favshare'], f['session']/10.0, math.log1p(f['days']),
            1.0 if kind == 'normal' else 0.0,
            1.0 if kind == 'viral' else 0.0]

def _gauss_logpdf(x, mu, var):
    var = max(var, 0.02)
    return -0.5*(math.log(2*math.pi*var) + (x-mu)**2/var)

def fit_m2(data, train_cases, sustain_thr=0.0, regime_prior=False):
    rows = []
    for cid in train_cases:
        for g in data[cid]['games']:
            if g['visits'] >= 25000 or g['_y30'] <= 0 or g['_f']['mean3'] <= 0: continue
            lg = math.log(g['_y30']/(g['_f']['mean3']*30))
            rows.append((g['_f'], KIND[cid], lg >= sustain_thr, math.log(g['_y30'])))
    nb = {}
    for s in (True, False):
        sub = [state_feats2(f) for f, _, st, _ in rows if st == s]
        nb[s] = {}
        for k in STATE_FEATS2:
            vals = [d[k] for d in sub]
            mu = sum(vals)/len(vals)
            var = sum((v-mu)**2 for v in vals)/len(vals)
            nb[s][k] = (mu, var)
    if regime_prior:
        priors = {}
        for kind in ('quiet', 'normal', 'viral'):
            sub = [st for _, kd, st, _ in rows if kd == kind]
            priors[kind] = (sum(1 for st in sub if st)/len(sub), len(sub))
        nb['priors'] = priors
        nb['prior_global'] = sum(1 for *_, st, _ in rows if st)/len(rows)
    else:
        nb['prior_global'] = sum(1 for *_, st, _ in rows if st)/len(rows)
    out = {}
    for s in (True, False):
        xs = [out_features(f, k) for f, k, st, _ in rows if st == s]
        ys = [ly for _, _, st, ly in rows if st == s]
        beta, sd_res, r2, _ = ols(xs, ys)
        out[s] = {'beta': beta, 'sd': sd_res, 'n': len(xs), 'r2': r2}
    return {'nb': nb, 'out': out, 'thr': sustain_thr, 'regime_prior': regime_prior}

def predict_m2(model, f, kind):
    sf = state_feats2(f)
    nb = model['nb']
    if model['regime_prior']:
        pr = nb['priors'][kind][0]
    else:
        pr = nb['prior_global']
    lps = {}
    for s in (True, False):
        lp = math.log(max(pr if s else 1.0-pr, 1e-9))
        for k in STATE_FEATS2:
            mu, var = nb[s][k]
            lp += _gauss_logpdf(sf[k], mu, var)
        lps[s] = lp
    m = max(lps.values())
    e1 = math.exp(lps[True]-m); e0 = math.exp(lps[False]-m)
    w = e1/(e1+e0)
    x = out_features(f, kind)
    p = 0.0
    for s, wt in ((True, w), (False, 1.0-w)):
        o = model['out'][s]
        mu = o['beta'][0] + sum(b*v for b, v in zip(o['beta'][1:], x))
        p += wt*(1.0 - norm_cdf((math.log(max(f['gap'], 1)) - mu)/o['sd']))
    return p

if __name__ == '__main__':
    from models import loso, report
    data = load_all()
    for thr in (0.0, -0.25):
        for rp in (False, True):
            pf, pl = loso(data, lambda tr, t=thr, r=rp: fit_m2(data, tr, t, r),
                          lambda md, f, k: predict_m2(md, f, k))
            report('M2 thr=%.2f regime_prior=%s' % (thr, rp), pf, pl)
    pf, pl = loso(data, lambda tr: fit_m2(data, tr, 0.0, True),
                  lambda md, f, k: predict_m2(md, f, k), lengths=(6, 9, 10))
    report('M2 thr=0.0 regime_prior=True lengths 6/9/10', pf, pl)
