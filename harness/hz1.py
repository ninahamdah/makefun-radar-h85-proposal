"""Lane 4 (Yuko seq 6041): alternative mechanism — discrete-time hazard /
time-to-crossing model (HZ1), a generative alternative to the percentile /
logistic rankings.

Per eligible game, model daily visits over the next 30 days as a damped
geometric process and rank by P(cumulative 30-day visits >= gap), where
gap = 100000 - visits:
  - log-linear trend on log1p(daily_visits[-7:]) -> slope s, residual sd s_res
  - empirical-Bayes shrinkage of s toward the platform growth
    g_plat = log(g3)/11 (g3 = platform last3/first3), weight from the slope's
    standard error vs a global tau
  - damped projection r_t = m3 * exp(s* * (1-rho^t)/(1-rho)), t = 1..30
    (m3 = mean of last 3 days); S = sum(r_t)
  - log S ~ Normal(log S, sd), sd^2 = s_res^2 * H + s0^2
  - P_cross = Phi((log S - log gap) / sd); rank by P_cross desc, ties by id
Dead-week gate and list lengths are v23's (6/8/10) in v1, to isolate the
mechanism. Calibration (rho, s0, tau; H fixed) is grid-searched per LOO fold
on the 11 training snapshots only (mean checker score); the held-out case is
never used for calibration. Pure stdlib + numpy for the grid; deterministic.
"""
import math, sys
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND, median

V23 = {'p01':0.1078,'p02':0.0,'p03':0.4539,'p04':0.2108,'p05':0.2574,
       'p06':0.3152,'p07':0.4427,'p08':0.6333,'p09':0.5520,'p10':1.0,'p11':1.0,'p12':1.0}

def phi(x):
    return 0.5*(1.0 + math.erf(x/math.sqrt(2.0)))

def prep_case(games, pf):
    """Precompute per-game crossing-model quantities for eligible games."""
    rows = []
    g3 = pf['g3']
    g_plat = math.log(max(g3, 1e-9))/11.0 if g3 > 0 else 0.0
    for g in games:
        if g['visits'] >= 25000:
            continue
        dv = g['daily_visits']
        n = len(dv)
        m3 = sum(dv[-3:])/min(3, n) if n else 0.0
        y = [math.log1p(x) for x in dv[-7:]]
        m = len(y)
        if m >= 3:
            xm = (m-1)/2.0; ym = sum(y)/m
            sxx = sum((i-xm)**2 for i in range(m))
            sxy = sum((i-xm)*(v-ym) for i, v in enumerate(y))
            s = sxy/sxx if sxx > 0 else 0.0
            resid = [v - (ym + s*(i-xm)) for i, v in enumerate(y)]
            dof = max(1, m-2)
            s_res = math.sqrt(sum(r*r for r in resid)/dof)
            se_s = s_res/math.sqrt(sxx) if sxx > 0 else 1.0
        else:
            s, s_res, se_s = 0.0, 0.5, 1.0
        gap = 100000 - g['visits']
        rows.append({'id': g['id'], 'm3': m3, 's': s, 'se': se_s, 's_res': s_res,
                     'gap': gap, 'bo': bool(g.get('_bo'))})
    return {'g_plat': g_plat, 'g3': pf['g3'], 'g77': pf['g77'], 'rows': rows}

def pcross(r, rho, s0, tau, H):
    """P_cross for one prepared row. rho: damping, s0: global log-noise,
    tau: shrinkage scale, H: effective independent days."""
    if r['m3'] <= 0:
        return 0.0
    # empirical-Bayes shrinkage of slope toward platform growth
    w = 1.0/(r['se']**2 + 1e-12)
    wp = 1.0/(tau**2)
    s_star = (r['s']*w + r['g_plat']*wp)/(w + wp)
    s_star = max(-0.6, min(0.6, s_star))
    # damped geometric projection over 30 days
    S = 0.0
    acc = 0.0
    for t in range(1, 31):
        acc += rho**(t-1)
        S += r['m3']*math.exp(s_star*acc)
    sd = math.sqrt(max(r['s_res'], 0.05)**2 * H + s0**2)
    return phi((math.log(S) - math.log(max(r['gap'], 1.0)))/sd)

def picks_for(prep, rho, s0, tau, H, lengths=(6, 8, 10)):
    if prep['g3'] < 1.08 and prep['g77'] < 0.07:
        return []
    for r in prep['rows']:
        r['g_plat'] = prep['g_plat']
    scored = sorted(prep['rows'], key=lambda r: (-pcross(r, rho, s0, tau, H), r['id']))
    g3 = prep['g3']
    k = lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])
    return [r['id'] for r in scored[:k]]

GRID = [(rho, s0, tau) for rho in (0.95, 0.97, 0.99)
        for s0 in (0.25, 0.4, 0.6) for tau in (0.05, 0.1, 0.2)]
H_FIXED = 8

def mean_score(preps, cases, params, lengths=(6, 8, 10)):
    rho, s0, tau = params
    tot = 0.0
    for cid in cases:
        p = preps[cid]
        picks = picks_for(p, rho, s0, tau, H_FIXED, lengths)
        tot += score(picks, [r['id'] for r in p['rows'] if r['bo']])
    return tot/len(cases)

def main():
    data = load_all()
    preps = {cid: prep_case(data[cid]['games'], data[cid]['pf']) for cid in CASES}
    # ---- fit on all 12 (in-sample reference; NOT the honest number) ----
    best_fit, best_fit_s = None, -1.0
    for params in GRID:
        s = mean_score(preps, CASES, params)
        if s > best_fit_s:
            best_fit_s, best_fit = s, params
    fit_per = {}
    for cid in CASES:
        p = preps[cid]
        picks = picks_for(p, *best_fit, H_FIXED)
        fit_per[cid] = score(picks, [r['id'] for r in p['rows'] if r['bo']])
    print('HZ1 fit params (all-12): rho=%.2f s0=%.2f tau=%.2f  mean=%.4f proxy=%.0f bars=%s' % (
        best_fit[0], best_fit[1], best_fit[2], best_fit_s, proxy_points(fit_per),
        bar_profile(fit_per)))
    print('  fit per-case:', {c: round(fit_per[c], 4) for c in CASES})
    # ---- honest LOO: refit calibration per fold on the other 11 ----
    loo_per, chosen = {}, {}
    for cid in CASES:
        train = [c for c in CASES if c != cid]
        best, best_s = None, -1.0
        for params in GRID:
            s = mean_score(preps, train, params)
            if s > best_s:
                best_s, best = s, params
        chosen[cid] = best
        p = preps[cid]
        picks = picks_for(p, *best, H_FIXED)
        loo_per[cid] = score(picks, [r['id'] for r in p['rows'] if r['bo']])
    print('HZ1 LOO mean=%.4f proxy=%.0f bars=%s' % (
        sum(loo_per[c] for c in CASES)/12, proxy_points(loo_per), bar_profile(loo_per)))
    print('  LOO per-case:', {c: round(loo_per[c], 4) for c in CASES})
    print('  LOO - v23   :', {c: round(loo_per[c]-V23[c], 4) for c in CASES})
    print('  params/fold :', {c: chosen[c] for c in CASES})
    print('  regressions vs v23 (LOO):', [c for c in CASES if loo_per[c] < V23[c]-1e-9])
    print('  LOSO/100 regime split: quiet/normal/viral/dead =', end=' ')
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if loo_per[c] >= bar)/len(cs)
    print('%.0f / %.0f / %.0f / %.0f' % (
        12*sum(pr('quiet', b) for b in (0.2, 0.4, 0.6)),
        6*sum(pr('normal', b) for b in (0.2, 0.4, 0.6)),
        12*sum(pr('viral', b) for b in (0.2, 0.4, 0.6)),
        10.0*sum(1 for c in ('p10','p11','p12') if loo_per[c] >= 1.0)/3))

if __name__ == '__main__':
    main()
