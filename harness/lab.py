"""Lane 4 lab — alternative mechanisms for Undervisited Radar.

Self-contained evaluation harness (own loader/scorer; official scoring formula
from the team spec / RULES.txt). Kit path: the unpacked kit (kit-new == kit,
verified identical on p01.in/.out).
"""
import json, math, os, sys

KIT = '/home/hatch/workspace/makefun/radar-work/kit-new'
CASES = ['p01','p02','p03','p04','p05','p06','p07','p08','p09','p10','p11','p12']
KIND = {'p01':'quiet','p02':'quiet','p03':'quiet',
        'p04':'normal','p05':'normal','p06':'normal',
        'p07':'viral','p08':'viral','p09':'viral',
        'p10':'dead','p11':'dead','p12':'dead'}
BREAKOUT = ['p01','p02','p03','p04','p05','p06','p07','p08','p09']

def median(xs):
    xs = sorted(xs); n = len(xs)
    if n == 0: return 0.0
    return xs[n//2] if n % 2 == 1 else 0.5*(xs[n//2-1]+xs[n//2])

def score(picks, breakouts):
    """Official formula. picks ordered; breakouts set/list."""
    T = list(breakouts)
    if len(T) == 0:
        return 1.0 if len(picks) == 0 else 0.0
    tset = set(T)
    num = sum(1.0/math.log2(i+2) for i, p in enumerate(picks) if p in tset)
    dn = max(len(picks), min(len(T), 10))
    den = sum(1.0/math.log2(i+2) for i in range(dn))
    return num/den

def proxy_points(per_case):
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per_case[c] >= bar)/len(cs)
    pts = 0.0
    pts += 12*sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    pts += 6*sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    pts += 12*sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    dead = [c for c in CASES if KIND[c] == 'dead']
    pts += 10.0*sum(1 for c in dead if per_case[c] >= 1.0)/len(dead)
    return pts

def proxy_by_regime(per_case):
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per_case[c] >= bar)/len(cs)
    out = {}
    out['quiet'] = 12*sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    out['normal'] = 6*sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    out['viral'] = 12*sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    dead = [c for c in CASES if KIND[c] == 'dead']
    out['dead'] = 10.0*sum(1 for c in dead if per_case[c] >= 1.0)/len(dead)
    return out

def bar_profile(per_case):
    bs = [c for c in CASES if KIND[c] != 'dead']
    return tuple(sum(1 for c in bs if per_case[c] >= b) for b in (0.2, 0.4, 0.6))

def load_case(cid):
    inp = json.load(open(f'{KIT}/examples/input/{cid}.in'))
    ref = json.load(open(f'{KIT}/examples/reference/{cid}.out'))
    games = inp['games']
    bo = set(ref['breakouts'])
    outcomes = ref['outcomes']
    for g in games:
        g['_bo'] = g['id'] in bo
        g['_out'] = outcomes[g['id']]
        g['_y30'] = max(outcomes[g['id']] - g['visits'], 0)  # actual 30-day future visits
    return inp['snapshot_date'], games

def game_feats(g):
    """Trajectory features computed ONCE per case (LOSO protocol)."""
    dv = list(g['daily_visits']); n = len(dv)
    visits = g['visits']
    f3 = sum(dv[:3]); l3 = sum(dv[-3:])
    f7 = sum(dv[:7]); l7 = sum(dv[-7:])
    tot = sum(dv); last1 = dv[-1] if dv else 0
    mean3 = l3/3.0; mean7 = l7/7.0; meanall = tot/n if n else 0.0
    gap = 100000 - visits
    # log-linear slope over last 7 days (per-day log growth), clipped
    w = dv[-7:] if n >= 7 else dv[:]
    m = len(w)
    if m >= 2:
        lx = [math.log1p(x) for x in w]
        xm = (m-1)/2.0; ym = sum(lx)/m
        sxx = sum((i-xm)**2 for i in range(m))
        slope7 = sum((i-xm)*(y-ym) for i, y in enumerate(lx))/sxx if sxx else 0.0
    else:
        slope7 = 0.0
    # slope over full 14 days
    if n >= 2:
        lx = [math.log1p(x) for x in dv]
        xm = (n-1)/2.0; ym = sum(lx)/n
        sxx = sum((i-xm)**2 for i in range(n))
        slope14 = sum((i-xm)*(y-ym) for i, y in enumerate(lx))/sxx if sxx else 0.0
    else:
        slope14 = 0.0
    # residual log-volatility around last-7 log-linear fit
    if m >= 3:
        lx = [math.log1p(x) for x in w]
        xm = (m-1)/2.0; ym = sum(lx)/m
        sxx = sum((i-xm)**2 for i in range(m))
        b = sum((i-xm)*(y-ym) for i, y in enumerate(lx))/sxx if sxx else 0.0
        a = ym - b*xm
        resid = [y-(a+b*i) for i, y in enumerate(lx)]
        sig_log = (sum(r*r for r in resid)/max(m-2, 1))**0.5
    else:
        sig_log = 0.0
    peak = max(dv) if dv else 0
    med = median(dv)
    others = [x for k, x in enumerate(dv) if k != dv.index(peak)] if peak > 0 else dv[:]
    omed = median(others) if others else 0.0
    return {
        'visits': visits, 'favshare': (g['favorites']/visits) if visits > 0 else 0.0,
        'session': g.get('avg_session_min') or 0.0,
        'days': g.get('days_since_release') or 0,
        'f3': f3, 'l3': l3, 'f7': f7, 'l7': l7, 'last1': last1,
        'mean3': mean3, 'mean7': mean7, 'meanall': meanall,
        'gap': gap, 'g3g': (l3/f3) if f3 > 0 else (float('inf') if l3 > 0 else 0.0),
        'g7g': (l7/f7) if f7 > 0 else (float('inf') if l7 > 0 else 0.0),
        'slope7': slope7, 'slope14': slope14, 'sig_log': sig_log,
        'peak': peak, 'med': med, 'omed': omed,
        'fade': (l3/(3.0*peak)) if peak > 0 else 0.0,
        'new_track': 1.0 if f3 == 0 else 0.0,
        'peak_pos': (dv.index(peak)/(n-1)) if peak > 0 and n > 1 else 0.0,
        'last1_ratio': (last1/meanall) if meanall > 0 else 0.0,
        'mean3_mean7': (mean3/mean7) if mean7 > 0 else 0.0,
        'l3_l7': (l3/l7) if l7 > 0 else 0.0,
        'cv': ((sum((x-meanall)**2 for x in dv)/n)**0.5/meanall) if meanall > 0 and n else 0.0,
        'nz3': sum(1 for x in dv[-3:] if x > 0),
        'nz7': sum(1 for x in dv[-7:] if x > 0),
    }

def platform_feats(games):
    F3 = sum(sum(g['daily_visits'][:3]) for g in games)
    L3 = sum(sum(g['daily_visits'][-3:]) for g in games)
    F7 = sum(sum(g['daily_visits'][:7]) for g in games)
    L7 = sum(sum(g['daily_visits'][-7:]) for g in games)
    return {'g3': (L3/F3) if F3 > 0 else 0.0,
            'g77': ((L7-F7)/F7) if F7 > 0 else 0.0}

def load_all():
    data = {}
    for cid in CASES:
        date, games = load_case(cid)
        pf = platform_feats(games)
        for g in games:
            g['_f'] = game_feats(g)
        data[cid] = {'date': date, 'games': games, 'pf': pf,
                     'breakouts': [g['id'] for g in games if g['_bo']]}
    return data

def norm_cdf(z):
    return 0.5*(1.0+math.erf(z/math.sqrt(2.0)))

def clip(x, lo, hi):
    return max(lo, min(hi, x))

def ols(X, y):
    """Plain OLS with intercept via normal equations (small, stdlib).
    Returns (beta, resid_sd, r2, residuals)."""
    n = len(X); p = len(X[0])
    A = [[1.0]+row for row in X]
    XtX = [[sum(A[k][i]*A[k][j] for k in range(n)) for j in range(p+1)] for i in range(p+1)]
    XtY = [sum(A[k][i]*y[k] for k in range(n)) for i in range(p+1)]
    M = [row[:] + [XtY[i]] for i, row in enumerate(XtX)]
    for c in range(p+1):
        piv = max(range(c, p+1), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        if abs(d) < 1e-12:
            raise ValueError('singular OLS')
        M[c] = [v/d for v in M[c]]
        for r in range(p+1):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f*b for a, b in zip(M[r], M[c])]
    beta = [M[i][p+1] for i in range(p+1)]
    pred = [sum(b*x for b, x in zip(beta, row)) for row in A]
    resid = [yy - pp for yy, pp in zip(y, pred)]
    ss_res = sum(r*r for r in resid); ym = sum(y)/n
    ss_tot = sum((yy-ym)**2 for yy in y)
    return beta, math.sqrt(ss_res/max(n-p-1, 1)), 1-ss_res/ss_tot, resid

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def list_len(g3, lengths=(6, 8, 10)):
    if g3 < 1.28: return lengths[0]
    if g3 < 1.48: return lengths[1]
    return lengths[2]

def faded_spike(f):
    """v23 faded-spike drop: peak > 3x median of other days and l3 < 1.5*peak."""
    return f['peak'] > 0 and f['peak'] > 3.0*f['omed'] and f['l3'] < 1.5*f['peak']

def eligible_games(data_cid):
    return [g for g in data_cid['games'] if g['visits'] < 25000 and not faded_spike(g['_f'])]

if __name__ == '__main__':
    data = load_all()
    for cid in CASES:
        d = data[cid]
        print(cid, KIND[cid], 'nbo=', len(d['breakouts']),
              'g3=%.4f g77=%.4f gate_dead=%s' % (d['pf']['g3'], d['pf']['g77'], dead_gate(d['pf'])))
    # outcome stats: future 30d totals
    import statistics
    for cid in ['p01','p03','p07']:
        ys = [g['_y30'] for g in data[cid]['games'] if g['visits'] < 25000]
        print(cid, 'y30 eligible: median=%d p90=%d max=%d n>=100k-gap... ' % (
            statistics.median(ys), sorted(ys)[int(0.9*len(ys))], max(ys)))
