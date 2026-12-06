"""Extended feature set v2 + v23-replica component score."""
import math
import numpy as np
from common import median

def clip(x, lo, hi): return max(lo, min(hi, x))

def game_features2(g):
    dv = g['daily_visits']
    n = len(dv)
    visits = g['visits']
    gap = 100000 - visits
    f3 = sum(dv[:3]); l3 = sum(dv[-3:])
    f7 = sum(dv[:7]); l7 = sum(dv[-7:])
    mean3 = l3/3.0; mean7 = l7/7.0
    last1 = dv[-1]
    nz3 = sum(1 for x in dv[-3:] if x > 0)
    nz7 = sum(1 for x in dv[-7:] if x > 0)
    rate_act3 = l3/nz3 if nz3 else 0.0
    rate_act7 = l7/nz7 if nz7 else 0.0
    days = g.get('days_since_release') or 0
    life_rate = visits/days if days > 0 else 0.0
    def proj_frac(rate):
        return math.log(max(rate*30.0, 1e-9)/gap) if gap > 0 else 0.0
    # growth factor per day from first3->last3 centres (11 days apart)
    if f3 > 0 and l3 > 0:
        r = (mean3/(f3/3.0))**(1.0/11.0)
    else:
        r = 1.0
    r = clip(r, 0.90, 1.30)
    # geometric projection of next 30 days at rate mean3 growing by r
    if r == 1.0:
        proj30 = mean3*30.0
    else:
        proj30 = mean3 * r*(r**30 - 1.0)/(r - 1.0)
    proj_g = math.log(max(visits + proj30, 1.0)/100000.0)
    # log-space slope over last 7 days
    y = [math.log1p(x) for x in dv[-7:]]
    m = len(y); xm = (m-1)/2.0; ym = sum(y)/m
    sxx = sum((i-xm)**2 for i in range(m))
    logslope = sum((i-xm)*(v-ym) for i, v in enumerate(y))/sxx if sxx > 0 else 0.0
    prev4 = sum(dv[-7:-3])/4.0 if n >= 7 else (sum(dv[:-3])/max(1, n-3) if n > 3 else 0.0)
    accel = (mean3/prev4) if prev4 > 0 else (2.0 if mean3 > 0 else 0.0)
    peak = max(dv) if dv else 0
    med = median(dv)
    favshare = (g['favorites']/visits) if visits > 0 else 0.0
    return {
        'pf1': proj_frac(last1),          # log projected fraction, last-day rate
        'pf3': proj_frac(mean3),          # last-3 rate
        'pf7': proj_frac(mean7),          # last-7 rate
        'pfa3': proj_frac(rate_act3),     # active-days rate (new launches)
        'pfa7': proj_frac(rate_act7),
        'pflife': proj_frac(life_rate),   # lifetime rate
        'proj_g': proj_g,                 # log projected total/100k under growth
        'log_last1': math.log1p(last1),
        'log_mean3': math.log1p(mean3),
        'last1_ratio': clip(last1/(sum(dv)/n), 0, 5) if sum(dv) > 0 else 0.0,
        'lg3': math.log(clip(l3/f3, 0.05, 20.0)) if f3 > 0 else 0.0,
        'lg7': math.log(clip(l7/f7, 0.05, 20.0)) if f7 > 0 else 0.0,
        'logslope': clip(logslope, -0.6, 0.6),
        'accel': clip(math.log(max(accel, 1e-9)), -2, 2),
        'favshare': favshare*10,
        'session': (g.get('avg_session_min') or 0.0)/10.0,
        'log_days': math.log1p(days),
        'young': 1.0 if 1 <= days <= 4 else 0.0,
        'new_track': 1.0 if f3 == 0 else 0.0,
        'fade': (mean3/peak) if peak > 0 else 0.0,
        'peak_ratio': clip(math.log(max(peak/med, 1e-9)), -3, 3) if med > 0 else 0.0,
        'r_est': r,
    }

FEAT2 = ['pf1','pf3','pf7','pfa3','pfa7','pflife','proj_g','log_last1','log_mean3',
         'last1_ratio','lg3','lg7','logslope','accel','favshare','session',
         'log_days','young','new_track','fade','peak_ratio']

def build2(data):
    from common import CASES
    out = {}
    for cid in CASES:
        d = data[cid]
        ids, X, y = [], [], []
        for g in d['games']:
            if g['visits'] >= 25000: continue
            f = game_features2(g)
            ids.append(g['id'])
            X.append([f[k] for k in FEAT2])
            y.append(1 if g['_bo'] else 0)
        out[cid] = (ids, np.array(X, float), np.array(y, float), d['pf'])
    return out

def pct_transform(X):
    """Within-snapshot percentile (midrank) of each column."""
    n = len(X)
    if n <= 1: return np.full_like(X, 0.5)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n)
        i = 0
        sc = col[order]
        while i < n:
            k = i
            while k + 1 < n and sc[k+1] == sc[i]: k += 1
            ranks[order[i:k+1]] = 0.5*(i+k)/(n-1)
            i = k + 1
        out[:, j] = ranks
    return out

# ---- v23 replica (best-match reading) component score ----
def _pct_map(pairs):
    n = len(pairs)
    if n == 0: return {}
    if n == 1: return {pairs[0][0]: 1.0}
    order = sorted(range(n), key=lambda i: pairs[i][1])
    out = {}
    for pos, i in enumerate(order):
        out[pairs[i][0]] = pos/(n-1)
    return out

def v23_scores(games, pf):
    """Returns dict id -> merged raw v23 score (strict pct, raw merge,
    fade-mean drop, isolated-peak -0.25). Eligible games only."""
    kept = []
    for g in games:
        if g['visits'] >= 25000: continue
        dv = g['daily_visits']
        f3 = sum(dv[:3]); l3 = sum(dv[-3:]); f7 = sum(dv[:7]); l7 = sum(dv[-7:])
        peak = max(dv) if dv else 0
        if len(dv) >= 4 and peak > 0:
            others = [x for k, x in enumerate(dv) if k != dv.index(peak)]
            if peak > 3.0*median(others) and l3 < 1.5*peak:
                continue
        kept.append((g, f3, l3, f7, l7, peak))
    scored = {}
    for track_new in (True, False):
        members = [e for e in kept if (e[1] == 0) == track_new]
        if not members: continue
        F = {}
        for (g, f3, l3, f7, l7, peak) in members:
            gap = 100000 - g['visits']
            need = ((l3/3.0)*30.0)/gap if gap > 0 else 0.0
            F[g['id']] = (need, (g['favorites']/g['visits']) if g['visits'] > 0 else 0.0,
                          g.get('avg_session_min') or 0.0,
                          (l7/f7) if f7 > 0 else 0.0,
                          -(g.get('days_since_release') or 0))
        ids = [e[0]['id'] for e in members]
        if track_new:
            pn = _pct_map([(i, F[i][0]) for i in ids])
            pl = _pct_map([(e[0]['id'], e[2]) for e in members])
            pfv = _pct_map([(i, F[i][1]) for i in ids])
            ps = _pct_map([(i, F[i][2]) for i in ids])
            for e in members:
                i = e[0]['id']
                scored[i] = (e[0], 2*pn[i] + 1*pl[i] + 2*pfv[i] + 2*ps[i], e[5])
        else:
            pg = _pct_map([(i, F[i][3]) for i in ids])
            pn = _pct_map([(i, F[i][0]) for i in ids])
            pfv = _pct_map([(i, F[i][1]) for i in ids])
            ps = _pct_map([(i, F[i][2]) for i in ids])
            py = _pct_map([(i, F[i][4]) for i in ids])
            for e in members:
                i = e[0]['id']
                scored[i] = (e[0], 2*pg[i] + 2*pn[i] + 1*pfv[i] + 1*ps[i] + 1*py[i], e[5])
    out = {}
    for i, (g, s, peak) in scored.items():
        dv = g['daily_visits']
        if peak > 0 and len(dv) >= 3:
            pi = dv.index(peak)
            neigh = []
            if pi > 0: neigh.append(dv[pi-1])
            if pi < len(dv)-1: neigh.append(dv[pi+1])
            if neigh and peak > 2.0*median(neigh):
                s -= 0.25
        out[i] = s
    return out
