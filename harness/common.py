"""Shared data/feature/scoring utilities for the Radar lab."""
import json, math, os

KIT = '/home/hatch/workspace/makefun/radar-work/kit-new'
CASES = ['p01','p02','p03','p04','p05','p06','p07','p08','p09','p10','p11','p12']
# week-kind assignment used for proxy estimation (p05 counted as normal,
# reproducing the team's v23 proxy of 52.0 exactly)
KIND = {'p01':'quiet','p02':'quiet','p03':'quiet',
        'p04':'normal','p05':'normal','p06':'normal',
        'p07':'viral','p08':'viral','p09':'viral',
        'p10':'dead','p11':'dead','p12':'dead'}

def load_case(cid):
    inp = json.load(open(f'{KIT}/examples/input/{cid}.in'))
    ref = json.load(open(f'{KIT}/examples/reference/{cid}.out'))
    games = inp['games']
    bo = set(ref['breakouts'])
    outcomes = ref['outcomes']
    for g in games:
        g['_bo'] = g['id'] in bo
        g['_out'] = outcomes[g['id']]
    return inp['snapshot_date'], games

def score(picks, breakouts):
    """Official scoring formula. picks: ordered list of ids; breakouts: set/list."""
    T = list(breakouts)
    if len(T) == 0:
        return 1.0 if len(picks) == 0 else 0.0
    tset = set(T)
    num = sum(1.0/math.log2(i+2) for i, p in enumerate(picks) if p in tset)
    denom_n = max(len(picks), min(len(T), 10))
    den = sum(1.0/math.log2(i+2) for i in range(denom_n))
    return num/den

def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0: return 0.0
    return xs[n//2] if n % 2 == 1 else 0.5*(xs[n//2-1]+xs[n//2])

def game_features(g):
    """All per-game features computable from the snapshot alone."""
    dv = g['daily_visits']
    n = len(dv)
    visits = g['visits']
    f3 = sum(dv[:3]); l3 = sum(dv[-3:])
    f7 = sum(dv[:7]); l7 = sum(dv[-7:])
    tot = sum(dv)
    last1 = dv[-1]
    mean3 = l3/3.0; mean7 = l7/7.0; meanall = tot/n if n else 0.0
    meanf3 = f3/3.0; meanf7 = f7/7.0
    gap = 100000 - visits  # visits still needed
    def need(rate):  # required multiple of current daily rate sustained 30d
        return gap/(rate*30.0) if rate > 0 else float('inf')
    # linear slope over the window (per-day), normalized by mean level
    if n >= 2 and meanall > 0:
        xs = list(range(n)); xm = sum(xs)/n; ym = meanall
        sxy = sum((x-xm)*(y-ym) for x, y in zip(xs, dv))
        sxx = sum((x-xm)**2 for x in xs)
        slope = (sxy/sxx)/meanall if sxx > 0 else 0.0
    else:
        slope = 0.0
    peak = max(dv) if dv else 0
    med = median(dv)
    # neighbors of the (first) peak day for isolated-peak detection
    if peak > 0:
        pi = dv.index(peak)
        neigh = []
        if pi > 0: neigh.append(dv[pi-1])
        if pi < n-1: neigh.append(dv[pi+1])
        nmed = median(neigh) if neigh else 0.0
        iso = peak/(nmed if nmed > 0 else 1.0)
    else:
        iso = 0.0
    others = [x for x in dv if x != peak] if peak > 0 else dv[:]
    omed = median([x for x in dv if x < peak]) if any(x < peak for x in dv) else med
    return {
        'visits': visits, 'log_visits': math.log1p(visits),
        'favshare': (g['favorites']/visits) if visits > 0 else 0.0,
        'session': g.get('avg_session_min') or 0.0,
        'days': g.get('days_since_release') or 0,
        'log_days': math.log1p(g.get('days_since_release') or 0),
        'f3': f3, 'l3': l3, 'f7': f7, 'l7': l7, 'last1': last1,
        'mean3': mean3, 'mean7': mean7, 'meanall': meanall,
        'g3g': (l3/f3) if f3 > 0 else (float('inf') if l3 > 0 else 0.0),   # per-game last3/first3
        'g7g': (l7/f7) if f7 > 0 else (float('inf') if l7 > 0 else 0.0),
        'need3': need(mean3), 'need7': need(mean7), 'need1': need(last1),
        'log_need3': math.log(max(need(mean3), 1e-9)) if mean3 > 0 else 9.0,
        'log_need7': math.log(max(need(mean7), 1e-9)) if mean7 > 0 else 9.0,
        'slope': slope,
        'trend3': (mean3/meanf3) if meanf3 > 0 else (float('inf') if mean3 > 0 else 0.0),
        'last1_ratio': (last1/meanall) if meanall > 0 else 0.0,
        'peak_ratio': (peak/med) if med > 0 else (float('inf') if peak > 0 else 0.0),
        'fade': (l3/(3.0*peak)) if peak > 0 else 0.0,   # last-3 mean as share of peak day
        'iso': iso,
        'cv': ( (sum((x-meanall)**2 for x in dv)/n)**0.5 / meanall ) if meanall > 0 and n else 0.0,
        'new_track': 1.0 if f3 == 0 else 0.0,
        'zero_days': sum(1 for x in dv if x == 0),
    }

def platform_features(games):
    F3 = sum(sum(g['daily_visits'][:3]) for g in games)
    L3 = sum(sum(g['daily_visits'][-3:]) for g in games)
    F7 = sum(sum(g['daily_visits'][:7]) for g in games)
    L7 = sum(sum(g['daily_visits'][-7:]) for g in games)
    return {
        'g3': (L3/F3) if F3 > 0 else 0.0,
        'g77': ((L7-F7)/F7) if F7 > 0 else 0.0,
    }

def load_all():
    data = {}
    for cid in CASES:
        date, games = load_case(cid)
        pf = platform_features(games)
        for g in games:
            g['_f'] = game_features(g)
        data[cid] = {'date': date, 'games': games, 'pf': pf,
                     'breakouts': [g['id'] for g in games if g['_bo']]}
    return data

def proxy_points(per_case):
    """Expected hidden points /100 under the team definition:
    quiet 6 tests (2/bar), normal 3 (1/bar), viral 6 (2/bar), bars 0.2/0.4/0.6,
    6 pts each; dead 2 tests x 5 pts passed iff empty output.
    per_case: dict cid -> score (for dead cases the score already encodes
    empty=1 / nonempty=0 via the official formula)."""
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per_case[c] >= bar)/len(cs)
    pts = 0.0
    pts += 6*2*sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    pts += 6*1*sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    pts += 6*2*sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    dead = [c for c in CASES if KIND[c] == 'dead']
    pts += 10.0*sum(1 for c in dead if per_case[c] >= 1.0)/len(dead)
    return pts

def bar_profile(per_case):
    """(>=0.2, >=0.4, >=0.6) counts over the 9 breakout cases p01-p09."""
    bs = [c for c in CASES if KIND[c] != 'dead']
    return tuple(sum(1 for c in bs if per_case[c] >= b) for b in (0.2, 0.4, 0.6))

if __name__ == '__main__':
    data = load_all()
    for cid in CASES:
        d = data[cid]
        print(cid, KIND[cid], 'nbo=', len(d['breakouts']),
              'g3=%.4f g77=%.4f' % (d['pf']['g3'], d['pf']['g77']))
