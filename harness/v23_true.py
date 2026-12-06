"""TRUE v23 component scores, re-implemented in the lab from the validated
build (Yuko-verified sha 34e45cbc…, ninahamdah/makefun-undervisited-radar,
commit d89a140 = local 2f9a102) — the same algorithm, written fresh here
for evaluation. Returns id -> score in [0, 1] (higher = better),
i.e. 1 - percentile, percentile 0 = best. Faded-spike-dropped games get
-1.0 (below every kept game).

Validated v23 recap (differs from lab-better/main.py v23_scores):
- rank-sum WITHIN track: per column order best-first (ties by id),
  add weight*position; order by rank-sum (ties by id);
  percentile = position/(n-1), 0 = best.
- faded spike drop: peak > 3*max(median(others),1) AND last3 < 0.5*peak
  (last3 is the 3-day SUM vs the peak DAY value — NOT 1.5*peak).
- isolated peak: +0.25 on the final percentile (0=best scale), cap 1.0.
- need = ((l3/3)*30)/room, room = 100000-visits; youth = -max(1, days).
- NEW weights: need 2, last3 1, favshare 2, session 2.
  MATURE weights: growth 2, need 2, favshare 1, session 1, youth 1.
"""
import math

def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid-1] + s[mid]) / 2.0

def _track_percentiles(members, weights):
    rank_sum = {p['id']: 0.0 for p in members}
    for column, weight in weights.items():
        order = sorted(members, key=lambda p: (-p[column], p['id']))
        for pos, p in enumerate(order):
            rank_sum[p['id']] += weight * pos
    order = sorted(members, key=lambda p: (rank_sum[p['id']], p['id']))
    denom = max(len(members) - 1, 1)
    return {p['id']: i / denom for i, p in enumerate(order)}

def _is_faded_spike(daily, last3):
    if len(daily) < 4:
        return False
    peak = max(daily)
    if peak <= 0:
        return False
    idx = daily.index(peak)
    others = daily[:idx] + daily[idx+1:]
    return (peak > 3.0 * max(_median(others), 1.0)
            and last3 < 0.5 * peak)

def _peak_isolation_ratio(daily):
    if len(daily) < 2:
        return 1.0
    peak = max(daily)
    if peak <= 0:
        return 1.0
    idx = daily.index(peak)
    neigh = []
    if idx > 0:
        neigh.append(daily[idx-1])
    if idx + 1 < len(daily):
        neigh.append(daily[idx+1])
    if not neigh:
        return 1.0
    return peak / max(_median(neigh), 1.0)

NEW_W = {'need': 2.0, 'last3': 1.0, 'favshare': 2.0, 'session': 2.0}
MAT_W = {'growth': 2.0, 'need': 2.0, 'favshare': 1.0, 'session': 1.0, 'youth': 1.0}

def v23_true_scores(games):
    """id -> 1-percentile (higher = better) for KEPT games only.
    Faded-spike-dropped games are absent (blend callers: .get(id, -1.0))."""
    pool = []
    for g in games:
        visits = g.get('visits', 0)
        if visits >= 25000:
            continue
        daily = g.get('daily_visits') or []
        f3 = sum(daily[:3]); l3 = sum(daily[-3:])
        f7 = sum(daily[:7]); l7 = sum(daily[-7:])
        if _is_faded_spike(daily, l3):
            continue
        room = 100000 - visits
        need = ((l3/3.0)*30.0)/room if (l3 > 0 and room > 0) else 0.0
        try:
            days = max(1, int(g.get('days_since_release') or 1))
        except (TypeError, ValueError):
            days = 1
        pool.append({
            'id': str(g.get('id')), 'first3': f3, 'last3': l3,
            'growth': (l7/f7) if f7 > 0 else 0.0,
            'favshare': (g.get('favorites', 0)/visits) if visits > 0 else 0.0,
            'session': float(g.get('avg_session_min', 0.0)),
            'need': need, 'youth': -days,
            'isolated': _peak_isolation_ratio(daily) > 2.0,
        })
    pct = {}
    for track, weights in (('new', NEW_W), ('mature', MAT_W)):
        members = [p for p in pool if (p['first3'] == 0) == (track == 'new')]
        if members:
            pct.update(_track_percentiles(members, weights))
    for p in pool:
        if p['isolated']:
            pct[p['id']] = min(1.0, pct[p['id']] + 0.25)
    out = {}
    for p in pool:
        out[p['id']] = 1.0 - pct[p['id']]
    return out

def v23_true_picks(games):
    """Full validated-v23 picks (gate + lengths 6/8/10), for verification."""
    F3 = sum(sum(g.get('daily_visits', [])[:3]) for g in games)
    L3 = sum(sum(g.get('daily_visits', [])[-3:]) for g in games)
    F7 = sum(sum(g.get('daily_visits', [])[:7]) for g in games)
    L7 = sum(sum(g.get('daily_visits', [])[-7:]) for g in games)
    g3 = (L3/3.0)/max(F3/3.0, 1.0)
    g77 = ((L7-F7)/F7) if F7 > 0 else (1.0 if L7 > 0 else 0.0)
    if g3 < 1.08 and g77 < 0.07:
        return []
    k = 6 if g3 < 1.28 else (8 if g3 < 1.48 else 10)
    sc = v23_true_scores(games)
    return [i for i, s in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
