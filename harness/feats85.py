"""Rich per-game features for lab-85, built on lab-better's features2 + HZ internals."""
import sys, math
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
import numpy as np
from common import median
from features2 import game_features2, FEAT2

def clip(x, lo, hi): return max(lo, min(hi, x))

def hz_internals(g, g_plat):
    """HZ1 slope/shrinkage quantities (fixed rho/s0/tau not needed here)."""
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
        s_res = math.sqrt(sum(r*r for r in resid)/max(1, m-2))
        se = s_res/math.sqrt(sxx) if sxx > 0 else 1.0
    else:
        s, s_res, se = 0.0, 0.5, 1.0
    return m3, s, s_res, se

def rich_features(games, pf):
    """Returns dict id -> feature dict (raw values, not standardized).
    Includes features2 (21), HZ internals, launch/newborn, creator, shape."""
    g3 = pf['g3']
    g_plat = math.log(max(g3, 1e-9))/11.0 if g3 > 0 else 0.0
    # creator aggregates over ALL games in snapshot
    from collections import defaultdict
    cr_games = defaultdict(list)
    for g in games:
        cr_games[g.get('creator')].append(g)
    out = {}
    for g in games:
        if g['visits'] >= 25000: continue
        dv = g['daily_visits']
        n = len(dv)
        f2 = game_features2(g)
        m3, s, s_res, se = hz_internals(g, g_plat)
        nz = [i for i, x in enumerate(dv) if x > 0]
        n_nz = len(nz)
        first_nz = nz[0] if nz else n
        # slope over nonzero days only (launch-aware)
        if n_nz >= 2:
            yy = [math.log1p(dv[i]) for i in nz]
            mm = len(yy); xm = (mm-1)/2.0; ym = sum(yy)/mm
            sxx = sum((i-xm)**2 for i in range(mm))
            s_nz = sum((i-xm)*(v-ym) for i, v in enumerate(yy))/sxx if sxx > 0 else 0.0
        else:
            s_nz = 0.0
        last1 = dv[-1] if n else 0
        prev1 = dv[-2] if n >= 2 else 0
        d2 = (dv[-1]/dv[-2]) if n >= 2 and dv[-2] > 0 else (2.0 if last1 > 0 else 0.0)
        d3 = (dv[-2]/dv[-3]) if n >= 3 and dv[-3] > 0 else (2.0 if n >= 3 and dv[-2] > 0 else 0.0)
        peak = max(dv) if dv else 0
        pidx = dv.index(peak) if peak > 0 else -1
        # streak of nonzero at end / zero-run at start
        streak = 0
        for x in reversed(dv):
            if x > 0: streak += 1
            else: break
        days = g.get('days_since_release') or 0
        gap = 100000 - g['visits']
        cr = cr_games.get(g.get('creator'), [])
        cr_n = len(cr)
        cr_l3 = sum(sum(x['daily_visits'][-3:]) for x in cr)
        cr_f3 = sum(sum(x['daily_visits'][:3]) for x in cr)
        cr_g3 = (cr_l3/cr_f3) if cr_f3 > 0 else 0.0
        f = dict(f2)
        f.update({
            'hz_s': s, 'hz_s_res': s_res, 'hz_se': se, 'hz_s_nz': s_nz,
            'm3': m3, 'log_m3': math.log1p(m3),
            'n_nz': float(n_nz), 'first_nz': float(first_nz),
            'age_vs_nz': float(days - n_nz),
            'd2': clip(d2, 0, 4), 'd3': clip(d3, 0, 4),
            'last1_prev': clip(last1/max(prev1,1), 0, 5),
            'peak_pos': float(pidx)/max(n-1,1),
            'peak_age': float(n-1-pidx),
            'streak': float(streak),
            'log_gap': math.log(max(gap,1)),
            'visits_frac': g['visits']/100000.0,
            'cr_n': float(cr_n),
            'cr_g3': clip(math.log(max(cr_g3, 0.05)), -3, 3) if cr_f3 > 0 else 0.0,
            'cr_max_l3': math.log1p(max([sum(x['daily_visits'][-3:]) for x in cr])) if cr else 0.0,
            'cv_all': f2.get('cv', 0.0) if 'cv' in f2 else 0.0,
        })
        # interactions
        f['s_x_days'] = s * math.log1p(days)
        f['s_x_new'] = s * f2['new_track']
        f['pcross_x_new'] = 0.0  # filled by caller (needs P_cross)
        out[g['id']] = f
    return out

FEAT85 = FEAT2 + ['hz_s','hz_s_res','hz_se','hz_s_nz','m3','log_m3','n_nz','first_nz',
                  'age_vs_nz','d2','d3','last1_prev','peak_pos','peak_age','streak',
                  'log_gap','visits_frac','cr_n','cr_g3','cr_max_l3',
                  's_x_days','s_x_new']
