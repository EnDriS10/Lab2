"""Datos y estadística de la Run 1 (única serie usada en este informe). Lo importan fig_informe.py, tablas_informe.py y mano_analisis.py.
Todo se ejecuta desde la raíz del proyecto."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path('.'); RES = BASE / 'data' / 'resultados' / 'run1'
cfg = json.load(open(RES / 'config_y_resultados.json'))
G, R, SR = cfg['G'], cfg['R_POLEA'], cfg['S_R_POLEA']
SM = cfg['S_M_COLG']                       # kg: incertidumbre de la masa colgante
SM_G = SM * 1e3                            # g (eje x de las figuras)
TEO = {'disco': cfg['I_d_teo'], 'anillo': cfg['I_d_teo'] + cfg['I_r_teo'], 'anillo_solo': cfg['I_r_teo']}
STEO = {'disco': cfg['s_d_teo'], 'anillo': math.hypot(cfg['s_d_teo'], cfg['s_r_teo']), 'anillo_solo': cfg['s_r_teo']}
NOM = {'disco': 'Disco (+ sensor)', 'anillo': 'Disco + anillo (+ sensor)', 'anillo_solo': 'Anillo solo'}
UMBRAL = 25.0   # % de par perdido por fricción por encima del cual se excluye una masa

d = pd.read_csv(RES / 'friccion' / 'I_por_run_con_y_sin_friccion.dat', sep='\t')
reg = pd.read_csv(RES / 'regresiones_por_run.csv')[['objeto', 'masa_g', 'r2']]
eq = pd.read_csv(RES / 'friccion' / 'equilibrio_y_exclusion.csv')[['objeto', 'masa_g', 'm_sobre_meq', 'frac_fric_pct', 'sesgo_I_pct', 'z_loo']]
d = d.merge(reg, on=['objeto', 'masa_g']).merge(eq, on=['objeto', 'masa_g'])
d['excl'] = d.frac_fric_pct > UMBRAL
fric = cfg['fric']; equil = cfg['equilibrio']

def std1(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return x.std(ddof=1) if len(x) > 1 else np.nan

def serie(obj):
    """masa, I, s_I, I_corr, s_I_corr y excl para 'disco', 'anillo' o 'anillo_solo' (anillo = disco+anillo − disco a igual masa)."""
    if obj != 'anillo_solo':
        x = d[d.objeto == obj].sort_values('masa_g'); return x
    a = d[d.objeto == 'disco'].set_index('masa_g'); b = d[d.objeto == 'anillo'].set_index('masa_g'); c = sorted(set(a.index) & set(b.index))
    out = pd.DataFrame({'masa_g': c})
    for col in ('I', 'I_corr'):
        out[col] = [b.loc[m, col] - a.loc[m, col] for m in c]
        out['s_' + col] = [math.hypot(b.loc[m, 's_' + col], a.loc[m, 's_' + col]) for m in c]
    out['excl'] = [bool(a.loc[m, 'excl'] or b.loc[m, 'excl']) for m in c]
    return out

def resumen(obj):
    """Media y desviación típica (n−1) de I y de I_corr sobre las masas válidas; σ sistemático por el radio de la polea (I ∝ r)."""
    s = serie(obj); u = s[~s.excl]
    out = dict(n=len(u), I=u.I.mean(), sI=std1(u.I), Ic=u.I_corr.mean(), sIc=std1(u.I_corr))
    out['sist'] = out['Ic'] * SR / R
    out['teo'], out['steo'] = TEO[obj], STEO[obj]
    out['dif'] = 100 * (out['Ic'] - out['teo']) / out['teo']
    out['dif_sin'] = 100 * (out['I'] - out['teo']) / out['teo']
    tot = math.sqrt(out['sIc'] ** 2 + out['sist'] ** 2 + out['steo'] ** 2)
    out['stot'] = tot; out['z'] = (out['Ic'] - out['teo']) / tot
    return out
