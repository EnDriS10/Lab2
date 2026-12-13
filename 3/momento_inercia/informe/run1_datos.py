"""Datos y estadística de la Run 1 (única serie usada en este informe). Lo importan fig_informe.py, tablas_informe.py y mano_analisis.py.
Todo se ejecuta desde la raíz del proyecto."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path('.'); RES = BASE / 'data' / 'resultados' / 'run1'
cfg = json.load(open(RES / 'config_y_resultados.json'))
G, SR = cfg['G'], cfg['S_R_POLEA']
R = 0.014                                  # m: radio efectivo de la polea usado en el informe (el cuaderno 01 usó 15 mm; α no depende de r)
SM = cfg['S_M_COLG']                       # kg: incertidumbre de la masa colgante
SM_G = SM * 1e3                            # g (eje x de las figuras)
TEO = {'disco': cfg['I_d_teo'], 'anillo': cfg['I_d_teo'] + cfg['I_r_teo'], 'anillo_solo': cfg['I_r_teo']}
STEO = {'disco': cfg['s_d_teo'], 'anillo': math.hypot(cfg['s_d_teo'], cfg['s_r_teo']), 'anillo_solo': cfg['s_r_teo']}
NOM = {'disco': 'Disco (+ sensor)', 'anillo': 'Disco + anillo (+ sensor)', 'anillo_solo': 'Anillo solo'}
UMBRAL = 25.0   # % de par perdido por fricción por encima del cual se excluye una masa

d0 = pd.read_csv(RES / 'friccion' / 'I_por_run_con_y_sin_friccion.dat', sep='\t')[['objeto', 'masa_g', 'alpha', 's_alpha']]
reg = pd.read_csv(RES / 'regresiones_por_run.csv')[['objeto', 'masa_g', 'r2']]
from scipy import stats

def inercia(alpha, s_alpha, m, r=R, sm=SM, sr=SR):
    """I = r m (g − α r)/α y su σ (propagación sobre α, m y r), como en el cuaderno 01."""
    I = r * m * (G - alpha * r) / alpha
    dIda = -r * m * G / alpha ** 2; dIdm = r * (G - alpha * r) / alpha; dIdr = m * G / alpha - 2 * r * m
    return I, np.sqrt((dIda * s_alpha) ** 2 + (dIdm * sm) ** 2 + (dIdr * sr) ** 2)

d0['m'] = d0.masa_g / 1000
d0['tau'] = d0.m * (G - d0.alpha * R) * R
d0['I'], d0['s_I'] = inercia(d0.alpha.values, d0.s_alpha.values, d0.m.values)
fric = {}
for o in ('disco', 'anillo'):                      # regresión τ = I α + τ_f con todas las masas
    x = d0[d0.objeto == o]; q = stats.linregress(x.alpha.values, x.tau.values)
    fric[o] = dict(I_fr=q.slope, s_I_fr=q.stderr, tau_f=q.intercept, s_tau_f=q.intercept_stderr, r2=q.rvalue ** 2, n=len(x))
d0['I_corr'] = np.nan; d0['s_I_corr'] = np.nan
for o, f in fric.items():
    k = d0.objeto == o; al, sal = d0.loc[k, 'alpha'], d0.loc[k, 's_alpha']
    d0.loc[k, 'I_corr'] = (d0.loc[k, 'tau'] - f['tau_f']) / al
    d0.loc[k, 's_I_corr'] = np.sqrt(d0.loc[k, 's_I'] ** 2 + (f['s_tau_f'] / al) ** 2 + (f['tau_f'] * sal / al ** 2) ** 2)

def _z_loo(sub, k):
    otros = sub.drop(index=k); x, y = otros.alpha.values, otros.tau.values; n = len(x); b, a = np.polyfit(x, y, 1)
    s = np.sqrt(np.sum((y - (a + b * x)) ** 2) / (n - 2)); x0 = sub.loc[k, 'alpha']
    return (sub.loc[k, 'tau'] - (a + b * x0)) / (s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
equil = {}; filas = []
for o, f in fric.items():
    sub = d0[d0.objeto == o].sort_values('masa_g'); m_eq = f['tau_f'] / (G * R) * 1e3
    equil[o] = dict(m_eq_g=m_eq, s_m_eq_g=np.hypot(f['s_tau_f'] / (G * R), f['tau_f'] / (G * R) * SR / R) * 1e3)
    for k, r in sub.iterrows():
        filas.append(dict(objeto=o, masa_g=r.masa_g, frac_fric_pct=100 * f['tau_f'] / r.tau, m_sobre_meq=r.masa_g / m_eq,
                          sesgo_I_pct=100 * (r.I - r.I_corr) / r.I_corr, z_loo=_z_loo(sub, k)))
d = d0.merge(reg, on=['objeto', 'masa_g']).merge(pd.DataFrame(filas), on=['objeto', 'masa_g'])
d['excl'] = (d.frac_fric_pct > UMBRAL) | (d.z_loo.abs() > 3.0)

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
