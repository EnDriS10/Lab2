"""Análisis de la balanza de corriente (L2-1): ajustes, incertidumbres, figuras y tablas/macros LaTeX.
Uso (desde la raíz del proyecto, tras extraer_datos.py):  python codigo/analisis_balanza.py
Salida: informe/figs/*.pdf, informe/tex/*.tex, informe/numeros.tex, data/resultados.json"""
import json, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

P = json.load(open('data/parametros.json')); g = P['g']
C1, CM, CG = '#1b5fa6', '#2a8c4a', '#555555'
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
OUT, TEX = 'informe/figs/', 'informe/tex/'
R = {}
DL = 5e-5          # m: incertidumbre de la longitud del hilo L (0,05 mm)
STH = math.radians(0.5)   # rad: incertidumbre de lectura del ángulo (0,5°)
DL_BOBINA = 5e-5   # m: incertidumbre del lado l de la bobina (0,05 mm)

def fe(v, s, scale=1.0, d_extra=0):
    """'v ± s' con 1 cifra significativa en la incertidumbre."""
    v, s = v / scale, s / scale; e = math.floor(math.log10(s)); s1 = round(s / 10 ** e) * 10 ** e
    e = math.floor(math.log10(s1)); d = max(0, -e) + d_extra
    return f'{v:.{d}f} \\pm {s1:.{d}f}'
def ols(x, y):
    """Mínimos cuadrados y = a + b x; errores a partir de los residuos; R²."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x)
    A = np.vstack([np.ones(n), x]).T; (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (a + b * x); ssr = np.sum(res ** 2); s_y = math.sqrt(ssr / (n - 2)); Sxx = np.sum((x - x.mean()) ** 2)
    return dict(a=a, sa=s_y * math.sqrt(1 / n + x.mean() ** 2 / Sxx), b=b, sb=s_y / math.sqrt(Sxx), r2=1 - ssr / np.sum((y - y.mean()) ** 2), n=n, res=res, ssr=ssr)
def wls(x, y, w):
    """Mínimos cuadrados ponderados y = a + b x con pesos w = 1/σ²; errores de la matriz de covarianza; χ²_red."""
    A = np.c_[np.ones(len(x)), x]; cov = np.linalg.inv(A.T @ (w[:, None] * A)); a, b = cov @ A.T @ (w * y); res = y - a - b * x; chi = np.sum(w * res ** 2)
    return dict(a=a, sa=math.sqrt(cov[0, 0]), b=b, sb=math.sqrt(cov[1, 1]), n=len(x), res=res, chi=chi / (len(x) - 2), r2=1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))
dF = g * 2 * P['p1_d1']['res_balanza_g'] / 1000                 # N: incertidumbre instrumental de F (2 lecturas de 0,01 g)
def chi2red(f): return f['ssr'] / dF ** 2 / (f['n'] - 2)

# ---------------------------------------------------------------- Longitud variable (I fija)
q = P['p1_d1']; d1 = pd.read_csv('data/p1_d1.csv'); I1, dI1 = q['I_A'], q['dI']
d1['dm_g'] = d1.masa_g - q['m0_g']; d1['F_N'] = d1.dm_g * g / 1000
f1 = ols(d1.L_cm.values / 100, d1.F_N.values); B1 = f1['b'] / I1; sB1 = math.hypot(f1['sb'] / I1, f1['b'] * dI1 / I1 ** 2)
# ---------------------------------------------------------------- Corriente variable (L fija)
q2 = P['p2_d1']; d2 = pd.read_csv('data/p2_d1.csv'); L2 = q2['L_m']; d2['dm_g'] = d2.masa_g - q2['m0_g']; d2['F_N'] = d2.dm_g * g / 1000
f2 = ols(d2.I_A.values, d2.F_N.values); B2 = f2['b'] / L2; sB2 = math.hypot(f2['sb'] / L2, f2['b'] * DL / L2 ** 2)
z12 = abs(B1 - B2) / math.hypot(sB1, sB2)
# ---------------------------------------------------------------- Ajuste conjunto F = B·I·L por el origen
x = np.r_[d1.L_cm.values / 100 * I1, d2.I_A.values * L2]; F = np.r_[d1.F_N.values, d2.F_N.values]
BJ = np.sum(x * F) / np.sum(x ** 2); sfit = dF / math.sqrt(np.sum(x ** 2)); chiJ = np.sum(((F - BJ * x) / dF) ** 2); dofJ = len(x) - 1
sBJ = math.sqrt(sfit ** 2 + (BJ * dI1 / I1) ** 2 + (BJ * DL / L2) ** 2)
fj = ols(x, F); r2J = 1 - np.sum((F - BJ * x) ** 2) / np.sum((F - F.mean()) ** 2)
# ---------------------------------------------------------------- Bobina: F(θ)
q4 = P['p4_d1']; N, l, I4, dI4, dl = q4['N'], q4['l_m'], q4['I_A'], q4['dI'], DL_BOBINA
d4 = pd.read_csv('data/p4_d1.csv'); d4['dm_g'] = d4.masa_g - q4['m0_g']; d4['F_N'] = d4.dm_g * g / 1000; d4['sin'] = np.sin(np.radians(d4.theta_deg))
k = N * l * I4
def Bof(b, sb): return b / k, math.sqrt((sb / k) ** 2 + (b * dI4 / (N * l * I4 ** 2)) ** 2 + (b * dl / (N * l ** 2 * I4)) ** 2)
# σ_F,i^2 = ΔF^2 + (b cosθ σθ)^2 (balanza + ángulo); b se itera hasta converger
b_it = ols(d4['sin'].values, d4.F_N.values)['b']
for _ in range(10):
    sF4 = np.sqrt(dF ** 2 + (b_it * np.cos(np.radians(d4.theta_deg.values)) * STH) ** 2); f4 = wls(d4['sin'].values, d4.F_N.values, 1 / sF4 ** 2); b_it = f4['b']
B4, sB4 = Bof(f4['b'], f4['sb'])
fun = lambda th, A, th0: A * np.sin(np.radians(th - th0))
(A, th0), cov = curve_fit(fun, d4.theta_deg.values, d4.F_N.values, p0=[f4['b'], 0], sigma=sF4, absolute_sigma=True); sA, sth0 = np.sqrt(np.diag(cov)); BA, sBA = Bof(A, sA)
chiA = np.sum(((d4.F_N.values - fun(d4.theta_deg.values, A, th0)) / sF4) ** 2) / (len(d4) - 2)
pos, neg = d4.theta_deg.values >= 0, d4.theta_deg.values <= 0
fpos, fneg = wls(d4['sin'].values[pos], d4.F_N.values[pos], 1 / sF4[pos] ** 2), wls(d4['sin'].values[neg], d4.F_N.values[neg], 1 / sF4[neg] ** 2)
Bp, sBp = Bof(fpos['b'], fpos['sb']); Bn, sBn = Bof(fneg['b'], fneg['sb']); zint = abs(Bp - Bn) / math.hypot(sBp, sBn)
R.update(dF_N=dF, longitud=dict(b=f1['b'], sb=f1['sb'], a=f1['a'], sa=f1['sa'], r2=f1['r2'], B_T=B1, sB_T=sB1), corriente=dict(b=f2['b'], sb=f2['sb'], a=f2['a'], sa=f2['sa'], r2=f2['r2'], B_T=B2, sB_T=sB2),
         conjunto=dict(B_T=BJ, sB_T=sBJ, chi2=chiJ, dof=dofJ), bobina=dict(b=f4['b'], sb=f4['sb'], a=f4['a'], sa=f4['sa'], r2=f4['r2'], B_T=B4, sB_T=sB4, theta0=th0, B_desfase_T=BA))
json.dump(R, open('data/resultados.json', 'w'), indent=1, default=float)

# ---------------------------------------------------------------- Figuras
def resid(ax, x, r, xe, lab=None): ax.errorbar(x, r * 1e3, xerr=xe, yerr=dF * 1e3, fmt='o', ms=3.5, c=C1, capsize=2, lw=1, label=lab); ax.axhline(0, c='k', lw=.6)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'width_ratios': [1.6, 1]}); xx = np.linspace(-0.5, 8.6, 50)
ax[0].errorbar(d1.L_cm, d1.F_N * 1e3, xerr=DL * 100, yerr=dF * 1e3, fmt='o', ms=5, mfc='none', mew=1.1, c=C1, capsize=2, lw=1, label=f"datos; $b=({fe(f1['b'],f1['sb'],1e-3)})\\times10^{{-3}}$ N/m")
ax[0].plot(xx, (f1['a'] + f1['b'] * xx / 100) * 1e3, c=C1, lw=1.2, label=f"ajuste ($R^2={f1['r2']:.4f}$)"); ax[0].axhline(0, c='k', lw=.6); ax[0].axvline(0, c='k', lw=.6)
ax[0].set_xlabel('Longitud del hilo, $L$ (cm)'); ax[0].set_ylabel('Fuerza magnética, $F$ (mN)'); ax[0].set_title('$F$ crece linealmente con $L$ ($I=4$ A)', fontsize=8.5); ax[0].legend(fontsize=7, loc='upper left')
resid(ax[1], d1.L_cm, f1['res'], DL * 100); ax[1].set_xlabel('$L$ (cm)'); ax[1].set_ylabel('Residuo (mN)'); ax[1].set_title('Residuos del ajuste', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'fig_p1.pdf'); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'width_ratios': [1.6, 1]}); xx = np.linspace(0, 4.3, 50)
ax[0].errorbar(d2.I_A, d2.F_N * 1e3, xerr=dI1, yerr=dF * 1e3, fmt='o', ms=5, mfc='none', mew=1.1, c=C1, capsize=2, lw=1, label=f"datos; $b=({fe(f2['b'],f2['sb'],1e-3)})\\times10^{{-3}}$ N/A")
ax[0].plot(xx, (f2['a'] + f2['b'] * xx) * 1e3, c=C1, lw=1.2, label=f"ajuste ($R^2={f2['r2']:.4f}$)"); ax[0].set_xlabel('Corriente, $I$ (A)'); ax[0].set_ylabel('Fuerza magnética, $F$ (mN)')
ax[0].set_title('$F$ es proporcional a $I$ ($L=8$ cm fija)', fontsize=8.5); ax[0].legend(fontsize=7, loc='upper left')
resid(ax[1], d2.I_A, f2['res'], dI1); ax[1].set_xlabel('$I$ (A)'); ax[1].set_ylabel('Residuo (mN)'); ax[1].set_title('Residuos del ajuste', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'fig_p2.pdf'); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'width_ratios': [1.5, 1]}); xx = np.linspace(0, 0.34, 20)
xl, xc = d1.L_cm.values / 100 * I1, d2.I_A.values * L2
sxl = np.hypot(I1 * DL, d1.L_cm.values / 100 * dI1); sxc = np.hypot(L2 * dI1, d2.I_A.values * DL)   # u(I*L) en A*m
ax[0].errorbar(xl, d1.F_N * 1e3, xerr=sxl, yerr=dF * 1e3, fmt='o', ms=5, mfc='none', mew=1.1, c=C1, capsize=2, lw=1, label='Longitud variable ($I=4$ A)'); ax[0].errorbar(xc, d2.F_N * 1e3, xerr=sxc, yerr=dF * 1e3, fmt='^', ms=5, mfc='none', mew=1.1, c=CM, capsize=2, lw=1, label='Corriente variable ($L=8$ cm)')
ax[0].plot(xx, BJ * xx * 1e3, c='k', lw=1.2, label=f'$F=BIL$, $B={BJ*1e4:.0f}$ G'); ax[0].set_xlabel('$I\\,L$ (A$\\cdot$m)'); ax[0].set_ylabel('Fuerza, $F$ (mN)'); ax[0].set_title('Las dos series siguen una misma recta $F=BIL$', fontsize=8); ax[0].legend(fontsize=6.8, loc='upper left')
ax[1].axhspan(-1, 1, color='#999', alpha=.15); ax[1].axhline(0, c='k', lw=.6)
ax[1].errorbar(xl, (d1.F_N - BJ * xl) / dF, xerr=sxl, yerr=1, fmt='o', ms=4, c=C1, capsize=2, lw=1); ax[1].errorbar(xc, (d2.F_N - BJ * xc) / dF, xerr=sxc, yerr=1, fmt='^', ms=4, c=CM, capsize=2, lw=1)
ax[1].set_xlabel('$I\\,L$ (A$\\cdot$m)'); ax[1].set_ylabel('$(F-B\\,IL)/\\Delta F$'); ax[1].set_title('Residuos normalizados', fontsize=8)
fig.tight_layout(); fig.savefig(OUT + 'fig_conjunto.pdf'); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw={'width_ratios': [1.3, 1.1, 1]}); th = np.linspace(-90, 90, 200)
ax[0].errorbar(d4.theta_deg, d4.F_N * 1e3, xerr=0.5, yerr=sF4 * 1e3, fmt='o', ms=4.5, mfc='none', mew=1.1, c=C1, capsize=2, lw=1); ax[0].plot(th, (f4['a'] + f4['b'] * np.sin(np.radians(th))) * 1e3, c=C1, lw=1)
ax[0].axhline(0, c='k', lw=.6); ax[0].set_xlabel(r'Ángulo, $\theta$ (°)'); ax[0].set_ylabel('Fuerza, $F$ (mN)'); ax[0].set_title(r'$F(\theta)$: atracción ($+$) y repulsión ($-$)', fontsize=8)
ax[1].errorbar(d4['sin'], d4.F_N * 1e3, xerr=np.cos(np.radians(d4.theta_deg)) * STH, yerr=sF4 * 1e3, fmt='o', ms=4.5, mfc='none', mew=1.1, c=C1, capsize=2, lw=1, label=f"$b=({fe(f4['b'],f4['sb'],1e-3)})\\times10^{{-3}}$ N"); ax[1].plot([-1, 1], [(f4['a'] - f4['b']) * 1e3, (f4['a'] + f4['b']) * 1e3], c=C1, lw=1)
ax[1].axhline(0, c='k', lw=.6); ax[1].set_xlabel(r'$\sin\theta$'); ax[1].set_ylabel('$F$ (mN)'); ax[1].set_title(r'$F$ lineal en $\sin\theta$', fontsize=8); ax[1].legend(fontsize=6.5, loc='upper left')
ax[2].errorbar(d4.theta_deg, f4['res'] * 1e3, xerr=0.5, yerr=sF4 * 1e3, fmt='o', ms=3.5, c=C1, capsize=2, lw=1); ax[2].axhline(0, c='k', lw=.6); ax[2].set_xlabel(r'$\theta$ (°)'); ax[2].set_ylabel('Residuo (mN)'); ax[2].set_title('Residuos', fontsize=8)
fig.tight_layout(); fig.savefig(OUT + 'fig_p4.pdf'); plt.close(fig)
rows = [('Imán del hilo: $F(L)$ (pendiente)', B1, sB1, C1), ('Imán del hilo: $F(I)$', B2, sB2, CM), ('Imán del hilo: ajuste conjunto', BJ, sBJ, 'k'), ('Imán de la bobina: $F(\\theta)$', B4, sB4, 'k')]
fig, ax = plt.subplots(figsize=(6.2, 2.4))
for i, (lab, v, s, c) in enumerate(rows[::-1]): ax.errorbar(v * 1e4, i, xerr=s * 1e4, fmt='s' if c == 'k' else 'o', c=c, capsize=3, ms=5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.5); ax.set_xlabel('Campo magnético, $B$ (G)'); ax.set_title('Campo de cada imán por método', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'fig_resumen_B.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Tablas LaTeX
def tex(n, s): open(TEX + n, 'w', encoding='utf-8').write(s)
T = lambda L: '\n'.join(L + [r'\bottomrule', r'\end{tabular}'])
tex('tab_p1.tex', T([r'\begin{tabular}{r r r r}', r'\toprule', r'$L$ (cm) & $m$ (g) & $\Delta m$ (g) & $F$ (mN)\\', r'\midrule'] + [f'{a.L_cm:g} & {a.masa_g:.2f} & {a.dm_g:.2f} & {a.F_N*1e3:.2f} \\\\' for _, a in d1.iterrows()]))
tex('tab_p2.tex', T([r'\begin{tabular}{r r r r r}', r'\toprule', r'$I$ (A) & $m$ (g) & $\Delta m$ (g) & $F$ (mN) & $B=F/(IL)$ (G)\\', r'\midrule'] + [f'{a.I_A:g} & {a.masa_g:.2f} & {a.dm_g:.2f} & {a.F_N*1e3:.2f} & {a.F_N/(a.I_A*L2)*1e4:.0f} \\\\' for _, a in d2.iterrows()]))
tex('tab_p4.tex', T([r'\begin{tabular}{r r r r r}', r'\toprule', r'$\theta$ (°) & $\sin\theta$ & $m$ (g) & $\Delta m$ (g) & $F$ (mN)\\', r'\midrule'] + [f'{a.theta_deg:g} & {a["sin"]:.3f} & {a.masa_g:.2f} & {a.dm_g:.2f} & {a.F_N*1e3:.2f} \\\\' for _, a in d4.iterrows()]))
def row(name, f, u, B, sB): return f"{name} & {f['n']} & $({fe(f['b'], f['sb'], 1e-3)})$ {u} & ${fe(f['a'], f['sa'], 1e-3)}$ & {f['r2']:.4f} & {f.get('chi', None) if False else (f['chi'] if 'chi' in f else chi2red(f)):.1f} & ${fe(B*1e4, sB*1e4)}$ \\\\"
tex('tab_ajustes.tex', T([r'\begin{tabular}{l c c c c c c}', r'\toprule', r'Ajuste & $n$ & pendiente $b$ & ordenada $a$ (mN) & $R^2$ & $\chi^2_{\rm red}$ & $B$ (G)\\', r'\midrule',
    row('$F(L)$, $I=4$ A', f1, '$\\times10^{-3}$ N/m', B1, sB1), row('$F(I)$, $L=8$ cm', f2, '$\\times10^{-3}$ N/A', B2, sB2),
    f"$F(IL)$, conjunto libre & {len(x)} & $({fe(fj['b'], fj['sb'], 1e-3)})$ $\\times10^{{-3}}$ T & ${fe(fj['a'], fj['sa'], 1e-3)}$ & {fj['r2']:.4f} & {fj['ssr']/(dF**2*(len(x)-2)):.1f} & ${fe(fj['b']*1e4, math.sqrt(fj['sb']**2 + (fj['b']*dI1/I1)**2 + (fj['b']*DL/L2)**2)*1e4)}$ \\\\",
    f"$F(IL)$, conjunto por el origen & {len(x)} & $({fe(BJ, sBJ, 1e-3)})$ $\\times10^{{-3}}$ T & $0$ (fijada) & {r2J:.4f} & {chiJ/dofJ:.1f} & ${fe(BJ*1e4, sBJ*1e4)}$ \\\\", row(r'$F(\sin\theta)$, bobina', f4, '$\\times10^{-3}$ N', B4, sB4)]))
# ---------------------------------------------------------------- Macros
M = dict(Lb=fe(f1['b'], f1['sb']), LB=fe(B1 * 1e4, sB1 * 1e4), La=fe(f1['a'] * 1e3, f1['sa'] * 1e3), LR=f"{f1['r2']:.4f}", Lchi=f"{chi2red(f1):.1f}",
         Ib=fe(f2['b'], f2['sb']), IB=fe(B2 * 1e4, sB2 * 1e4), Ia=fe(f2['a'] * 1e3, f2['sa'] * 1e3), IR=f"{f2['r2']:.4f}", zLI=f'{z12:.1f}',
         JB=fe(BJ * 1e4, sBJ * 1e4), JBT=fe(BJ, sBJ), Jchi=f'{chiJ/dofJ:.1f}', Jchitot=f'{chiJ:.0f}', Jdof=str(dofJ), Jn=str(len(x)),
         Bb=fe(f4['b'] * 1e3, f4['sb'] * 1e3), BB=fe(B4 * 1e4, sB4 * 1e4), BBT=fe(B4, sB4), Ba=fe(f4['a'] * 1e3, f4['sa'] * 1e3), BR=f"{f4['r2']:.4f}", Bchi=f"{f4['chi']:.1f}", BchiA=f"{chiA:.1f}", sth='0{,}5',
         Bth=fe(th0, sth0), BBA=fe(BA * 1e4, sBA * 1e4), Bpos=fe(Bp * 1e4, sBp * 1e4), Bneg=fe(Bn * 1e4, sBn * 1e4), zInt=f'{zint:.1f}', dF=f'{dF*1e3:.2f}')
open('informe/numeros.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in M.items()) + '\n'); print(M)
