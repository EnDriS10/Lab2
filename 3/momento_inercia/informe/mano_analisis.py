"""Giro manual del disco + caída de un objeto: fases, ω(t), L antes/después, con la Run 1.  Ejecutar desde la raíz: python informe/mano_analisis.py"""
import sys, re, math
sys.path.insert(0, 'informe')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from run1_datos import *
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
d_ = np.loadtxt('data/input/mano/mano_disco_posicion.dat'); t, th = d_.T
rs = {k: resumen(k) for k in ('disco', 'anillo')}
Id, sId = rs['disco']['Ic'], rs['disco']['sIc']           # disco corregido de fricción (Run 1; media de masas ± σ)
Ida, sIda = rs['anillo']['Ic'], rs['anillo']['sIc']       # disco+anillo
Ir_teo = cfg['I_r_teo']; T0 = 2.24                         # instante del impacto (máx |alpha|)
Idat, sIdat = Id + Ir_teo, math.hypot(sId, cfg['s_r_teo'])  # disco+anillo con el anillo teórico
def fit(t0, t1):
    m = (t >= t0) & (t <= t1); x = t[m] - T0; y = th[m]; A = np.vander(x, 3, increasing=True); k = np.linalg.lstsq(A, y, rcond=None)[0]
    cov = np.sum((y - A @ k) ** 2) / (len(x) - 3) * np.linalg.inv(A.T @ A); return k[1], math.sqrt(cov[1, 1]), 2 * k[2], 2 * math.sqrt(cov[2, 2]), k
W = {'antes': (0.85, 2.12), 'despues': (2.34, 2.50), 'tarde': (2.60, 4.32)}; F = {k: fit(*v) for k, v in W.items()}
wb, swb = F['antes'][:2]; out = {}
def mac(k, v): out[k] = re.sub(r'(\d)\.(\d)', r'\1{,}\2', v)
def sg(v): return v.replace('-', '$-$')
for k in ('despues', 'tarde'):
    wa, swa = F[k][:2]; Lb = Id * wb
    for tag, (Ia, sIa) in (('', (Ida, sIda)), ('T', (Idat, sIdat))):
        La = Ia * wa; var = (La - Lb) / Lb * 100
        sv = 100 * (La / Lb) * math.sqrt((sIa / Ia) ** 2 + (sId / Id) ** 2 + (swa / wa) ** 2 + (swb / wb) ** 2)
        mac('L' + k + tag, f'{La*1e3:.2f}'); mac('sL' + k + tag, f'{La*math.hypot(sIa/Ia, swa/wa)*1e3:.2f}'); mac('var' + k + tag, sg(f'{var:+.0f}')); mac('svar' + k + tag, f'{sv:.0f}')
    mac('w' + k, f'{wa:.2f}'); mac('sw' + k, f'{swa:.2f}'); mac('ratio' + k, f'{wb/wa:.2f}'); mac('Iobj' + k, f'{(Id*wb/wa-Id)*1e4:.2f}')
    mac('alpha' + k, f'{-F[k][2]:.2f}'); mac('salpha' + k, f'{F[k][3]:.2f}')
wa, swa = F['despues'][:2]; mac('sratiodespues', f'{wb/wa*math.hypot(swb/wb, swa/wa):.2f}')
mac('Lantes', f'{Id*wb*1e3:.2f}'); mac('sLantes', f'{Id*wb*math.hypot(sId/Id, swb/wb)*1e3:.2f}')
mac('wantes', f'{wb:.2f}'); mac('swantes', f'{swb:.2f}'); mac('alphaantes', f'{-F["antes"][2]:.2f}'); mac('salphaantes', f'{F["antes"][3]:.2f}')
mac('ratioteo', f'{(Id+Ir_teo)/Id:.2f}'); mac('Iobjteo', f'{Ir_teo*1e4:.3f}')
mac('tauantes', f'{Id*-F["antes"][2]*1e3:.2f}'); mac('taudesp', f'{Ida*-F["tarde"][2]*1e3:.2f}')
mac('Idisc', f'{Id*1e4:.2f}'); mac('Idiscanillo', f'{Ida*1e4:.2f}'); mac('Idiscanilloteo', f'{Idat*1e4:.2f}')
mac('wmax', f'{savgol_filter(th,7,3,deriv=1,delta=.02).max():.1f}'); mac('alphapico', f'{savgol_filter(th,7,3,deriv=2,delta=.02).max():.0f}')
open('informe/numeros_mano.tex', 'w').write('\n'.join(f'\\newcommand{{\\m{k}}}{{{v}}}' for k, v in out.items()) + '\n'); print(out)

# ---- figura: datos + ajustes y residuos
w = savgol_filter(th, 7, 3, deriv=1, delta=.02)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex='col', gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
C1, C2, CT = '#1b5fa6', '#d9731a', '#2a8c4a'; COL = {'antes': C1, 'despues': CT, 'tarde': '#777'}
for a in ax[0]:
    a.axvspan(0, .62, color='#bbb', alpha=.3, lw=0); a.axvspan(.62, .8, color=C2, alpha=.15, lw=0); a.axvspan(.8, 2.15, color=C1, alpha=.08, lw=0); a.axvspan(2.15, 2.34, color='#c33', alpha=.15, lw=0); a.axvspan(2.34, 4.32, color=CT, alpha=.08, lw=0)
for a in ax[1]: a.axhline(0, c='k', lw=.6); a.set_xlabel('$t$ (s)')
ax[0, 0].plot(t, th, 'o', ms=2.2, mfc='none', mew=.6, c='k'); ax[0, 0].set_ylabel(r'$\theta$ (rad)'); ax[0, 0].set_title('El disco gira libre y frena tras soltar el objeto', fontsize=8.5)
ax[0, 1].plot(t, w, 'o', ms=2.6, mfc='none', mew=.6, c='k', label=r'$\omega$ (Savitzky–Golay)')
for k in ('antes', 'despues', 'tarde'):
    a0, a1 = W[k]; wv, _, al, _, kk = F[k]; col = COL[k]; x = np.linspace(a0, a1, 50)
    ax[0, 1].plot(x, wv + al * (x - T0), c=col, lw=2, label={'antes': 'ajuste antes', 'despues': 'ajuste justo después', 'tarde': 'ajuste tardío'}[k])
    xe = np.linspace(min(a0, T0), max(a1, T0), 20); ax[0, 1].plot(xe, wv + al * (xe - T0), c=col, lw=.8, ls='--')
    m = (t >= a0) & (t <= a1); xx = t[m] - T0
    ax[1, 0].plot(t[m], th[m] - (kk[0] + kk[1] * xx + kk[2] * xx ** 2), '.', ms=3, c=col)          # residuo de θ respecto de la parábola
    ax[1, 1].plot(t[m], w[m] - (wv + al * xx), '.', ms=3, c=col)                                    # residuo de ω respecto de la recta
ax[0, 1].axvline(T0, c='#c33', lw=.8, ls=':'); ax[0, 1].set_ylabel(r'$\omega$ (rad/s)'); ax[0, 1].set_title(r'$\omega$ cae a $\approx1/4$ en $\sim0{,}15$ s: impacto del objeto', fontsize=8.5)
ax[0, 1].legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1, .93))
ax[0, 1].text(.31, 1, 'mano', ha='center', fontsize=7, va='bottom'); ax[0, 1].text(.71, 35, 'empujón', ha='center', fontsize=6.5); ax[0, 1].text(1.5, 33.5, 'giro libre', ha='center', fontsize=7)
ax[0, 1].text(2.18, 12, 'impacto', ha='right', fontsize=7, color='#c33'); ax[0, 1].text(3.4, 9.5, 'giro libre\n(disco+objeto)', ha='center', fontsize=7); ax[0, 1].set_ylim(-2, 38)
ax[1, 0].set_ylabel(r'res. $\theta$ (rad)'); ax[1, 1].set_ylabel(r'res. $\omega$')
fig.tight_layout(); fig.savefig('informe/figs/fig_mano.pdf'); print('fig ok')

# ---- figura A: giro "a mano" antes del impacto (ω(t), α(t) y residuos de la regresión en el tramo de giro libre)
al_t = savgol_filter(th, 7, 3, deriv=2, delta=.02); a0, a1 = W['antes']; wv, _, al, sal, kk = F['antes']
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex='col', gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
pre = t <= 2.15
for a in ax[0]:
    a.axvspan(0, .62, color='#bbb', alpha=.3, lw=0); a.axvspan(.62, .8, color=C2, alpha=.15, lw=0); a.axvspan(.8, 2.15, color=C1, alpha=.08, lw=0)
for a in ax[1]: a.axhline(0, c='k', lw=.6); a.set_xlabel('$t$ (s)')
ax[0, 0].plot(t[pre], w[pre], 'o', ms=2.6, mfc='none', mew=.6, c='k', label=r'$\omega$ (Savitzky–Golay)')
xx = np.linspace(0.62, 2.15, 60); ax[0, 0].plot(xx, wv + al * (xx - T0), c=C2, lw=.8, ls='--')
xf = np.linspace(a0, a1, 50); ax[0, 0].plot(xf, wv + al * (xf - T0), c=C1, lw=2, label=r'ajuste en giro libre ($\alpha$ cte)')
ax[0, 0].set_ylabel(r'$\omega$ (rad/s)'); ax[0, 0].set_title('Tras el empujón $\\omega$ decae de forma lineal', fontsize=8.5); ax[0, 0].legend(fontsize=6.5, loc='center right')
ax[0, 0].text(.31, 1, 'mano', ha='center', fontsize=7, va='bottom'); ax[0, 0].text(.71, 35, 'empujón', ha='center', fontsize=6.5); ax[0, 0].text(1.5, 24, 'giro libre', ha='center', fontsize=7)
ax[0, 1].plot(t[pre], al_t[pre], 'o', ms=2.6, mfc='none', mew=.6, c='k'); ax[0, 1].axhline(al, c=C1, lw=2, xmin=a0 / 2.2, xmax=a1 / 2.2)
ax[0, 1].set_ylabel(r'$\alpha=\mathrm{d}\omega/\mathrm{d}t$ (rad/s$^2$)'); ax[0, 1].set_title(r'$\alpha$ no es constante bajo la mano; sí en giro libre', fontsize=8.5)
m = (t >= a0) & (t <= a1); xx = t[m] - T0
ax[1, 0].plot(t[m], w[m] - (wv + al * xx), '.', ms=3, c=C1); ax[1, 0].set_ylabel(r'res. $\omega$'); ax[1, 0].set_xlim(0, 2.2)
ax[1, 1].plot(t[m], al_t[m] - al, '.', ms=3, c=C1); ax[1, 1].set_ylabel(r'res. $\alpha$', labelpad=1); ax[1, 1].set_xlim(0, 2.2)
fig.tight_layout(); fig.savefig('informe/figs/fig_mano_libre.pdf'); print('fig libre ok', al_t[m].std())
