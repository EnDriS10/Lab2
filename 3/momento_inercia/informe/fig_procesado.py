"""Figura orientativa del tratamiento de datos (disco, 30 g). Ejecutar desde la raíz: python informe/fig_procesado.py"""
import sys; sys.path.insert(0, 'informe')
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
exec(open('informe/fig_informe.py').read().split('# ---------- F1')[0])
OBJ, M = 'disco', 30
raw = np.loadtxt(BASE/'data'/'raw'/'run1'/OBJ/f'{OBJ}_{M:02d}g_raw.dat', comments='#'); t, th = raw[:,0], raw[:,1]
dt = np.median(np.diff(t)); win = int(round(0.24/dt)); win += (win % 2 == 0)
w = savgol_filter(th, win, 3, deriv=1, delta=dt)
rg = pd.read_csv(BASE/'data'/'resultados'/'run1'/'regresiones_por_run.csv'); r = rg[(rg.objeto==OBJ)&(rg.masa_g==M)].iloc[0]
ti, tf, tfit = r.t_ini, r.t_fin, r.t_ini + r.t_fit0
wmax = w[(t>=ti)&(t<=tf+0.15)].max()
tc = tf + 0.15                                   # instante de la caída (antes del margen de 0,15 s)
u = (t>=ti)&(t<=tf); f = u&(t>=tfit)
c = np.polyfit(t[f], w[f], 1); res = w[f]-np.polyval(c, t[f])
tv = t[f][0]; p = np.polyfit(t[f]-ti, th[f]-th[f][0], 2)
fig = plt.figure(figsize=(7.0, 5.6)); gs = fig.add_gridspec(3, 1, height_ratios=[3, 3, 1.1], hspace=0.12)
a1 = fig.add_subplot(gs[0]); a2 = fig.add_subplot(gs[1], sharex=a1); a3 = fig.add_subplot(gs[2], sharex=a1)
a1.plot(t, th, color='0.65', lw=1.2, label='$\\theta$ medido (bruto)'); a1.plot(t[u], th[u], color=C1, lw=1.8, label='tramo útil')
tt = t[f]; a1.plot(tt, th[f][0]+np.polyval(p, tt-ti), 'r--', lw=1.2, label='parábola (control)')
a2.plot(t, w, color='0.65', lw=1.2); a2.plot(t[u], w[u], color=C1, lw=1.8, label='$\\omega=\\dot\\theta$ (Savitzky–Golay)')
a2.plot(tt, np.polyval(c, tt), 'r-', lw=1.2, label=f'regresión lineal: $\\alpha={c[0]:.1f}$ rad/s$^2$')
a2.axhline(0.10*wmax, color=CT, ls=':', lw=1); a2.text(t[0]+0.02, 0.10*wmax+0.8, r'$10\,\%\,\omega_{\max}$', color=CT, fontsize=8)
a2.axhline(0.97*wmax, color='0.4', ls=':', lw=0.8); a2.text(t[0]+0.02, 0.97*wmax+0.8, r'$\omega_{\max}-3\,\%$ (umbral de caída)', color='0.3', fontsize=8)
a3.plot(tt, res, 'o', color=C1, ms=3); a3.axhline(0, color='k', lw=0.6)
for a in (a1, a2, a3):
    a.axvline(ti, color=CT, ls=':', lw=1); a.axvline(tf, color='#c0392b', ls=':', lw=1); a.axvspan(tfit, tf, color=C1, alpha=0.07)
a1.text(ti, a1.get_ylim()[1]*0.93, ' inicio', color=CT, fontsize=8, va='top'); a1.text(tf, a1.get_ylim()[1]*0.93, 'fin ', color='#c0392b', fontsize=8, ha='right', va='top')
a1.set_ylabel(r'$\theta$ (rad)'); a2.set_ylabel(r'$\omega$ (rad/s)'); a3.set_ylabel('residuo'); a3.set_xlabel('$t$ (s)')
plt.setp(a1.get_xticklabels(), visible=False); plt.setp(a2.get_xticklabels(), visible=False)
a1.legend(loc='upper left', bbox_to_anchor=(0.0, 0.85)); a2.legend(loc='lower right')
a1.set_xlim(t[0], min(t[-1], tf+0.9)); save(fig, 'fig_procesado')
print(dt, win, ti, tf, tfit, wmax, c[0], r.alpha, tc)
