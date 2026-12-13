"""Figuras del informe (PDF vectorial), solo Run 1.  Ejecutar desde la raíz del proyecto:  python informe/fig_informe.py"""
import sys, re
sys.path.insert(0, 'informe')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from run1_datos import *

OUT = BASE / 'informe' / 'figs'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.unicode_minus': True, 'font.size': 9, 'axes.labelsize': 9.5,
                     'axes.titlesize': 10, 'legend.fontsize': 8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.grid': True, 'grid.alpha': 0.25,
                     'grid.linewidth': 0.5, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.4})
C1, CT, CG = '#1b5fa6', '#2a8c4a', '0.35'
HOL = dict(mfc='none', mew=1.1)          # puntos de regresión sin relleno (se ven las barras de error)
EBAR = dict(capsize=1.5, elinewidth=0.8)
def save(fig, name): fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)
def proc(obj, m):
    f = BASE / 'data' / 'procesados' / 'run1' / obj / f'{obj}_{int(m):02d}g_proc.dat'
    t0 = float(re.search(r'desde t = ([\d.]+) s', f.read_text().splitlines()[1]).group(1)); return np.loadtxt(f, comments='#'), t0
def model_alpha(m_g, f, sin_fric=False):
    mm = np.asarray(m_g) / 1000
    return (R * mm * G - (0 if sin_fric else f['tau_f'])) / (f['I_fr'] + mm * R ** 2)

# ---------- F1: θ(t) y ω(t) de todas las masas
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex='col'); norm = Normalize(5, 50)
for j, obj in enumerate(('disco', 'anillo')):
    for m in sorted(d[d.objeto == obj].masa_g):
        a, t0 = proc(obj, m); k = a[:, 0] >= t0 - 1e-9; t = a[k, 0] - t0; th = a[k, 1] - a[k, 1][0]
        axs[0, j].plot(t, th, color=cm.viridis(norm(m))); axs[1, j].plot(t, a[k, 2], color=cm.viridis(norm(m)))
    axs[0, j].set_title(NOM[obj]); axs[1, j].set_xlabel('$t$ (s)')
axs[0, 0].set_ylabel(r'$\theta$ (rad)'); axs[1, 0].set_ylabel(r'$\omega$ (rad/s)')
cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap='viridis'), ax=axs, shrink=0.8, pad=0.02); cb.set_label('masa colgante (g)')
save(fig, 'fig_theta_omega')

# ---------- F2: ejemplo de regresión (disco, 30 g)
a, t0 = proc('disco', 30); k = a[:, 0] >= t0 - 1e-9; t = a[k, 0] - t0; th = a[k, 1]; w = a[k, 2]; wf = a[k, 8]; thf = a[k, 7]
fig = plt.figure(figsize=(7.0, 3.6)); gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.08, wspace=0.28)
ax = fig.add_subplot(gs[0, 0]); axr = fig.add_subplot(gs[1, 0], sharex=ax)
ax.plot(t, w, 'o', ms=2.6, color=C1, label=r'datos ($\omega$ suavizada)', **HOL); ax.plot(t, wf, '-', color='k', lw=1.1, label=r'ajuste lineal: $\alpha$ = pendiente')
ax.set_ylabel(r'$\omega$ (rad/s)'); ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
axr.plot(t, w - wf, '.', ms=3, color=C1); axr.axhline(0, color='k', lw=0.6); axr.set(xlabel='$t$ (s)', ylabel='residuo')
ax = fig.add_subplot(gs[0, 1]); axr = fig.add_subplot(gs[1, 1], sharex=ax)
ax.plot(t, th - th[0], 'o', ms=2.6, color=C1, label=r'datos $\theta(t)$', **HOL); ax.plot(t, thf - th[0], '-', color='k', lw=1.1, label='ajuste parabólico')
ax.set_ylabel(r'$\theta$ (rad)'); ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
axr.plot(t, th - thf, '.', ms=3, color=C1); axr.axhline(0, color='k', lw=0.6); axr.set(xlabel='$t$ (s)', ylabel='residuo')
save(fig, 'fig_regresion_ejemplo')

# ---------- F3: α frente a m, con residuos respecto al modelo con fricción
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex='col', gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
for j, obj in enumerate(('disco', 'anillo')):
    ax, axr = axs[0, j], axs[1, j]; x = d[d.objeto == obj].sort_values('masa_g'); f = fric[obj]; u = x[~x.excl]; e = x[x.excl]
    ax.errorbar(u.masa_g, u.alpha, xerr=SM_G, yerr=u.s_alpha, fmt='o', ms=5, color=C1, label='medidas', **HOL, **EBAR)
    ax.errorbar(e.masa_g, e.alpha, xerr=SM_G, yerr=e.s_alpha, fmt='x', ms=6, color=C1, label='excluida (5 g)' if len(e) else None, **EBAR)
    mm = np.linspace(2, 52, 200); ax.plot(mm, model_alpha(mm, f), '--', color=C1, lw=1.0, label='con fricción')
    ax.plot(mm, model_alpha(mm, f, True), ':', color=CG, label=r'sin fricción ($\tau_f=0$)')
    ax.set(ylabel=r'$\alpha$ (rad/s$^2$)', title=NOM[obj]); ax.set_xlim(0, 53); plt.setp(ax.get_xticklabels(), visible=False)
    axr.errorbar(u.masa_g, u.alpha - model_alpha(u.masa_g, f), xerr=SM_G, yerr=u.s_alpha, fmt='o', ms=4, color=C1, **EBAR)
    axr.errorbar(e.masa_g, e.alpha - model_alpha(e.masa_g, f), xerr=SM_G, yerr=e.s_alpha, fmt='x', ms=6, color=C1, **EBAR)
    axr.axhline(0, color='k', lw=0.6); axr.set(xlabel='masa colgante $m$ (g)', ylabel='residuo'); axr.set_xlim(0, 53)
axs[0, 0].legend(loc='upper left', fontsize=7)
save(fig, 'fig_alpha_vs_m')

# ---------- F4: τ frente a α (regresión) con residuos
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.1})
for j, obj in enumerate(('disco', 'anillo')):
    ax, axr = axs[0, j], axs[1, j]; x = d[d.objeto == obj].sort_values('masa_g'); f = fric[obj]
    mk = x.masa_g.values / 1000; al = x.alpha.values
    s_tau = np.sqrt((mk * G - 2 * al * R * mk) ** 2 * SR ** 2 + (R * (G - al * R)) ** 2 * SM ** 2 + (R ** 2 * mk) ** 2 * x.s_alpha.values ** 2)   # u(tau): r, m, alpha
    ax.errorbar(al, x.tau * 1e3, xerr=x.s_alpha, yerr=s_tau * 1e3, fmt='o', ms=5, color=C1, **HOL, **EBAR)
    xs = np.linspace(0, al.max() * 1.05, 50)
    ax.plot(xs, (f['I_fr'] * xs + f['tau_f']) * 1e3, '-', color='k', lw=1.1, label=rf'$\tau_f$ = {f["tau_f"]*1e3:.2f} mN$\cdot$m'.replace('.', ','))
    ax.set(ylabel=r'$\tau = r\,m\,(g-\alpha r)$ (mN$\cdot$m)', title=NOM[obj]); ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
    axr.errorbar(al, (x.tau.values - (f['I_fr'] * al + f['tau_f'])) * 1e3, xerr=x.s_alpha, yerr=s_tau * 1e3, fmt='o', ms=4, color=C1, **EBAR)
    axr.axhline(0, color='k', lw=0.6); axr.set(xlabel=r'$\alpha$ (rad/s$^2$)', ylabel='res. (mN$\\cdot$m)')
    axr.set_xlim(ax.get_xlim())
save(fig, 'fig_tau_alpha')

# ---------- F5: I frente a la masa (sin corregir / corregida)
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.0), sharex=True)
for i, (col, tag) in enumerate((('I', 'sin corregir'), ('I_corr', 'corregida de fricción'))):
    for j, obj in enumerate(('disco', 'anillo', 'anillo_solo')):
        ax = axs[i, j]; s = serie(obj); u = s[~s.excl]; e = s[s.excl]; mu, sg = u[col].mean(), std1(u[col])
        ax.errorbar(u.masa_g, u[col] * 1e4, xerr=SM_G, yerr=u['s_' + col] * 1e4, fmt='o', ms=4.5, color=C1, label='medidas' if (i == 0 and j == 0) else None, **HOL, **EBAR)
        if len(e): ax.errorbar(e.masa_g, e[col] * 1e4, xerr=SM_G, yerr=e['s_' + col] * 1e4, fmt='x', ms=6, color=C1, label='masa excluida' if (i == 0 and j == 0) else None, **EBAR)
        ax.axhspan((mu - sg) * 1e4, (mu + sg) * 1e4, color='0.5', alpha=0.15, lw=0); ax.axhline(mu * 1e4, color='0.3', lw=0.8, label=r'media $\pm\sigma$' if (i == 0 and j == 0) else None)
        ax.axhline(TEO[obj] * 1e4, color=CT, ls='--', lw=1.3, label='esperado' if (i == 0 and j == 0) else None)
        if i == 0: ax.set_title(NOM[obj], fontsize=9)
        if i == 1: ax.set_xlabel('masa colgante (g)')
        if j == 0: ax.set_ylabel(f'$I$ {tag} ($10^{{-4}}$ kg m$^2$)', fontsize=8)
axs[0, 0].legend(loc='upper right', fontsize=6.8); fig.tight_layout(); save(fig, 'fig_I_vs_m')

# ---------- F6: fracción de par gastada en fricción
fig, ax = plt.subplots(figsize=(4.8, 3.0))
for obj, sty in (('disco', '-'), ('anillo', '--')):
    x = d[d.objeto == obj].sort_values('masa_g')
    ax.errorbar(x.masa_g, x.frac_fric_pct, xerr=SM_G, fmt=sty, marker='o', ms=4, mfc='none', mew=1.1, color=C1, label='disco' if obj == 'disco' else 'disco+anillo', **EBAR)
ax.axhline(UMBRAL, color='k', lw=0.9, ls=':'); ax.text(51, UMBRAL + 1.5, 'umbral 25 %', ha='right', fontsize=7.5)
ax.set(xlabel='masa colgante (g)', ylabel=r'$\tau_f/\tau$ (%)'); ax.set_ylim(0, 62); ax.legend(fontsize=7); save(fig, 'fig_friccion_fraccion')

# ---------- F7: resumen de I (Disco (+ sensor) / Disco + anillo (+ sensor) / Anillo solo): sin corregir, corregida y teoría
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
etq = ['sin\ncorregir', 'corregida\nde fricción', 'teoría']
for ax, obj in zip(axs, ('disco', 'anillo', 'anillo_solo')):
    r = resumen(obj); v = np.array([r['I'], r['Ic'], r['teo']]) * 1e4
    disp = np.array([r['sI'], r['sIc'], r['steo']]) * 1e4; tot = np.array([r['sI'], np.hypot(r['sIc'], r['sist']), r['steo']]) * 1e4
    x = np.arange(3); cols = ['0.45', C1, CT]
    for xi, vi, di, ti, c in zip(x, v, disp, tot, cols):
        ax.errorbar(xi, vi, yerr=ti, fmt='none', ecolor=c, elinewidth=0.9, capsize=5, alpha=0.55)    # incertidumbre total (con el radio de la polea)
        ax.errorbar(xi, vi, yerr=di, fmt='o', ms=6, mfc='none', mew=1.2, color=c, elinewidth=2.2, capsize=0)    # dispersión entre masas (1σ)
    ax.axhline(r['teo'] * 1e4, color=CT, ls='--', lw=1.1); ax.set_xticks(x); ax.set_xticklabels(etq, fontsize=7.5); ax.set_xlim(-0.6, 2.6)
    ax.set_title(NOM[obj], fontsize=9); ax.set_ylim(min(v - tot) * 0.93, max(v + tot) * 1.04)
axs[0].set_ylabel(r'$I$ ($10^{-4}$ kg m$^2$)')
axs[2].legend(handles=[Line2D([], [], color='0.3', lw=2.2, label=r'dispersión $\sigma$ (1$\sigma$)'), Line2D([], [], color='0.3', lw=0.9, alpha=0.55, label=r'total (con $\sigma_r$)'), Line2D([], [], color=CT, ls='--', label='teoría')], fontsize=6.5, loc='upper right')
fig.tight_layout(); save(fig, 'fig_resumen_I')
print('figuras:', sorted(p.name for p in OUT.glob('*.pdf')))
