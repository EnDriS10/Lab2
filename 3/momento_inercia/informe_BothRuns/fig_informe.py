"""Figuras del informe (PDF vectorial). Ejecutar desde la carpeta raíz del proyecto:  python informe_BothRuns/fig_informe.py"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

BASE = Path('.'); OUT = BASE / 'informe_BothRuns' / 'figs'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.unicode_minus': True, 'font.size': 9, 'axes.labelsize': 9.5,
                     'axes.titlesize': 10, 'legend.fontsize': 8, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.grid': True, 'grid.alpha': 0.25,
                     'grid.linewidth': 0.5, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.4})
C1, C2, CT, CG = '#1b5fa6', '#d9731a', '#2a8c4a', '0.35'
RUNS = ['run1', 'run2']; COLR = {'run1': C1, 'run2': C2}; LAB = {'run1': 'Run 1', 'run2': 'Run 2'}
cfg = {r: json.load(open(BASE / 'data' / 'resultados' / r / 'config_y_resultados.json')) for r in RUNS}
c0 = cfg['run1']; G, R = c0['G'], c0['R_POLEA']
SM_G = c0['S_M_COLG'] * 1e3   # g: incertidumbre de la masa colgante (eje x)
HOL = dict(mfc='none', mew=1.1)   # puntos de regresión sin relleno
TEO = {'disco': c0['I_d_teo'], 'anillo': c0['I_d_teo'] + c0['I_r_teo'], 'anillo_solo': c0['I_r_teo']}
NOM = {'disco': 'Disco (+ sensor)', 'anillo': 'Disco + anillo (+ sensor)', 'anillo_solo': 'Anillo solo'}
dat = {}
for r in RUNS:
    d = pd.read_csv(BASE / 'data' / 'resultados' / r / 'friccion' / 'I_por_run_con_y_sin_friccion.dat', sep='\t')
    d['anomala'] = [m in cfg[r]['MASAS_ANOMALAS'][o] for o, m in zip(d.objeto, d.masa_g)]
    d['excl'] = [m in cfg[r]['MASAS_EXCLUIDAS'][o] for o, m in zip(d.objeto, d.masa_g)]
    dat[r] = d

def proc(run, obj, m):
    f = BASE / 'data' / 'procesados' / run / obj / f'{obj}_{int(m):02d}g_proc.dat'
    h = f.read_text().splitlines()[:2]
    t0 = float(re.search(r'desde t = ([\d.]+) s', h[1]).group(1))
    a = np.loadtxt(f, comments='#')
    return a, t0

def save(fig, name): fig.savefig(OUT / f'{name}.pdf'); plt.close(fig)

# ---------- F1/F2: θ(t) y ω(t) de todas las masas, por run ----------
for run in RUNS:
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex='col')
    d = dat[run]
    for j, obj in enumerate(('disco', 'anillo')):
        ms = sorted(d[(d.objeto == obj) & ~d.anomala].masa_g)
        norm = Normalize(5, 50)
        for m in ms:
            a, t0 = proc(run, obj, m); k = a[:, 0] >= t0 - 1e-9; t = a[k, 0] - t0; th = a[k, 1] - a[k, 1][0]
            col = cm.viridis(norm(m)); ls = '-'
            axs[0, j].plot(t, th, color=col, ls=ls); axs[1, j].plot(t, a[k, 2], color=col, ls=ls)
        axs[0, j].set_title(NOM[obj]); axs[1, j].set_xlabel('$t$ (s)')
    axs[0, 0].set_ylabel(r'$\theta$ (rad)'); axs[1, 0].set_ylabel(r'$\omega$ (rad/s)')
    sm = cm.ScalarMappable(norm=Normalize(5, 50), cmap='viridis'); cb = fig.colorbar(sm, ax=axs, shrink=0.8, pad=0.02); cb.set_label('masa colgante (g)')
    save(fig, f'fig_theta_omega_{run}')

# ---------- F3: ejemplo de regresión (disco, 30 g, Run 1) ----------
a, t0 = proc('run1', 'disco', 30); k = a[:, 0] >= t0 - 1e-9; t = a[k, 0] - t0; th = a[k, 1]; w = a[k, 2]; wf = a[k, 8]; thf = a[k, 7]
fig = plt.figure(figsize=(7.0, 3.6)); gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.08, wspace=0.28)
ax = fig.add_subplot(gs[0, 0]); axr = fig.add_subplot(gs[1, 0], sharex=ax)
ax.plot(t, w, 'o', ms=2.6, color=C1, label=r'datos ($\omega$ suavizada)', **HOL); ax.plot(t, wf, '-', color='k', lw=1.1, label=r'ajuste lineal: $\alpha$ = pendiente')
ax.set_ylabel(r'$\omega$ (rad/s)'); ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
axr.plot(t, w - wf, '.', ms=3, color=C1); axr.axhline(0, color='k', lw=0.6); axr.set(xlabel='$t$ (s)', ylabel='residuo'); 
ax = fig.add_subplot(gs[0, 1]); axr = fig.add_subplot(gs[1, 1], sharex=ax)
ax.plot(t, th - th[0], 'o', ms=2.6, color=C1, label=r'datos $\theta(t)$', **HOL); ax.plot(t, thf - th[0], '-', color='k', lw=1.1, label='ajuste parabólico')
ax.set_ylabel(r'$\theta$ (rad)'); ax.legend(loc='upper left'); plt.setp(ax.get_xticklabels(), visible=False)
axr.plot(t, th - thf, '.', ms=3, color=C1); axr.axhline(0, color='k', lw=0.6); axr.set(xlabel='$t$ (s)', ylabel='residuo')
save(fig, 'fig_regresion_ejemplo')

# ---------- F4: α frente a la masa colgante ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, obj in zip(axs, ('disco', 'anillo')):
    for run in RUNS:
        d = dat[run]; d = d[(d.objeto == obj) & ~d.anomala]; f = cfg[run]['fric'][obj]
        u = d[~d.excl]; ax.errorbar(u.masa_g, u.alpha, xerr=SM_G, yerr=u.s_alpha, fmt='o', ms=5, color=COLR[run], capsize=1.5, elinewidth=0.8, label=LAB[run], **HOL)
        e = d[d.excl]; ax.errorbar(e.masa_g, e.alpha, xerr=SM_G, yerr=e.s_alpha, fmt='x', ms=6, color=COLR[run], capsize=1.5, elinewidth=0.8)
        mm = np.linspace(2, 52, 200) / 1000; ax.plot(mm * 1000, (R * mm * G - f['tau_f']) / (f['I_fr'] + mm * R ** 2), '--', color=COLR[run], lw=1.0)
    mm = np.linspace(2, 52, 200) / 1000; If = np.mean([cfg[r]['fric'][obj]['I_fr'] for r in RUNS])
    ax.plot(mm * 1000, (R * mm * G) / (If + mm * R ** 2), ':', color=CG, label=r'sin fricción ($\tau_f = 0$)')
    ax.set(xlabel='masa colgante $m$ (g)', ylabel=r'$\alpha$ (rad/s$^2$)', title=NOM[obj]); ax.set_xlim(0, 53)
axs[0].legend(loc='upper left')
save(fig, 'fig_alpha_vs_m')

# ---------- F5: τ frente a α, un ajuste por run ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, obj in zip(axs, ('disco', 'anillo')):
    for run in RUNS:
        d = dat[run]; d = d[(d.objeto == obj) & ~d.anomala]; f = cfg[run]['fric'][obj]
        mk = d.masa_g.values / 1000; al = d.alpha.values; sm = c0['S_M_COLG']; sr = c0['S_R_POLEA']
        s_tau = np.sqrt((mk * G - 2 * al * R * mk) ** 2 * sr ** 2 + (R * (G - al * R)) ** 2 * sm ** 2 + (R ** 2 * mk) ** 2 * d.s_alpha.values ** 2)   # u(tau) por propagación (r, m, alpha)
        ax.errorbar(al, d.tau * 1e3, xerr=d.s_alpha, yerr=s_tau * 1e3, fmt='o', ms=5, color=COLR[run], capsize=1.5, elinewidth=0.8, **HOL)
        xs = np.linspace(0, d.alpha.max() * 1.05, 50)
        ax.plot(xs, (f['I_fr'] * xs + f['tau_f']) * 1e3, '-', color=COLR[run], lw=1.1,
                label=rf'{LAB[run]}: $\tau_f$ = {f["tau_f"]*1e3:.2f} mN$\cdot$m')
    ax.set(xlabel=r'$\alpha$ (rad/s$^2$)', ylabel=r'$\tau = r\,m\,(g-\alpha r)$ (mN$\cdot$m)', title=NOM[obj]); ax.legend(loc='upper left')
save(fig, 'fig_tau_alpha')

# ---------- F6: I frente a la masa (sin corregir / corregida) ----------
def serie(run, obj, col):
    d = dat[run]; d = d[~d.anomala]
    if obj != 'anillo_solo':
        x = d[d.objeto == obj].sort_values('masa_g'); return x.masa_g.values, x[col].values, x['s_' + col].values, x.excl.values
    a = d[d.objeto == 'disco'].set_index('masa_g'); b = d[d.objeto == 'anillo'].set_index('masa_g'); c = sorted(set(a.index) & set(b.index))
    return (np.array(c), np.array([b.loc[m, col] - a.loc[m, col] for m in c]), np.array([np.hypot(b.loc[m, 's_' + col], a.loc[m, 's_' + col]) for m in c]),
            np.array([bool(a.loc[m, 'excl'] or b.loc[m, 'excl']) for m in c]))
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.0), sharex=True)
for i, (col, tag) in enumerate((('I', 'sin corregir'), ('I_corr', 'corregida de fricción'))):
    for j, obj in enumerate(('disco', 'anillo', 'anillo_solo')):
        ax = axs[i, j]; pool = []
        for run, off in (('run1', -0.6), ('run2', 0.6)):
            m, v, s, ex = serie(run, obj, col)
            ax.errorbar(m[~ex] + off, v[~ex] * 1e4, xerr=SM_G, yerr=s[~ex] * 1e4, fmt='o', ms=4.5, mfc='none', mew=1.1, color=COLR[run], capsize=1.5, elinewidth=0.8, label=LAB[run] if (i == 0 and j == 0) else None)
            if ex.any(): ax.errorbar(m[ex] + off, v[ex] * 1e4, xerr=SM_G, yerr=s[ex] * 1e4, fmt='x', ms=6, color=COLR[run], capsize=1.5, elinewidth=0.8, label='masa excluida (5 g)' if (i == 0 and j == 0 and run == 'run1') else None)
            pool += list(v[~ex])
        mu, sg = np.mean(pool), np.std(pool, ddof=1)
        ax.axhspan((mu - sg) * 1e4, (mu + sg) * 1e4, color='0.5', alpha=0.15, lw=0); ax.axhline(mu * 1e4, color='0.3', lw=0.8, label=r'media $\pm\sigma$' if (i == 0 and j == 0) else None)
        ax.axhline(TEO[obj] * 1e4, color=CT, ls='--', lw=1.3, label='esperado' if (i == 0 and j == 0) else None)
        if i == 0: ax.set_title(NOM[obj], fontsize=9)
        if i == 1: ax.set_xlabel('masa colgante (g)')
        if j == 0: ax.set_ylabel(f'$I$ {tag} ($10^{{-4}}$ kg m$^2$)', fontsize=8)
axs[0, 0].legend(loc='upper right', fontsize=6.8)
fig.tight_layout(); save(fig, 'fig_I_vs_m')

# ---------- F7: fracción de par gastada en rozamiento y masa de equilibrio ----------
fig, ax = plt.subplots(figsize=(4.8, 3.0))
sty = {'disco': '-', 'anillo': '--'}
for run in RUNS:
    for obj in ('disco', 'anillo'):
        d = dat[run]; d = d[(d.objeto == obj) & ~d.anomala].sort_values('masa_g'); f = cfg[run]['fric'][obj]
        ax.errorbar(d.masa_g, 100 * f['tau_f'] / d.tau, xerr=SM_G, fmt=sty[obj], marker='o', ms=4, mfc='none', mew=1.1, elinewidth=0.8, capsize=1.5, color=COLR[run], label=f'{LAB[run]} · {"disco" if obj=="disco" else "disco+anillo"}')
ax.axhline(25, color='k', lw=0.9, ls=':'); ax.text(51, 26.5, 'umbral 25 %', ha='right', fontsize=7.5)
ax.set(xlabel='masa colgante (g)', ylabel=r'$\tau_f/\tau$ (%)'); ax.set_ylim(0, 62); ax.legend(fontsize=7)
save(fig, 'fig_friccion_fraccion')

# ---------- F8: resumen de I por run y media, frente a la teoría ----------
res = pd.read_csv(BASE / 'data' / 'resultados' / 'comparacion' / 'resumen_comparacion.csv')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=False)
for ax, obj in zip(axs, ('disco', 'anillo', 'anillo_solo')):
    sub = res[res.objeto == {'disco': 'Disco (+ sensor)', 'anillo': 'Disco + anillo (+ sensor)', 'anillo_solo': 'Anillo solo (disco+anillo − disco)'}[obj]]
    x = np.arange(3); w = 0.38
    for k, (ver, hatch, alpha_) in enumerate((('sin corregir', '///', 0.55), ('corregida (sin fricción)', None, 1.0))):
        r = sub[sub.version == ver].iloc[0]
        vals = np.array([r.I_run1, r.I_run2, r.I_media_todos]) * 1e4; errs = np.array([r.s_run1, r.s_run2, r.s_media_todos]) * 1e4
        ax.bar(x + (k - 0.5) * w, vals, w, yerr=errs, color=[C1, C2, '0.35'], alpha=alpha_, hatch=hatch, edgecolor='white', capsize=2, error_kw={'lw': 0.8})
    ax.axhline(TEO[obj] * 1e4, color=CT, ls='--', lw=1.3)
    ax.set_xticks(x); ax.set_xticklabels(['Run 1', 'Run 2', 'Media'], fontsize=8); ax.set_title(NOM[obj], fontsize=9)
axs[0].set_ylabel(r'$I$ ($10^{-4}$ kg m$^2$)')
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
axs[2].legend(handles=[Patch(fc='0.5', hatch='///', ec='white', alpha=0.6, label='sin corregir'), Patch(fc='0.5', label='corregida'), Line2D([], [], color=CT, ls='--', label='esperado')], fontsize=7, loc='upper right')
fig.tight_layout(); save(fig, 'fig_resumen_I')
print('figuras:', sorted(p.name for p in OUT.glob('*.pdf')))
