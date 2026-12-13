"""Tablas (.tex) y macros de cifras (numeros.tex) del informe con la Run 1.  Ejecutar desde la raíz:  python informe/tablas_informe.py"""
import sys, math
sys.path.insert(0, 'informe')
import re, numpy as np, pandas as pd
from run1_datos import *
def coma(t): return re.sub(r'(\d)\.(\d)', r'\1{,}\2', t)   # coma decimal española

OUT = BASE / 'informe' / 'tex'; OUT.mkdir(parents=True, exist_ok=True)
def fe(v, s=None, scale=1.0, math_=True):
    """'v ± s' con 1 cifra significativa en la incertidumbre (criterio del Seminario 3)."""
    v = v / scale
    if s is None or not np.isfinite(s):
        out = f'{v:.3f}'; return f'${out}$' if math_ else out
    s = s / scale; e = math.floor(math.log10(s)); s1 = round(s / 10 ** e) * 10 ** e
    e = math.floor(math.log10(s1)); dd = max(0, -e); out = f'{v:.{dd}f} \\pm {s1:.{dd}f}'
    return f'${out}$' if math_ else out
def tex(name, body): (OUT / name).write_text(coma(body), encoding='utf-8')
def mark(x): return r'$^{*}$' if x.excl else ''

# ---------------- α por masa (disco y disco+anillo)
L = [r'\begin{tabular}{r r | r c | r c}', r'\toprule',
     r'$m$ (g) & $P=mg$ (N) & \multicolumn{2}{c|}{Disco} & \multicolumn{2}{c}{Disco + anillo} \\', r' & & $\alpha$ (rad/s$^2$) & $R^2$ & $\alpha$ (rad/s$^2$) & $R^2$ \\', r'\midrule']
A = {o: d[d.objeto == o].set_index('masa_g') for o in ('disco', 'anillo')}
for m in sorted(A['disco'].index):
    cells = []
    for o in ('disco', 'anillo'):
        x = A[o].loc[m]; cells += [fe(x.alpha, x.s_alpha) + mark(x), f'{x.r2:.4f}']
    L.append(f'{m:g} & {m/1000*G:.4f} & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']; tex('tab_alpha.tex', '\n'.join(L))

# ---------------- Tablas a–d por objeto
for obj in ('disco', 'anillo'):
    L = [r'\begin{tabular}{r r r r r r}', r'\toprule',
         r'$m$ (g) & $P$ (N) & $\alpha\pm\sigma_\alpha$ (rad/s$^2$) & $I_{\rm sin\,corr}\pm\sigma$ & $I_{\rm corr}\pm\sigma$ & $I_{\rm esp}$ \\',
         r' & & & ($10^{-4}$ kg\,m$^2$) & ($10^{-4}$ kg\,m$^2$) & ($10^{-4}$ kg\,m$^2$) \\', r'\midrule']
    for _, x in d[d.objeto == obj].sort_values('masa_g').iterrows():
        L.append(f'{x.masa_g:g}{mark(x)} & {x.masa_g/1000*G:.4f} & {fe(x.alpha, x.s_alpha)} & {fe(x.I, x.s_I, 1e-4)} & {fe(x.I_corr, x.s_I_corr, 1e-4)} & {TEO[obj]/1e-4:.3f} \\\\')
    L += [r'\bottomrule', r'\end{tabular}']; tex(f'tab_abcd_{obj}.tex', '\n'.join(L))

# ---------------- Resumen final
L = [r'\begin{tabular}{l c c c c c c}', r'\toprule',
     r'Objeto & $I_{\rm sin\,corr}$ & $I_{\rm corr}\pm\sigma_{\rm disp}$ & $\sigma_{\rm sist}$ ($r$) & $I_{\rm teórico}$ & $\Delta$ (\%) & $z$ \\', r'\midrule']
RS = {k: resumen(k) for k in ('disco', 'anillo', 'anillo_solo')}
for k in RS:
    r = RS[k]
    L.append(f'{NOM[k]} & {fe(r["I"], r["sI"], 1e-4)} & {fe(r["Ic"], r["sIc"], 1e-4)} & ${r["sist"]/1e-4:.1f}$ & {fe(r["teo"], r["steo"], 1e-4)} & ${r["dif"]:+.1f}$ & ${r["z"]:.1f}$ \\\\')
L += [r'\bottomrule', r'\end{tabular}']; tex('tab_final.tex', '\n'.join(L))

# ---------------- Fricción y equilibrio
L = [r'\begin{tabular}{l c c c c}', r'\toprule', r'Objeto & $\tau_f$ (mN\,m) & $m_{\rm eq}$ (g) & $I$ (pendiente de $\tau(\alpha)$) & $R^2$ \\', r'\midrule']
for o in ('disco', 'anillo'):
    f = fric[o]; e = equil[o]
    L.append(f'{NOM[o]} & {fe(f["tau_f"]*1e3, f["s_tau_f"]*1e3)} & {fe(e["m_eq_g"], e["s_m_eq_g"])} & {fe(f["I_fr"], f["s_I_fr"], 1e-4)} & ${f["r2"]:.4f}$ \\\\')
L += [r'\bottomrule', r'\end{tabular}']; tex('tab_friccion.tex', '\n'.join(L))

# ---------------- Exclusión (masas bajas)
L = [r'\begin{tabular}{l r r r r r}', r'\toprule', r'Objeto & $m$ (g) & $m/m_{\rm eq}$ & $\tau_f/\tau$ (\%) & sesgo de $I$ (\%) & $z_{\rm loo}$ \\', r'\midrule']
last = None
for _, x in d[d.masa_g <= 15].assign(o=lambda t: t.objeto.map({'disco': 0, 'anillo': 1})).sort_values(['o', 'masa_g']).iterrows():
    o = {'disco': 'Disco', 'anillo': 'Disco + anillo'}[x.objeto]
    if last and last != o: L.append(r'\midrule')
    last = o
    L.append(f'{o} & {x.masa_g:g} & {x.m_sobre_meq:.1f} & {x.frac_fric_pct:.0f}{"$^{*}$" if x.excl else ""} & ${x.sesgo_I_pct:+.0f}$ & ${x.z_loo:+.1f}$ \\\\')
L += [r'\bottomrule', r'\end{tabular}']; tex('tab_exclusion.tex', '\n'.join(L))

# ---------------- Apéndice: I por masa
for key in ('disco', 'anillo', 'anillo_solo'):
    s = serie(key); L = [r'\begin{tabular}{r c c}', r'\toprule', r'$m$ (g) & $I_{\rm sin\,corr}$ & $I_{\rm corr}$ \\', r'\midrule']
    for _, x in s.iterrows(): L.append(f'{x.masa_g:g}{mark(x)} & {fe(x.I, x.s_I, 1e-4)} & {fe(x.I_corr, x.s_I_corr, 1e-4)} \\\\')
    L += [r'\bottomrule', r'\end{tabular}']; tex(f'tab_ap_I_{key}.tex', '\n'.join(L))

# ---------------- Macros
M = {}
def mac(n, v): M[n] = v
for key, K in (('disco', 'Disco'), ('anillo', 'Anillo'), ('anillo_solo', 'Solo')):
    r = RS[key]
    mac(f'Isin{K}', fe(r['I'], r['sI'], 1e-4, False)); mac(f'Icorr{K}', fe(r['Ic'], r['sIc'], 1e-4, False)); mac(f'Isist{K}', f'{r["sist"]/1e-4:.1f}'.replace('.', ','))
    mac(f'Iteo{K}', fe(r['teo'], r['steo'], 1e-4, False)); mac(f'DifCorr{K}', f'{r["dif"]:+.0f}'); mac(f'DifSin{K}', f'{r["dif_sin"]:+.0f}'); mac(f'z{K}', f'{r["z"]:.1f}'); mac(f'nMasas{K}', str(r['n']))
for o, K in (('disco', 'Disco'), ('anillo', 'Anillo')):
    f = fric[o]; e = equil[o]
    mac(f'tau{K}', fe(f['tau_f'] * 1e3, f['s_tau_f'] * 1e3, 1, False)); mac(f'meq{K}', fe(e['m_eq_g'], e['s_m_eq_g'], 1, False)); mac(f'Ifit{K}', fe(f['I_fr'], f['s_I_fr'], 1e-4, False))
    x = d[(d.masa_g == 5) & (d.objeto == o)].iloc[0]
    mac(f'cincoFrac{K}', f'{x.frac_fric_pct:.0f}'); mac(f'cincoRazon{K}', f'{x.m_sobre_meq:.1f}'); mac(f'cincoSesgo{K}', f'{x.sesgo_I_pct:.0f}')
x = d[(d.masa_g == 10) & (d.objeto == 'anillo')].iloc[0]; mac('diezFracAnillo', f'{x.frac_fric_pct:.0f}')
Is, sIs = RS['disco']['Ic'] - TEO['disco'], math.hypot(RS['disco']['stot'], 0)
mac('Isensor', fe(Is, sIs, 1e-6, False))
r_necesario = R * TEO['disco'] / RS['disco']['Ic'] * 1e3; mac('rNecDisco', f'{r_necesario:.1f}'.replace('.', ','))
mac('sigRrel', f'{SR/R*100:.1f}'.replace('.', ','))
mac('rNecAnillo', f'{R * TEO["anillo"] / RS["anillo"]["Ic"] * 1e3:.1f}'.replace('.', ','))
used = d[~d.excl]; mac('Rmin', f'{d.r2.min():.4f}'); mac('Rmed', f'{d.r2.median():.5f}'); mac('nReg', str(len(d))); mac('nUsados', str(len(used)))
(BASE / 'informe' / 'numeros.tex').write_text(coma('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in M.items()) + '\n'), encoding='utf-8')
print(M)
