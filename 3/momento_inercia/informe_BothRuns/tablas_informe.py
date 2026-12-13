"""Genera tablas (.tex) y macros de cifras (numeros.tex) del informe a partir de los resultados de los notebooks.
Ejecutar desde la raíz del proyecto:  python informe_BothRuns/tablas_informe.py"""
import json, math
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path('.'); OUT = BASE / 'informe_BothRuns' / 'tex'; OUT.mkdir(parents=True, exist_ok=True)
RUNS = ['run1', 'run2']
cfg = {r: json.load(open(BASE / 'data' / 'resultados' / r / 'config_y_resultados.json')) for r in RUNS}
c0 = cfg['run1']; G, R = c0['G'], c0['R_POLEA']
TEO = {'disco': c0['I_d_teo'], 'anillo': c0['I_d_teo'] + c0['I_r_teo'], 'anillo_solo': c0['I_r_teo']}
STEO = {'disco': c0['s_d_teo'], 'anillo': math.hypot(c0['s_d_teo'], c0['s_r_teo']), 'anillo_solo': c0['s_r_teo']}
dat = {}
for r in RUNS:
    d = pd.read_csv(BASE / 'data' / 'resultados' / r / 'friccion' / 'I_por_run_con_y_sin_friccion.dat', sep='\t')
    reg = pd.read_csv(BASE / 'data' / 'resultados' / r / 'regresiones_por_run.csv')[['objeto', 'masa_g', 'r2']]
    d = d.merge(reg, on=['objeto', 'masa_g'])
    d['anom'] = [m in cfg[r]['MASAS_ANOMALAS'][o] for o, m in zip(d.objeto, d.masa_g)]
    d['excl'] = [m in cfg[r]['MASAS_EXCLUIDAS'][o] for o, m in zip(d.objeto, d.masa_g)]
    dat[r] = d

def fe(v, s=None, scale=1.0, math_=True):
    """'v ± s' con 1 cifra significativa en la incertidumbre (criterio del Seminario 3)."""
    v = v / scale
    if s is None or not np.isfinite(s):
        out = f'{v:.3f}'
        return f'${out}$' if math_ else out
    s = s / scale; e = math.floor(math.log10(s)); s1 = round(s / 10 ** e) * 10 ** e
    e = math.floor(math.log10(s1)); d = max(0, -e)
    out = f'{v:.{d}f} \\pm {s1:.{d}f}'
    return f'${out}$' if math_ else out
def f1(v, d=1): return f'${v:.{d}f}$'
def std1(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return x.std(ddof=1) if len(x) > 1 else np.nan
def tex(name, body): (OUT / name).write_text(body, encoding='utf-8')

NOM = {'disco': 'Disco (+ sensor)', 'anillo': 'Disco + anillo (+ sensor)', 'anillo_solo': 'Anillo solo'}

# ------------------------------------------------------------------ Tablas de α por run (a, b)
for obj in ('disco', 'anillo'):
    L = [r'\begin{tabular}{r r | r c | r c}', r'\toprule',
         r'$m$ (g) & $P=mg$ (N) & $\alpha_1$ (rad/s$^2$) & $R^2$ & $\alpha_2$ (rad/s$^2$) & $R^2$ \\', r'\midrule']
    ms = sorted(set(dat['run1'][dat['run1'].objeto == obj].masa_g) | set(dat['run2'][dat['run2'].objeto == obj].masa_g))
    for m in ms:
        cells = []
        for r in RUNS:
            x = dat[r][(dat[r].objeto == obj) & (dat[r].masa_g == m)]
            if len(x) == 0: cells += ['--', '--']; continue
            x = x.iloc[0]; mark = r'$^{\dagger}$' if x.anom else (r'$^{*}$' if x.excl else '')
            cells += [fe(x.alpha, x.s_alpha) + mark, f'{x.r2:.4f}']
        L.append(f'{m:g} & {m/1000*G:.4f} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    tex(f'tab_alpha_{obj}.tex', '\n'.join(L))

# ------------------------------------------------------------------ Tablas a–d (medias de las dos runs)
def por_masa(obj, col):
    out = {}
    for r in RUNS:
        d = dat[r]; d = d[(d.objeto == obj) & ~d.excl]
        for _, x in d.iterrows(): out.setdefault(x.masa_g, {})[r] = x[col]
    return out
for obj in ('disco', 'anillo'):
    A, I, Ic = por_masa(obj, 'alpha'), por_masa(obj, 'I'), por_masa(obj, 'I_corr')
    L = [r'\begin{tabular}{r r r r r r}', r'\toprule',
         r'a) $m$ (g) & a) $P$ (N) & b) $\bar\alpha\pm\sigma$ (rad/s$^2$) & c) $\bar I_{\rm sin\,corr}\pm\sigma$ & c) $\bar I_{\rm corr}\pm\sigma$ & d) $I_{\rm esp}$ \\',
         r' & & & ($10^{-4}$ kg\,m$^2$) & ($10^{-4}$ kg\,m$^2$) & ($10^{-4}$ kg\,m$^2$) \\', r'\midrule']
    for m in sorted(A):
        va = [A[m][r] for r in A[m]]; vi = [I[m][r] for r in I[m]]; vc = [Ic[m][r] for r in Ic[m]]
        n = len(va); star = r'$^{\ddagger}$' if n == 1 else ''
        def cell(v, sc, force_nd=None):
            return fe(np.mean(v), std1(v), sc) if len(v) > 1 else f'${np.mean(v)/sc:.3f}$'
        L.append(f'{m:g} & {m/1000*G:.4f} & {cell(va,1)}{star} & {cell(vi,1e-4)}{star} & {cell(vc,1e-4)}{star} & {TEO[obj]/1e-4:.3f} \\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    tex(f'tab_abcd_{obj}.tex', '\n'.join(L))

# ------------------------------------------------------------------ Resumen final (P3)
res = pd.read_csv(BASE / 'data' / 'resultados' / 'comparacion' / 'resumen_comparacion.csv')
res['key'] = res.objeto.map({'Disco (+ sensor)': 'disco', 'Disco + anillo (+ sensor)': 'anillo', 'Anillo solo (disco+anillo − disco)': 'anillo_solo'})
L = [r'\begin{tabular}{l c c c c c r}', r'\toprule',
     r'Objeto & $I_{\rm sin\,corr}$ (media) & $I_{\rm corr}$ Run 1 & $I_{\rm corr}$ Run 2 & $I_{\rm corr}$ media & $I_{\rm teórico}$ & $\Delta$ (\%) \\', r'\midrule']
for key in ('disco', 'anillo', 'anillo_solo'):
    a = res[(res.key == key) & (res.version == 'sin corregir')].iloc[0]; b = res[(res.key == key) & (res.version != 'sin corregir')].iloc[0]
    L.append(f'{NOM[key]} & {fe(a.I_media_todos, a.s_media_todos, 1e-4)} & {fe(b.I_run1, b.s_run1, 1e-4)} & {fe(b.I_run2, b.s_run2, 1e-4)} & '
             f'{fe(b.I_media_todos, b.s_media_todos, 1e-4)} & {fe(TEO[key], STEO[key], 1e-4)} & ${b.dif_media_pct:+.1f}$ \\\\')
L += [r'\bottomrule', r'\end{tabular}']
tex('tab_final.tex', '\n'.join(L))

# ------------------------------------------------------------------ Fricción y equilibrio
fr = pd.read_csv(BASE / 'data' / 'resultados' / 'comparacion' / 'friccion_y_equilibrio_comparacion.csv')
L = [r'\begin{tabular}{l c c c c c}', r'\toprule',
     r'Objeto & $\tau_f$ Run 1 (mN\,m) & $\tau_f$ Run 2 (mN\,m) & $m_{\rm eq}$ Run 1 (g) & $m_{\rm eq}$ Run 2 (g) & $I$ ajuste conjunto \\', r'\midrule']
for k, row in fr.iterrows():
    obj = 'disco' if k == 0 else 'anillo'
    L.append(f'{NOM[obj]} & {fe(row.tau_f_run1_mNm, row.s_tf1)} & {fe(row.tau_f_run2_mNm, row.s_tf2)} & '
             f'{fe(cfg["run1"]["equilibrio"][obj]["m_eq_g"], cfg["run1"]["equilibrio"][obj]["s_m_eq_g"])} & '
             f'{fe(cfg["run2"]["equilibrio"][obj]["m_eq_g"], cfg["run2"]["equilibrio"][obj]["s_m_eq_g"])} & {fe(row.I_conjunto, row.s_I_conjunto, 1e-4)} \\\\')
L += [r'\bottomrule', r'\end{tabular}']
tex('tab_friccion.tex', '\n'.join(L))
I_conj = {'disco': (fr.I_conjunto[0], fr.s_I_conjunto[0]), 'anillo': (fr.I_conjunto[1], fr.s_I_conjunto[1])}
I_conj['anillo_solo'] = (I_conj['anillo'][0] - I_conj['disco'][0], math.hypot(I_conj['anillo'][1], I_conj['disco'][1]))

# ------------------------------------------------------------------ Criterios de exclusión (masas bajas)
rows = []
for r in RUNS:
    eq = pd.read_csv(BASE / 'data' / 'resultados' / r / 'friccion' / 'equilibrio_y_exclusion.csv')
    for _, x in eq[eq.masa_g <= 15].iterrows(): rows.append((r, x))
L = [r'\begin{tabular}{l l r r r r r}', r'\toprule',
     r'Run & Objeto & $m$ (g) & $m/m_{\rm eq}$ & $\tau_f/\tau$ (\%) & sesgo de $I$ (\%) & $z_{\rm loo}$ \\', r'\midrule']
last = None
for r, x in rows:
    o = {'disco': 'Disco', 'anillo': 'Disco + anillo'}[x.objeto]
    if last and last != (r, o): L.append(r'\midrule')
    last = (r, o)
    L.append(f'{r.replace("run","Run ")} & {o} & {x.masa_g:g} & {x.m_sobre_meq:.1f} & {x.frac_fric_pct:.0f} & ${x.sesgo_I_pct:+.0f}$ & ${x.z_loo:+.1f}$ \\\\')
L += [r'\bottomrule', r'\end{tabular}']
tex('tab_exclusion.tex', '\n'.join(L))

# ------------------------------------------------------------------ Apéndice: I por run y masa (todas las masas usadas)
for key in ('disco', 'anillo', 'anillo_solo'):
    cs = pd.read_csv(BASE / 'data' / 'resultados' / 'comparacion' / f'por_masa_{key}_I.csv'); cc = pd.read_csv(BASE / 'data' / 'resultados' / 'comparacion' / f'por_masa_{key}_Icorr.csv')
    L = [r'\begin{tabular}{r | c c | c c}', r'\toprule', r'$m$ (g) & $I_{\rm sin\,corr}$ Run 1 & $I_{\rm sin\,corr}$ Run 2 & $I_{\rm corr}$ Run 1 & $I_{\rm corr}$ Run 2 \\', r'\midrule']
    for (_, a), (_, b) in zip(cs.iterrows(), cc.iterrows()):
        g = lambda x, v, s: fe(x[v], x[s], 1e-4) if np.isfinite(x[v]) else '--'
        L.append(f'{a.masa_g:g} & {g(a,"v_run1","s_run1")} & {g(a,"v_run2","s_run2")} & {g(b,"v_run1","s_run1")} & {g(b,"v_run2","s_run2")} \\\\')
    L += [r'\bottomrule', r'\end{tabular}']
    tex(f'tab_ap_I_{key}.tex', '\n'.join(L))

# ------------------------------------------------------------------ Macros con cifras para el texto
M = {}
def mac(name, val): M[name] = val
for key in ('disco', 'anillo', 'anillo_solo'):
    K = {'disco': 'Disco', 'anillo': 'Anillo', 'anillo_solo': 'Solo'}[key]
    a = res[(res.key == key) & (res.version == 'sin corregir')].iloc[0]; b = res[(res.key == key) & (res.version != 'sin corregir')].iloc[0]
    mac(f'Isin{K}', fe(a.I_media_todos, a.s_media_todos, 1e-4, False)); mac(f'Icorr{K}', fe(b.I_media_todos, b.s_media_todos, 1e-4, False))
    mac(f'IcorrUno{K}', fe(b.I_run1, b.s_run1, 1e-4, False)); mac(f'IcorrDos{K}', fe(b.I_run2, b.s_run2, 1e-4, False))
    mac(f'IsinUno{K}', fe(a.I_run1, a.s_run1, 1e-4, False)); mac(f'IsinDos{K}', fe(a.I_run2, a.s_run2, 1e-4, False))
    mac(f'Iteo{K}', fe(TEO[key], STEO[key], 1e-4, False)); mac(f'DifCorr{K}', f'{b.dif_media_pct:+.1f}'); mac(f'DifSin{K}', f'{a.dif_media_pct:+.0f}')
    mac(f'DifUno{K}', f'{b.dif_run1_pct:+.1f}'); mac(f'DifDos{K}', f'{b.dif_run2_pct:+.1f}')
    mac(f'Iconj{K}', fe(*I_conj[key], 1e-4, False)); mac(f'DifConj{K}', f'{100*(I_conj[key][0]-TEO[key])/TEO[key]:+.1f}')
for k, obj in ((0, 'disco'), (1, 'anillo')):
    K = {'disco': 'Disco', 'anillo': 'Anillo'}[obj]; row = fr.iloc[k]
    mac(f'tauUno{K}', fe(row.tau_f_run1_mNm, row.s_tf1, 1, False)); mac(f'tauDos{K}', fe(row.tau_f_run2_mNm, row.s_tf2, 1, False))
    mac(f'meqUno{K}', f'{row.m_eq_run1_g:.1f}'); mac(f'meqDos{K}', f'{row.m_eq_run2_g:.1f}'); mac(f'tauRatio{K}', f'{row.tau_f_run2_mNm/row.tau_f_run1_mNm:.1f}')
    eq1 = pd.read_csv(BASE / 'data' / 'resultados' / 'run1' / 'friccion' / 'equilibrio_y_exclusion.csv'); x = eq1[(eq1.masa_g == 5) & (eq1.objeto == obj)].iloc[0]
    mac(f'cincoFrac{K}', f'{x.frac_fric_pct:.0f}'); mac(f'cincoRazon{K}', f'{x.m_sobre_meq:.1f}'); mac(f'cincoSesgo{K}', f'{x.sesgo_I_pct:.0f}')
# sensor
Id = res[(res.key == 'disco') & (res.version != 'sin corregir')].iloc[0]
Is, sIs = Id.I_media_todos - TEO['disco'], math.hypot(Id.s_media_todos, STEO['disco'])
mac('Isensor', fe(Is, sIs, 1e-6, False))
# calidad de regresión
used = pd.concat([dat[r][~dat[r].excl].assign(run=r) for r in RUNS]); mac('Rmin', f'{used.r2.min():.4f}'); mac('Rmed', f'{used.r2.median():.5f}')
mac('nRuns', str(sum(len(dat[r]) for r in RUNS)))
# run 2 disco 25 g: z leave-one-out
d2 = dat['run2'][(dat['run2'].objeto == 'disco')]; a25 = d2[d2.masa_g == 25].iloc[0]; oth = d2[(d2.masa_g != 25)]
oth = oth[~oth.anom]; b_, a_ = np.polyfit(oth.alpha, oth.tau, 1); n = len(oth); s = math.sqrt(np.sum((oth.tau - (a_ + b_ * oth.alpha)) ** 2) / (n - 2))
sp = s * math.sqrt(1 + 1 / n + (a25.alpha - oth.alpha.mean()) ** 2 / np.sum((oth.alpha - oth.alpha.mean()) ** 2))
mac('zAnom', f'{(a25.tau-(a_+b_*a25.alpha))/sp:.0f}'.replace('-', '$-$')); mac('alphaAnom', f'{a25.alpha:.1f}')
mac('alphaTreinta', f'{d2[d2.masa_g==30].alpha.iloc[0]:.1f}'); mac('alphaCuarenta', f'{d2[d2.masa_g==40].alpha.iloc[0]:.1f}')
d1 = dat['run1']; mac('alphaVeinticincoUno', f"{d1[(d1.objeto=='disco')&(d1.masa_g==25)].alpha.iloc[0]:.1f}")
(BASE / 'informe_BothRuns' / 'numeros.tex').write_text('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in M.items()) + '\n', encoding='utf-8')
print(len(M), 'macros;', sorted(OUT.glob('*.tex')).__len__(), 'tablas')
print({k: M[k] for k in ('IcorrDisco', 'IcorrAnillo', 'IcorrSolo', 'IteoSolo', 'Isensor', 'zAnom', 'alphaAnom', 'IconjSolo', 'DifConjSolo', 'Rmin')})
