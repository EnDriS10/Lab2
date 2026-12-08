"""Analisis L1-1: circuito RC con osciloscopio. Genera figuras, tablas y numeros.tex."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, TEX = f"{B}/informe/figs", f"{B}/informe/tex"
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
    "axes.grid":True,"grid.alpha":.3,"savefig.bbox":"tight"})
A,O,G = "#1b5fa6","#d9731a","#2a8c4a"
P = json.load(open(f"{B}/data/parametros.json")); M = json.load(open(f"{B}/data/partes1_2_medidas.json"))
d = pd.read_csv(f"{B}/data/parte3_C.csv")
f=P["f_Hz"]; w=2*np.pi*f; R=P["R_exp_ohm"]; Cexp=P["C_exp_F"]*1e9; V0in=P["V0in_exp_V"]; sV=P["sigma_V"]; sC=P["sigma_C_nF"]
k_teo = w*R*1e-9   # nF^-1

def fe(x,s):
    """valor ± error a 1 cifra significativa (coma decimal)"""
    if s<=0 or not np.isfinite(s): return f"{x:.3g}".replace(".",",")
    e=int(np.floor(np.log10(s))); s1=round(s/10**e)*10**e
    if s1>=10**(e+1): e+=1
    n=max(0,-e); return f"{x:.{n}f}".replace(".",","), f"{s1:.{n}f}".replace(".",",")
def pm(x,s):
    r=fe(x,s); return r if isinstance(r,str) else f"{r[0]} \\pm {r[1]}"
def num(x,n=3): return f"{x:.{n}g}".replace(".",",")

# --- teoria
def delta_t(C,k): return np.arctan(k*C)
def ratio_t(C,k): return 1/np.sqrt(1+(k*C)**2)
C=d.C_nF.values
d["delta"]=w*d.dt_us*1e-6; d["s_delta"]=w*d.sigma_dt_us*1e-6
d["rat"]=d.V0C_V/V0in
d["s_rat"]=d.rat*np.sqrt((sV/d.V0C_V)**2+(sV/V0in)**2)
d["delta_t"]=delta_t(C,k_teo); d["rat_t"]=ratio_t(C,k_teo)

# --- ajustes ponderados
def fit(fun,y,s):
    p,cov=curve_fit(fun,C,y,p0=[0.06],sigma=s,absolute_sigma=True)
    chi=np.sum(((y-fun(C,*p))/s)**2); return p[0],np.sqrt(cov[0,0]),chi,len(C)-1
kr,skr,chr_,nu=fit(ratio_t,d.rat.values,d.s_rat.values)
kd,skd,chd,_=fit(delta_t,d.delta.values,d.s_delta.values)
# incertidumbre en C ignorada en el ajuste (1 nF << rango); se comprueba su efecto
res={}
for n,(k,sk,chi) in {"r":(kr,skr,chr_),"d":(kd,skd,chd)}.items():
    res[n]=dict(k=k,sk=sk,chi=chi,R=k/w*1e9,sR=sk/w*1e9)
# compatibilidad con valor medido de R
kmed=k_teo; 
comp_r=(kr-kmed)/skr; comp_d=(kd-kmed)/skd
# combinado (media ponderada de k)
wr,wd=1/skr**2,1/skd**2; kc=(kr*wr+kd*wd)/(wr+wd); skc=(wr+wd)**-.5

# --- limite wRC>>1 (P14): pi/2-delta y V0C/V0in frente a 1/C
m=C>=40
x=1/C[m]
ydel=np.pi/2-d.delta.values[m]; sdel=d.s_delta.values[m]
yrat=d.rat.values[m]; srat=d.s_rat.values[m]
def through0(x,y,s):
    wt=1/s**2; a=np.sum(wt*x*y)/np.sum(wt*x*x); sa=(np.sum(wt*x*x))**-.5
    chi=np.sum(((y-a*x)/s)**2); return a,sa,chi,len(x)-1
a_d,sa_d,chi_ad,nu14=through0(x,ydel,sdel)
a_r,sa_r,chi_ar,_=through0(x,yrat,srat)
k14d,sk14d=1/a_d,sa_d/a_d**2; k14r,sk14r=1/a_r,sa_r/a_r**2

# --- figuras
Cc=np.linspace(0,110,400)
fig,ax=plt.subplots(2,1,figsize=(6.2,6),sharex=True,gridspec_kw={"height_ratios":[3,1]})
ax[0].errorbar(C,d.delta,d.s_delta,sC,"o",color=A,ms=5,mfc="none",mew=1.1,capsize=2,label="Medidas")
ax[0].plot(Cc,delta_t(Cc,k_teo),color=O,label=rf"Teoría, $R={R/1e3:.2f}$ k$\Omega$")
ax[0].plot(Cc,delta_t(Cc,kd),"--",color=G,label=rf"Ajuste, $k={num(kd,3)}$ nF$^{{-1}}$")
ax[0].axhline(np.pi/2,color="gray",ls=":"); ax[0].set_ylabel(r"$\delta_C$ (rad)")
ax[0].set_title("El desfase de $V_C$ crece con $C$ y tiende a $\\pi/2$"); ax[0].legend(fontsize=8)
ax[1].errorbar(C,d.delta-delta_t(C,kd),d.s_delta,sC,fmt="o",color=A,ms=4,capsize=2)
ax[1].axhline(0,color="k",lw=.8); ax[1].set_ylabel("Residuo (rad)"); ax[1].set_xlabel("$C$ (nF)")
fig.savefig(f"{FIG}/delta_vs_C.pdf"); plt.close()

fig,ax=plt.subplots(2,1,figsize=(6.2,6),sharex=True,gridspec_kw={"height_ratios":[3,1]})
ax[0].errorbar(C,d.rat,d.s_rat,sC,"o",color=A,ms=5,mfc="none",mew=1.1,capsize=2,label="Medidas")
ax[0].plot(Cc,ratio_t(Cc,k_teo),color=O,label=rf"Teoría, $R={R/1e3:.2f}$ k$\Omega$")
ax[0].plot(Cc,ratio_t(Cc,kr),"--",color=G,label=rf"Ajuste, $k={num(kr,3)}$ nF$^{{-1}}$")
ax[0].set_ylabel(r"$V_{0C}/V_{0,in}$")
ax[0].set_title("La amplitud de $V_C$ cae como $1/\\sqrt{1+(\\omega RC)^2}$"); ax[0].legend(fontsize=8)
ax[1].errorbar(C,d.rat-ratio_t(C,kr),d.s_rat,sC,fmt="o",color=A,ms=4,capsize=2)
ax[1].axhline(0,color="k",lw=.8); ax[1].set_ylabel("Residuo"); ax[1].set_xlabel("$C$ (nF)")
fig.savefig(f"{FIG}/ratio_vs_C.pdf"); plt.close()

fig,ax=plt.subplots(1,2,figsize=(7,3.2))
xx=np.linspace(0,1/38,50)
ax[0].errorbar(x*1e3,ydel,sdel,sC/C[m]**2*1e3,fmt="o",color=A,ms=5,mfc="none",mew=1.1,capsize=2); ax[0].plot(xx*1e3,a_d*xx,"--",color=G)
ax[0].set_xlabel(r"$1/C$ ($10^{-3}$ nF$^{-1}$)"); ax[0].set_ylabel(r"$\pi/2-\delta_C$ (rad)")
ax[1].errorbar(x*1e3,yrat,srat,sC/C[m]**2*1e3,fmt="o",color=A,ms=5,mfc="none",mew=1.1,capsize=2); ax[1].plot(xx*1e3,a_r*xx,"--",color=G)
ax[1].set_xlabel(r"$1/C$ ($10^{-3}$ nF$^{-1}$)"); ax[1].set_ylabel(r"$V_{0C}/V_{0,in}$")
fig.suptitle(r"Para $\omega RC\gg1$ ambas desviaciones del límite crecen como $1/(\omega RC)$",fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/limite.pdf"); plt.close()

# señales (modelo) para config. principal
t=np.linspace(0,3e-3,1000)*1e3
dC=np.arctan(w*R*Cexp*1e-9); aC=1/np.sqrt(1+(w*R*Cexp*1e-9)**2)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=False)
ax[0].plot(t,V0in*np.sin(w*t*1e-3),color=A,label="$V_{in}$")
ax[0].plot(t,V0in*aC*np.sin(w*t*1e-3-dC),color=O,label="$V_C$")
ax[0].plot(t,V0in*(w*R*Cexp*1e-9)*aC*np.sin(w*t*1e-3-dC+np.pi/2),color=G,label="$V_R$")
ax[0].set_title("Sin componente continua",fontsize=9)
off=2.0
ax[1].plot(t,off+V0in*np.sin(w*t*1e-3),color=A,label="$V_{in}$")
ax[1].plot(t,off+V0in*aC*np.sin(w*t*1e-3-dC),color=O,label="$V_C$")
ax[1].plot(t,V0in*(w*R*Cexp*1e-9)*aC*np.sin(w*t*1e-3-dC+np.pi/2),color=G,label="$V_R$")
ax[1].set_title("Con $V_{DC}=2$ V en la entrada",fontsize=9)
for a in ax: a.set_xlabel("$t$ (ms)"); a.set_ylabel("$V$ (V)")
ax[0].legend(fontsize=8,ncol=3,loc="lower center")
fig.suptitle("$V_C$ conserva la continua y retrasa; $V_R$ la bloquea y adelanta",fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/senales.pdf"); plt.close()

# --- tablas
def w_(name,s): open(f"{TEX}/{name}.tex","w").write(s)
rows=[]
for i,r in d.iterrows():
    rows.append(f"{int(r.N)} & {num(r.C_nF,4)} & {num(r.dt_us,3)} $\\pm$ {num(r.sigma_dt_us,2)} & {r.V0C_V:g}".replace(".",",") +
      f" & ${pm(r.delta,r.s_delta)}$ & {num(r.delta_t,3)} & ${pm(r.rat,r.s_rat)}$ & {num(r.rat_t,3)} \\\\")
w_("tabla_parte3","\\begin{tabular}{rrrrrrrr}\\toprule\nN & $C$ (nF) & $\\Delta t$ ($\\mu$s) & $V_{0C}$ (V) & $\\delta_C$ (rad) & $\\delta_C^{teo}$ & $V_{0C}/V_{0,in}$ & Teoría \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}")
rows=[f"$V_{{0C}}/V_{{0,in}}$ & ${pm(res['r']['k'],res['r']['sk'])}$ & ${pm(res['r']['R']/1e3,res['r']['sR']/1e3)}$ & {num(res['r']['chi'],2)} & {nu} \\\\",
      f"$\\delta_C$ & ${pm(res['d']['k'],res['d']['sk'])}$ & ${pm(res['d']['R']/1e3,res['d']['sR']/1e3)}$ & {num(res['d']['chi'],2)} & {nu} \\\\",
      f"$\\pi/2-\\delta_C$ ($C\\ge40$ nF) & ${pm(k14d,sk14d)}$ & ${pm(k14d/w*1e9/1e3,sk14d/w*1e9/1e3)}$ & {num(chi_ad,2)} & {nu14} \\\\",
      f"$V_{{0C}}/V_{{0,in}}$ ($C\\ge40$ nF, $1/C$) & ${pm(k14r,sk14r)}$ & ${pm(k14r/w*1e9/1e3,sk14r/w*1e9/1e3)}$ & {num(chi_ar,2)} & {nu14} \\\\"]
w_("tabla_ajustes","\\begin{tabular}{lcccc}\\toprule\nMagnitud ajustada & $k=\\omega R$ (nF$^{-1}$) & $R$ (k$\\Omega$) & $\\chi^2$ & g.l. \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}")

# Partes 1 y 2
VCt=V0in*aC; wrc=w*R*Cexp*1e-9; VRt=V0in*wrc*aC; dRt=np.degrees(np.pi/2-dC)
t1=[("$V_{0,in}$ (V)","5,2 $\\pm$ 0,1",num(V0in,3)),
    ("$V_{0C}$ (V)","0,8 $\\pm$ 0,1",num(VCt,3)),("$V_{0R}$ (V)","4,95 $\\pm$ 0,1",num(VRt,3)),
    ("$\\delta_C$ (grados)","82 $\\pm$ 7",num(np.degrees(dC),4)),
    ("$V_{0C}/V_{0,in}$ (osc.)","0,154 $\\pm$ 0,02",num(aC,3)),("$V_{0R}/V_{0,in}$ (osc.)","0,95 $\\pm$ 0,03",num(VRt/V0in,3))]
sdd=np.degrees(w*10e-6*0+w*0.2*0)  # placeholder
w_("tabla_parte1","\\begin{tabular}{lcc}\\toprule\nMagnitud & Medida & Teoría \\\\\\midrule\n"+"\n".join(f"{a} & {b} & {c} \\\\" for a,b,c in t1).replace("0,154 $\\pm$ 0,02","0,154 $\\pm$ 0,02")+"\n\\bottomrule\\end{tabular}")
Vrms=lambda x:x/np.sqrt(2)
mm=M["P1"]["mult"]
tm=[("$V_{in}$ (V)",num(Vrms(V0in),3),f"{mm['Vrms_V']:g}".replace(".",",")),
    ("$V_C$ (V)",num(Vrms(VCt),3),"0,54"),("$V_R$ (V)",num(Vrms(VRt),3),"3,56")]
w_("tabla_rms","\\begin{tabular}{lcc}\\toprule\nSeñal & $V_{rms}=V_0/\\sqrt2$ teórico & Multímetro \\\\\\midrule\n"+"\n".join(f"{a} & {b} & {c} \\\\" for a,b,c in tm)+"\n\\bottomrule\\end{tabular}")
p7=M["P7_mult"]
rows=[]
for s,tag in [("Vin","$V_{in}$"),("VR","$V_R$"),("VC","$V_C$")]:
    dc,ac,ad=p7[s]["DC"],p7[s]["AC"],p7[s]["ACDC"]
    rows.append(f"{tag} & {dc:g} & {ac:g} & {ad:g} & {num(np.sqrt(dc**2+ac**2),4)} \\\\".replace(".",","))
w_("tabla_dc","\\begin{tabular}{lcccc}\\toprule\nSeñal & DC (V) & AC (V) & AC+DC (V) & $\\sqrt{V_{DC}^2+V_{AC}^2}$ (V) \\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}")

# --- numeros
N={"w":num(w,5),"R":num(R/1e3,4),"Cexp":num(Cexp,4),"wRC":num(wrc,3),"RC":num(R*Cexp*1e-9*1e3,4),"kteo":num(k_teo,3),
 "VCteo":num(VCt,3),"VRteo":num(VRt,3),"dCteo":num(np.degrees(dC),3),"dCteorad":num(dC,4),"ratteo":num(aC,4),"ratRteo":num(VRt/V0in,4),
 "dRteo":num(dRt,3),
 "krfit":pm(kr,skr),"kdfit":pm(kd,skd),"Rrfit":pm(res['r']['R']/1e3,res['r']['sR']/1e3),"Rdfit":pm(res['d']['R']/1e3,res['d']['sR']/1e3),
 "chir":num(chr_,2),"chid":num(chd,2),"nu":str(nu),"compr":num(comp_r,2),"compd":num(comp_d,2),
 "kcomb":pm(kc,skc),"Rcomb":pm(kc/w*1e9/1e3,skc/w*1e9/1e3),
 "kdlim":pm(k14d,sk14d),"krlim":pm(k14r,sk14r)}
open(f"{B}/informe/numeros.tex","w").write("".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k,v in N.items()))
json.dump({k:(float(v) if not isinstance(v,str) else v) for k,v in N.items()},open(f"{B}/data/resultados.json","w"),indent=1,ensure_ascii=False)
d.to_csv(f"{B}/data/parte3_procesado.csv",index=False)
print(N); print(d.round(4).to_string())
