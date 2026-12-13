"""Giro manual del disco + caída de un objeto: fases, ω(t), L antes/después. Ejecutar desde la raíz: python informe_BothRuns/mano_analisis.py"""
import json, math, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9,'axes.grid':True,'grid.alpha':.3})
d=np.loadtxt('data/input/mano/mano_disco_posicion.dat'); t,th=d.T
c=json.load(open('data/resultados/run1/config_y_resultados.json'))
import pandas as pd
res=pd.read_csv('data/resultados/comparacion/resumen_comparacion.csv'); r=res[res.version!='sin corregir']
Id,sId=r.iloc[0].I_media_todos,r.iloc[0].s_media_todos            # disco corregido de fricción (media 2 runs)
Ida,sIda=r.iloc[1].I_media_todos,r.iloc[1].s_media_todos          # disco+anillo
Ir_teo=c['I_r_teo']; T0=2.24                                      # instante del impacto (máx |alpha|)
def fit(t0,t1):
    m=(t>=t0)&(t<=t1); x=t[m]-T0; y=th[m]; A=np.vander(x,3,increasing=True); k=np.linalg.lstsq(A,y,rcond=None)[0]
    cov=np.sum((y-A@k)**2)/(len(x)-3)*np.linalg.inv(A.T@A); return k[1],math.sqrt(cov[1,1]),2*k[2],2*math.sqrt(cov[2,2])
W={'antes':(0.85,2.12),'despues':(2.34,2.50),'tarde':(2.60,4.32)}; F={k:fit(*v) for k,v in W.items()}
wb,swb=F['antes'][:2]; out={}
def mac(k,v): out[k]=v
for k in ('despues','tarde'):
    wa,swa=F[k][:2]; La=Ida*wa; Lb=Id*wb
    sLb=Lb*math.hypot(sId/Id,swb/wb); sLa=La*math.hypot(sIda/Ida,swa/wa); var=(La-Lb)/Lb*100
    sv=100*math.hypot(sLa/Lb,La*sLb/Lb**2)
    mac('L'+k,f'{La*1e3:.2f}'); mac('sL'+k,f'{sLa*1e3:.2f}'); mac('var'+k,f'{var:+.0f}'.replace('-','$-$')); mac('svar'+k,f'{sv:.0f}')
    mac('w'+k,f'{wa:.2f}'); mac('sw'+k,f'{swa:.2f}'); mac('ratio'+k,f'{wb/wa:.2f}'); mac('Iobj'+k,f'{(Id*wb/wa-Id)*1e4:.2f}')
    mac('alpha'+k,f'{-F[k][2]:.2f}'); mac('salpha'+k,f'{F[k][3]:.2f}')
mac('Lantes',f'{Id*wb*1e3:.2f}'); mac('sLantes',f'{Id*wb*math.hypot(sId/Id,swb/wb)*1e3:.2f}')
mac('wantes',f'{wb:.2f}'); mac('swantes',f'{swb:.2f}'); mac('alphaantes',f'{-F["antes"][2]:.2f}'); mac('salphaantes',f'{F["antes"][3]:.2f}')
mac('ratioteo',f'{(Id+Ir_teo)/Id:.2f}'); mac('Iobjteo',f'{Ir_teo*1e4:.3f}')
mac('tauantes',f'{Id*-F["antes"][2]*1e3:.2f}'); mac('taudesp',f'{Ida*-F["tarde"][2]*1e3:.2f}')
mac('Idisc',f'{Id*1e4:.2f}'); mac('Idiscanillo',f'{Ida*1e4:.2f}')
mac('wmax',f'{savgol_filter(th,7,3,deriv=1,delta=.02).max():.1f}'); mac('alphapico',f'{savgol_filter(th,7,3,deriv=2,delta=.02).max():.0f}')
open('informe_BothRuns/numeros_mano.tex','w').write('\n'.join(f'\\newcommand{{\\m{k}}}{{{v}}}' for k,v in out.items())+'\n'); print(out)
# ---- figura
w=savgol_filter(th,7,3,deriv=1,delta=.02)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1)); C1,C2,CT='#1b5fa6','#d9731a','#2a8c4a'
for a in ax:
    a.axvspan(0,.62,color='#bbb',alpha=.3,lw=0); a.axvspan(.62,.8,color=C2,alpha=.15,lw=0); a.axvspan(.8,2.15,color=C1,alpha=.08,lw=0); a.axvspan(2.15,2.34,color='#c33',alpha=.15,lw=0); a.axvspan(2.34,4.32,color=CT,alpha=.08,lw=0); a.set_xlabel('$t$ (s)')
ax[0].plot(t,th,'o',ms=2.2,mfc='none',mew=.6,c='k'); ax[0].set_ylabel(r'$\theta$ (rad)'); ax[0].set_title('El disco gira libre y frena tras soltar el objeto',fontsize=8.5)
ax[1].plot(t,w,'o',ms=2.6,mfc='none',mew=.6,c='k',label=r'$\omega$ (Savitzky–Golay)')
for k,col in (('antes',C1),('despues',CT),('tarde','#777')):
    a0,a1=W[k]; x=np.linspace(a0,a1,50); wv,_,al,_=F[k]; ax[1].plot(x,wv+al*(x-T0),c=col,lw=2,label={'antes':'ajuste antes','despues':'ajuste justo después','tarde':'ajuste tardío'}[k])
    xe=np.linspace(min(a0,T0),max(a1,T0),20); ax[1].plot(xe,wv+al*(xe-T0),c=col,lw=.8,ls='--')
ax[1].axvline(T0,c='#c33',lw=.8,ls=':'); ax[1].set_ylabel(r'$\omega$ (rad/s)'); ax[1].set_title(r'$\omega$ cae a $\approx1/4$ en $\sim0{,}15$ s: impacto del objeto',fontsize=8.5); ax[1].legend(fontsize=6.5,loc='upper right',bbox_to_anchor=(1,.93))
for a,txt in ((ax[0],''),):pass
ax[1].text(.31,1,'mano',ha='center',fontsize=7,va='bottom'); ax[1].text(.71,35,'empujón',ha='center',fontsize=6.5); ax[1].text(1.5,33.5,'giro libre',ha='center',fontsize=7)
ax[1].text(2.18,12,'impacto',ha='right',fontsize=7,color='#c33'); ax[1].text(3.4,9.5,'giro libre\n(disco+objeto)',ha='center',fontsize=7); ax[1].set_ylim(-2,38)
fig.tight_layout(); fig.savefig('informe_BothRuns/figs/fig_mano.pdf'); print('fig ok')
