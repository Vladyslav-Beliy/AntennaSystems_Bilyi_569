import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

lam, l, d, h = 0.035, 0.237, 0.023, 0.12
# Рис. 4.7: інтерполяція між кривими epsilon=2 та 2.5.
v_rel = 0.84
xi = 1 / v_rel
out = Path(__file__).resolve().parent

def raw(theta, rods, plane):
    t = np.deg2rad(theta)
    x = np.pi*d/lam*np.sin(t)
    element = np.ones_like(x)
    np.divide(2*j1(x), x, out=element, where=np.abs(x)>1e-12)
    wave = np.sinc(l/lam*(xi-np.cos(t)))
    array = np.cos(np.pi*h/lam*np.sin(t)) if rods == 2 else 1
    return np.abs(wave*element*array*(np.cos(t) if plane=='E' else 1))

def zeros(rods, plane):
    z = [np.degrees(np.arccos(xi-m*lam/l)) for m in range(1,30) if 0 <= xi-m*lam/l < 1]
    if rods==2:
        z += [np.degrees(np.arcsin((m+0.5)*lam/h)) for m in range(20) if (m+0.5)*lam/h < 1]
    if plane=='E': z.append(90.)
    return sorted(z)

theta = np.linspace(0,90,18001)
results = {}
for rods in (1,2):
    for plane in ('H','E'):
        z = zeros(rods,plane)
        bounds = sorted(set([0.,90.]+z))
        peaks=[]
        for a,b in zip(bounds[:-1],bounds[1:]):
            opt=minimize_scalar(lambda x:-raw(x,rods,plane),bounds=(a,b),method='bounded')
            p=max([a,b,opt.x],key=lambda x:raw(x,rods,plane))
            peaks.append((p,float(raw(p,rods,plane))))
        norm=max(v for _,v in peaks)
        F=lambda x: raw(x,rods,plane)/norm
        level=1/np.sqrt(2)
        cross=brentq(lambda x:F(x)-level,peaks[0][0],bounds[1])
        results[rods,plane] = dict(zeros=z, peaks=[(p,v/norm) for p,v in peaks], width=2*cross, norm=norm, axis=float(F(0)))
        print(rods,plane,results[rods,plane])
for rods in (1,2):
    fig,ax=plt.subplots(figsize=(9,4.8))
    for plane in ('H','E'):
        r=results[rods,plane]; line,=ax.plot(theta,raw(theta,rods,plane)/r['norm'],label=plane)
        c=line.get_color(); ax.scatter(r['zeros'],np.zeros(len(r['zeros'])),color=c,marker='x',s=25)
        ax.scatter(*zip(*r['peaks']),color=c,s=22)
        ax.axvline(r['width']/2,color=c,ls=':',lw=1,label=f'{plane}: {r["width"]:.2f}°')
    ax.axhline(1/np.sqrt(2),color='gray',ls='--',label='0,707')
    ax.set(xlim=(0,90),ylim=(-.035,1.06),xlabel='θ, градуси',ylabel='Нормована ДС',title=f'Варіант 4 — {rods} стриж.');ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/f'lab4_{rods}_linear.png',dpi=200)
    fig,ax=plt.subplots(figsize=(8,5),subplot_kw={'projection':'polar'})
    t=np.linspace(-90,90,3601)
    for plane in ('H','E'):
        r=results[rods,plane];ax.plot(np.deg2rad(t),raw(t,rods,plane)/r['norm'],label=plane)
    ax.set_theta_zero_location('N');ax.set_theta_direction(-1);ax.set_thetamin(-90);ax.set_thetamax(90);ax.set_ylim(0,1);ax.legend(loc='lower right');ax.set_title(f'Полярна ДС — {rods} стриж.');fig.tight_layout();fig.savefig(out/f'lab4_{rods}_polar.png',dpi=200)
if __name__=='__main__': plt.show()
