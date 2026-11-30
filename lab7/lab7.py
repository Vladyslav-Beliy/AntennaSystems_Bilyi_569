import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, jvp
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

# Варіант 4; формули (7.16), (7.17) методичного посібника.
lam, D, f = 0.035, 1.1, 0.45
k, R, p = 2*np.pi/lam, D/2, 2*f
v = 3.5*R/p
w = 1.5*v
C = .74*jv(1,v)/v + .13
out = Path(__file__).resolve().parent

def signed(theta, plane):
    t = np.deg2rad(theta)
    u = k*R*np.sin(t)
    # Усувні невизначеності: границі за правилом Лопіталя.
    with np.errstate(divide='ignore', invalid='ignore'):
        A = (v*jv(1,v)*jv(0,u)-u*jv(1,u)*jv(0,v))/(v*v-u*u)
        B = jv(1,u)/u
        Q = (u*jv(1,u)*jv(2,w)-w*jv(1,w)*jv(2,u))/(w*w-u*u)
    A = np.where(np.abs(np.abs(u)-v)<1e-7, (jv(0,v)**2+jv(1,v)**2)/2,A)
    B = np.where(np.abs(u)<1e-10,.5,B)
    Q = np.where(np.abs(np.abs(u)-w)<1e-7,(jv(2,w)**2-jv(1,w)*jv(3,w))/2,Q)
    return np.cos(t/2)**2*(.74*A+.26*B+(.25 if plane=='E' else -.25)*Q)/C

def pattern(theta, plane):
    return np.abs(signed(theta,plane))

theta = np.linspace(0,90,45001)
results = {}
for plane in ('E','H'):
    y = signed(theta,plane)
    ix = np.where(y[:-1]*y[1:]<0)[0]
    zeros = [brentq(lambda x: signed(x,plane),theta[i],theta[i+1]) for i in ix]
    half = brentq(lambda x: pattern(x,plane)-.707,0,zeros[0])
    peaks=[]
    for a,b in zip(zeros,zeros[1:]+[90.]):
        r=minimize_scalar(lambda x:-pattern(x,plane),bounds=(a,b),method='bounded')
        if a+1e-4 < r.x < b-1e-4:
            peaks.append((r.x,-r.fun))
    results[plane]=(half,zeros,peaks)
    print(f'{plane}: ширина = {2*half:.4f}°; нулі = {zeros}')
    print('Бічні пелюстки (кут, амплітуда):',peaks)
print(f'k={k:.6f}; R={R}; p={p}; v={v:.6f}; C={C:.6f}')

fig,axs=plt.subplots(2,1,figsize=(10,7),layout='constrained')
for ax in axs:
    for plane,color in [('E','tab:red'),('H','tab:blue')]:
        half,z,peaks=results[plane]
        ax.plot(theta,pattern(theta,plane),color=color,label=f'{plane}: 2θ₀․₅={2*half:.2f}°')
        ax.scatter(z,np.zeros(len(z)),s=10,color=color)
        ax.scatter(*zip(*peaks),s=12,color=color)
        ax.scatter([half],[.707],color=color,s=25)
        ax.axvline(half,color=color,ls=':',lw=.8)
    ax.axhline(.707,color='gray',ls='--',label='0,707')
    ax.set(xlabel='θ, градуси',ylabel='Нормована ДС',ylim=(-.025,1.04))
    ax.grid(alpha=.3); ax.legend(loc='upper right')
axs[0].set(xlim=(0,90),title='Варіант 4 — дзеркальна антена')
axs[1].set(xlim=(0,12),title='Головна та перші бічні пелюстки')
fig.savefig(out/'lab7_linear.png',dpi=200)
fig2,ax=plt.subplots(figsize=(8,5),subplot_kw={'projection':'polar'},layout='constrained')
t=np.linspace(-90,90,9001)
for plane,color in [('E','tab:red'),('H','tab:blue')]:
    ax.plot(np.deg2rad(t),pattern(t,plane),color=color,label=plane)
    half,z,peaks=results[plane]
    ax.scatter(np.deg2rad([-half,half]),[.707,.707],s=15,color=color)
    ax.scatter(np.deg2rad([x for a,b in peaks for x in (-a,a)]),[b for a,b in peaks for _ in range(2)],s=8,color=color)
ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_thetamin(-90); ax.set_thetamax(90); ax.set_ylim(0,1); ax.legend(loc='lower right'); ax.set_title('Полярна ДС у передній напівплощині')
fig2.savefig(out/'lab7_polar.png',dpi=200)
if __name__=='__main__': plt.show()
