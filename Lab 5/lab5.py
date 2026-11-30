import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path
out=Path(__file__).resolve().parent
lam,a,d,N,nu=0.035,0.023,0.02,14,1
k=2*np.pi/lam
lg=lam/np.sqrt(1-(lam/(2*a))**2)
xi=2*np.pi*d/lg-nu*np.pi

def factors(theta):
    t=np.deg2rad(theta)
    psi=k*d*np.sin(t)-xi
    # Формула (5.15), стійка на межах ±90°.
    u=np.abs(np.sin(t))
    single=np.pi/2*np.sqrt(np.maximum(0,1-u)/(1+u))*np.sinc((1-u)/2)
    # sin(pi*(1-u)/2) / cos(t); поправка масштабу sinc.
    single=single/1.0
    x=psi/2
    af=np.abs(np.sinc(N*x/np.pi)/np.sinc(x/np.pi))
    return single,af

def raw(t):
    s,f=factors(t); return s*f

t=np.linspace(-90,90,36001)
center=np.degrees(np.arcsin(xi/(k*d)))
zeros=sorted(np.degrees(np.arcsin(z)) for m in range(-30,31) if m%N!=0 and abs(z:=(xi+2*np.pi*m/N)/(k*d))<1)
bounds=[-90]+zeros+[90]
peaks=[]
for l,r in zip(bounds[:-1],bounds[1:]):
    opt=minimize_scalar(lambda x:-raw(x),bounds=(l,r),method='bounded')
    peaks.append((opt.x,raw(opt.x)))
main=max(peaks,key=lambda p:p[1]); norm=main[1]
H=lambda x:raw(x)/norm
j=next(i for i,(l,r) in enumerate(zip(bounds[:-1],bounds[1:])) if l<main[0]<r)
left=brentq(lambda x:H(x)-.707,bounds[j],main[0]); right=brentq(lambda x:H(x)-.707,main[0],bounds[j+1])
side=[(x,y/norm) for x,y in peaks if x!=main[0]]
print(f'λхв={lg:.8f} м; k={k:.6f}; ξ={xi:.6f}; θ решітки={center:.4f}°')
print(f'Максимум H={main[0]:.4f}°; Fraw={norm:.6f}; межі={left:.4f}, {right:.4f}; ширина={right-left:.4f}°')
print('Нулі H:',zeros); print('Бічні пелюстки H:',side)
print('E=1: перетинів 0.707 немає, ширина в передній напівплощині не визначається.')
fig,ax=plt.subplots(figsize=(10,5))
s,af=factors(t)
ax.plot(t,H(t),label='H (нормована ДС)'); ax.plot(t,np.ones_like(t),label='E'); ax.plot(t,s,':',label='Одиночна щілина'); ax.plot(t,af,'--',alpha=.6,label='Множник решітки')
ax.axhline(.707,color='gray',ls='--'); ax.scatter([left,right],[.707,.707],c='black',zorder=5)
ax.scatter(zeros,np.zeros(len(zeros)),s=12,c='black'); ax.scatter(*zip(*side),s=12,c='tab:red')
ax.set(xlabel='θ, градуси',ylabel='Нормована амплітуда',xlim=(-90,90),ylim=(-.03,1.05),title='ХвЩА — варіант 4'); ax.grid(alpha=.25); ax.legend(loc='lower right',fontsize=8); fig.tight_layout(); fig.savefig(out/'lab5_linear.png',dpi=220)
fig2,ax=plt.subplots(figsize=(8,5),subplot_kw={'projection':'polar'}); ax.plot(np.deg2rad(t),H(t),label='H'); ax.plot(np.deg2rad(t),np.ones_like(t),label='E'); ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_thetamin(-90); ax.set_thetamax(90); ax.set_ylim(0,1); ax.legend(loc='lower right'); ax.set_title('Полярна ДС у передній напівплощині'); fig2.tight_layout(); fig2.savefig(out/'lab5_polar.png',dpi=220)
if __name__=='__main__': plt.show()
