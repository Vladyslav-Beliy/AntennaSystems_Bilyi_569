import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

variant, f, N = 4, 460, 9
wavelength = 299792458 / (f * 1e6)
d = wavelength / 4
k = 2 * np.pi / wavelength
out = Path(__file__).resolve().parent

def patterns(theta):
    t = np.deg2rad(theta)
    x = k*d*(1-np.cos(t))/2
    H = np.abs(np.sinc(N*x/np.pi)/np.sinc(x/np.pi))
    # Стійкий вираз для множника вібратора, включно з 90°.
    u = np.abs(np.sin(t))
    E1 = np.pi/2 * np.abs(np.cos(t))/(1+u)*np.sinc((1-u)/2)
    return H, H*E1, E1

zeros = [float(np.rad2deg(np.arccos(1-4*m/N))) for m in range(1,N//4+1)]
results = {}
for i, plane in enumerate(('H','E')):
    fun = lambda t: float(patterns(t)[i])
    half = brentq(lambda t: fun(t)-0.707, 0, zeros[0])
    lobes = []
    for a,b in zip(zeros, zeros[1:]+[90.]):
        opt = minimize_scalar(lambda t: -fun(t), bounds=(a,b), method='bounded')
        t = float(opt.x)
        if fun(b) >= fun(t): t = b
        lobes.append((t,fun(t)))
    results[plane] = (half,lobes)
    print(f'{plane}: ширина = {2*half:.2f}°; нулі = {zeros}; пелюстки = {lobes}')
print(f'f={f} МГц; N={N}; λ={wavelength:.6f} м; d={d:.6f} м; k={k:.6f} рад/м')
t = np.linspace(0,90,9001)
H,E,E1 = patterns(t)
fig,ax=plt.subplots(figsize=(9,5))
ax.plot(t,H,label='H',color='#1d4e89'); ax.plot(t,E,label='E',color='#b13c34'); ax.plot(t,E1,':',label='F₁E',color='gray')
ax.axhline(.707,ls='--',color='gray',lw=.8,label='0,707')
for i,(plane,(half,lobes)) in enumerate(results.items()):
    col=['#1d4e89','#b13c34'][i]
    ax.scatter(half,.707,color=col,zorder=5); ax.vlines(half,0,.707,color=col,linestyle=':'); ax.annotate(f'{half:.2f}°',(half,.707),xytext=(0,10 if i==0 else -17),textcoords='offset points',ha='center',color=col)
    for j,(a,v) in enumerate(lobes):
        ax.scatter(a,v,color=col,zorder=5); ax.annotate(f'{a:.2f}°; {v:.3f}',(a,v),xytext=((-8 if j==1 else 0),12 if i==0 else 8),textcoords='offset points',ha='right' if j==1 else 'center',fontsize=8,color=col)
for z in zeros:
    ax.scatter(z,0,color='black',zorder=5); ax.annotate(f'{z:.2f}°',(z,0),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=8)
ax.scatter(90,0,color='#b13c34'); ax.set(xlim=(0,92),ylim=(-.075,1.05),xlabel='θ, градуси',ylabel='Нормована ДС',title='Варіант 4: f = 460 МГц, N = 9'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/'lab2_linear.png',dpi=220)
fig2,ax=plt.subplots(figsize=(7,5),subplot_kw={'projection':'polar'})
t2=np.linspace(-90,90,18001); h,e,_=patterns(t2)
ax.plot(np.deg2rad(t2),h,label='H',color='#1d4e89'); ax.plot(np.deg2rad(t2),e,label='E',color='#b13c34'); ax.set_theta_zero_location('N'); ax.set_theta_direction(-1); ax.set_thetamin(-90); ax.set_thetamax(90); ax.set_ylim(0,1); ax.legend(loc='lower right'); ax.set_title('Полярна ДС у передній напівплощині'); fig2.tight_layout(); fig2.savefig(out/'lab2_polar.png',dpi=220)
if __name__ == '__main__': plt.show()
