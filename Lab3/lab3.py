import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path

# Варіант 4, формули (3.41), (3.42) методичного посібника
lam, a, b = 0.028, 0.13, 0.13
out = Path(__file__).resolve().parent

def factors(theta):
    t = np.deg2rad(theta)
    u = a / lam * np.sin(t)
    v = b / lam * np.sin(t)
    g = (1 + np.cos(t)) / 2
    # Еквівалентний вираз, що усуває невизначеність при u=±0.5
    ch = np.pi/4 * (np.sinc(u-0.5) + np.sinc(u+0.5))
    return np.abs(np.sinc(v)), np.abs(ch), g

def pattern(theta, plane):
    e, h, g = factors(theta)
    return (e if plane == 'E' else h) * g

results = {}
for plane in ['E', 'H']:
    ratios = np.arange(1, 100) if plane == 'E' else np.arange(1, 100)+0.5
    s = ratios * lam / (b if plane == 'E' else a)
    zeros = np.rad2deg(np.arcsin(s[s <= 1]))
    half = brentq(lambda t: pattern(t, plane)-0.707, 0, zeros[0])
    peaks = []
    bounds = [*zeros, 90.]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        opt = minimize_scalar(lambda t: -pattern(t, plane), bounds=(lo,hi), method='bounded')
        angle = opt.x if pattern(opt.x,plane) >= pattern(hi,plane) else hi
        peaks.append((angle, float(pattern(angle,plane))))
    results[plane] = (half, zeros, peaks)
    print(f'{plane}: ширина = {2*half:.4f}°; нулі = {zeros}')
    for angle, val in peaks:
        print(f'  {angle:.4f}°: {val:.6f}; {20*np.log10(val):.2f} дБ')

theta = np.linspace(0,90,9001)
fig, ax = plt.subplots(figsize=(9,5))
for plane, color in [('E','tab:red'),('H','tab:blue')]:
    half, zeros, peaks = results[plane]
    ax.plot(theta,pattern(theta,plane),color=color,label=plane)
    ax.plot(half,.707,'o',color=color)
    ax.annotate(f'{half:.2f}°',(half,.707),xytext=(8 if plane=='H' else -35,10),textcoords='offset points',color=color)
    ax.vlines(half,0,.707,color=color,linestyle=':')
    ax.scatter(zeros,np.zeros_like(zeros),marker='x',color=color,s=30)
    ax.scatter(*zip(*peaks),color=color,s=18)
ax.axhline(.707,color='gray',ls='--',label='0,707')
ax.set(xlim=(0,90),ylim=(-.025,1.04),xlabel='θ, градуси',ylabel='Нормована ДС',title='Варіант 4: λ = 2,8 см; розкрив 13 × 13 см')
ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/'lab3_linear.png',dpi=240)
fig2, ax2 = plt.subplots(figsize=(8,5),subplot_kw={'projection':'polar'})
t = np.linspace(-90,90,9001)
for plane,color in [('E','tab:red'),('H','tab:blue')]:
    ax2.plot(np.deg2rad(t),pattern(t,plane),color=color,label=plane)
ax2.set_theta_zero_location('N'); ax2.set_theta_direction(-1); ax2.set_thetamin(-90); ax2.set_thetamax(90); ax2.set_ylim(0,1); ax2.legend(loc='lower right'); ax2.set_title('ДС пірамідального рупора'); fig2.tight_layout(); fig2.savefig(out/'lab3_polar.png',dpi=240)
plt.show()
