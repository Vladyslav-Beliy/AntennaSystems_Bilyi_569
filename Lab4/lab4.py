from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j1
from scipy.signal import find_peaks
from scipy.optimize import brentq

LAMBDA_CM = 3.5
H_CM = 10.0
L_CM = 23.7
D_MEAN_CM = 2.3
EPS_R = 2.2
MU_R = 1.0
TAN_DELTA = 2e-4
VPH_OVER_C = 0.84
XI = 1.0 / VPH_OVER_C
LEVEL = 1.0 / np.sqrt(2.0)
THETA_DEG = np.linspace(-90.0, 90.0, 36001)
OUT = Path(__file__).resolve().parent


def lambda1(theta_deg):
    """Λ1(x)=2J1(x)/x, x=(πd/λ)sinθ; Λ1(0)=1."""
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    x = np.pi * D_MEAN_CM / LAMBDA_CM * np.sin(theta)
    result = np.ones_like(x)
    mask = np.abs(x) > 1e-12
    result[mask] = 2.0 * j1(x[mask]) / x[mask]
    return result


def travelling_factor(theta_deg):
    """Множник хвилі, що біжить, формула (4.3), стійкий запис через sinc."""
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    u = (L_CM / LAMBDA_CM) * (XI - np.cos(theta))
    u0 = (L_CM / LAMBDA_CM) * (XI - 1.0)
    return np.sinc(u) / np.sinc(u0)


def signed_pattern(theta_deg, plane="H", double=False):
    """Ненормована знакова функція; зберігає нулі множників."""
    theta = np.deg2rad(np.asarray(theta_deg, dtype=float))
    value = travelling_factor(theta_deg) * lambda1(theta_deg)
    if double:
        # Формула (4.18): FC(θ)=cos[(πh/λ)sinθ]
        value = value * np.cos(np.pi * H_CM / LAMBDA_CM * np.sin(theta))
    if plane.upper() == "E":
        # Формули (4.4), (4.17), (4.30)
        value = value * np.cos(theta)
    return value


def pattern(theta_deg, plane="H", double=False):
    return np.abs(signed_pattern(theta_deg, plane, double))


def zero_angles(plane, double):
    """Знаходить нулі добутку чисельно на інтервалі 0..90 градусів."""
    grid = np.linspace(0.0, 90.0, 18001)
    values = signed_pattern(grid, plane, double)
    roots = []
    for i in range(len(grid) - 1):
        if values[i] * values[i + 1] < 0:
            root = brentq(
                lambda z: float(signed_pattern(np.array([z]), plane, double)[0]),
                grid[i], grid[i + 1]
            )
            if not roots or abs(root - roots[-1]) > 1e-3:
                roots.append(root)
    return roots


def metrics(plane, double):
    raw = pattern(THETA_DEG, plane, double)
    maximum = float(np.max(raw))
    norm = raw / maximum

    # Ширина центральної пелюстки на рівні 0,707: перетини по обидва боки θ=0.
    zero_index = int(np.argmin(np.abs(THETA_DEG)))
    below_left = np.where(norm[:zero_index] < LEVEL)[0]
    below_right = np.where(norm[zero_index + 1:] < LEVEL)[0]
    if len(below_left) == 0 or len(below_right) == 0:
        left_cross = right_cross = float("nan")
    else:
        il = int(below_left[-1])
        ir = zero_index + 1 + int(below_right[0])
        left_cross = brentq(
            lambda z: float(pattern(np.array([z]), plane, double)[0] / maximum - LEVEL),
            THETA_DEG[il], THETA_DEG[il + 1]
        )
        right_cross = brentq(
            lambda z: float(pattern(np.array([z]), plane, double)[0] / maximum - LEVEL),
            THETA_DEG[ir - 1], THETA_DEG[ir]
        )
    width = right_cross - left_cross

    positive = THETA_DEG >= 0
    pos_theta = THETA_DEG[positive]
    pos_norm = norm[positive]
    peak_indices, _ = find_peaks(pos_norm, prominence=1e-5)
    side_peaks = []
    for idx in peak_indices:
        angle = float(pos_theta[idx])
        level = float(pos_norm[idx])
        # Власний максимум основної пелюстки не включаємо до бічних.
        if level < 0.999:
            side_peaks.append((angle, level))
    roots = zero_angles(plane, double)
    return {
        "norm": norm,
        "maximum": maximum,
        "max_angle": float(THETA_DEG[int(np.argmax(raw))]),
        "left_0_707": float(left_cross),
        "right_0_707": float(right_cross),
        "hpbw": float(width),
        "zeros_positive": roots,
        "side_peaks_positive": side_peaks,
    }


def draw_pattern(double, polar=False):
    if polar:
        fig, ax = plt.subplots(figsize=(8.2, 7.0), subplot_kw={"projection": "polar"})
    else:
        fig, ax = plt.subplots(figsize=(10.5, 5.8))

    colors = {"H": "#1764ab", "E": "#d1493f"}
    for plane in ("H", "E"):
        result = metrics(plane, double)
        if polar:
            x = np.deg2rad(THETA_DEG)
            ax.plot(x, result["norm"], color=colors[plane], lw=2,
                    label=f"Площина {plane}; Δθ0,707={result['hpbw']:.2f}°")
            for angle, level in result["side_peaks_positive"][:2]:
                ax.plot(np.deg2rad([angle, -angle]), [level, level], "o",
                        color=colors[plane], ms=4)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_thetamin(-90)
            ax.set_thetamax(90)
            ax.set_ylim(0, 1.05)
        else:
            ax.plot(THETA_DEG, result["norm"], color=colors[plane], lw=2,
                    label=f"Площина {plane}; Δθ0,707={result['hpbw']:.2f}°")
            ax.axvline(result["left_0_707"], color=colors[plane], ls=":", alpha=.7)
            ax.axvline(result["right_0_707"], color=colors[plane], ls=":", alpha=.7)
            for angle, level in result["side_peaks_positive"][:2]:
                ax.plot([angle, -angle], [level, level], "o", color=colors[plane], ms=4)
                ax.annotate(f"{angle:.1f}°; {level:.3f}", (angle, level),
                            xytext=(5, 7), textcoords="offset points", fontsize=8,
                            color=colors[plane])
            for angle in result["zeros_positive"][:4]:
                ax.axvline(angle, color=colors[plane], ls="--", alpha=.18)
                ax.axvline(-angle, color=colors[plane], ls="--", alpha=.18)

        print(("Два стрижні" if double else "Один стрижень"), f"площина {plane}")
        print(f"  Максимум: θ={result['max_angle']:.3f}°; ширина на рівні 0,707: {result['hpbw']:.3f}°")
        print("  Нулі, θ>0:", [round(v, 3) for v in result["zeros_positive"][:8]])
        print("  Перші бічні максимуми, θ>0:",
              [(round(a, 3), round(v, 4)) for a, v in result["side_peaks_positive"][:5]])

    if not polar:
        ax.axhline(LEVEL, color="black", ls="--", lw=1, label="Рівень 0,707")
        ax.set(xlim=(-90, 90), ylim=(0, 1.08), xlabel="θ, градуси",
               ylabel="Нормована амплітуда")
        ax.grid(True, alpha=.3)
    ax.set_title("Двострижнева ДСА" if double else "Однострижнева ДСА")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    filename = ("double" if double else "single") + ("_polar.png" if polar else "_linear.png")
    fig.savefig(OUT / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_results_csv():
    with open(OUT / "lab4_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Кількість стрижнів", "Площина", "Кут максимуму, град", "Ширина 0,707, град",
                         "Перші нулі, град", "Перші два бічні максимуми (кут; рівень)"])
        for double in (False, True):
            for plane in ("H", "E"):
                r = metrics(plane, double)
                writer.writerow([
                    "2" if double else "1", plane, f"{r['max_angle']:.3f}", f"{r['hpbw']:.3f}",
                    ", ".join(f"{x:.3f}" for x in r["zeros_positive"][:6]),
                    "; ".join(f"{a:.3f}; {v:.4f}" for a, v in r["side_peaks_positive"][:2])
                ])


def main():
    print("Лабораторна робота №4 — варіант 4")
    print(f"λ={LAMBDA_CM:.2f} см; h={H_CM:.2f} см; l={L_CM:.2f} см; dсер={D_MEAN_CM:.2f} см")
    print(f"dсер/(2λ)={D_MEAN_CM/(2*LAMBDA_CM):.4f}; Vф/c≈{VPH_OVER_C:.2f}; ξ≈{XI:.4f}")
    print(f"k=2π/λ={2*np.pi/(LAMBDA_CM/100):.3f} рад/м; l/λ={L_CM/LAMBDA_CM:.4f}; h/λ={H_CM/LAMBDA_CM:.4f}")
    draw_pattern(False, False)
    draw_pattern(False, True)
    draw_pattern(True, False)
    draw_pattern(True, True)
    save_results_csv()
    print(f"\nГрафіки та таблиця збережені в: {OUT}")


if __name__ == "__main__":
    main()
