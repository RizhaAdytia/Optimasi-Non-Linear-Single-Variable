import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

COLORS = {
    'curve': '#1a5276',
    'critical': '#e74c3c',
    'max': '#27ae60',
    'min': '#e67e22',
    'fill': '#aed6f1',
    'tangent': '#8e44ad',
}

# ─── PROBLEM 1 ───────────────────────────────────────────────────────────────
# f(x) = -x² + 4x + 5  →  MAX
def f1(x): return -x**2 + 4*x + 5
def df1(x): return -2*x + 4
def ddf1(x): return -2

x1_star = 2.0
f1_star = f1(x1_star)
print("=" * 60)
print("SOAL 1: f(x) = -x² + 4x + 5")
print(f"  f'(x)  = -2x + 4 = 0  →  x* = {x1_star}")
print(f"  f''(x) = {ddf1(x1_star)} < 0  →  MAKSIMUM")
print(f"  f({x1_star}) = {f1_star}  →  Max point = ({x1_star}, {f1_star})")

# ─── PROBLEM 2 ───────────────────────────────────────────────────────────────
# f(x) = x³ - 6x² + 9x + 1  →  LOCAL MAX & MIN
def f2(x): return x**3 - 6*x**2 + 9*x + 1
def df2(x): return 3*x**2 - 12*x + 9
def ddf2(x): return 6*x - 12

x2a, x2b = 1.0, 3.0
print("\n" + "=" * 60)
print("SOAL 2: f(x) = x³ - 6x² + 9x + 1")
print(f"  f'(x)  = 3x² - 12x + 9 = 3(x-1)(x-3) = 0")
print(f"  x* = {x2a} (Max Lokal): f({x2a}) = {f2(x2a)}, f''({x2a}) = {ddf2(x2a)} < 0")
print(f"  x* = {x2b} (Min Lokal): f({x2b}) = {f2(x2b)}, f''({x2b}) = {ddf2(x2b)} > 0")

# ─── PROBLEM 3 ───────────────────────────────────────────────────────────────
# f(x) = x⁴ - 8x² + 3
def f3(x): return x**4 - 8*x**2 + 3
def df3(x): return 4*x**3 - 16*x
def ddf3(x): return 12*x**2 - 16

x3_crits = [0.0, 2.0, -2.0]
print("\n" + "=" * 60)
print("SOAL 3: f(x) = x⁴ - 8x² + 3")
print(f"  f'(x)  = 4x³ - 16x = 4x(x-2)(x+2) = 0  →  x = 0, ±2")
for xc in x3_crits:
    kind = "Maks Lokal" if ddf3(xc) < 0 else "Min Lokal"
    print(f"  x* = {xc:+.1f}: f({xc:+.1f}) = {f3(xc):+.1f}, f'' = {ddf3(xc):+.1f}  →  {kind}")

# ─── PROBLEM 4 ───────────────────────────────────────────────────────────────
# f(x) = x · e^(-x)
def f4(x): return x * np.exp(-x)
def df4(x): return np.exp(-x) * (1 - x)
def ddf4(x): return np.exp(-x) * (x - 2)

x4_star = 1.0
print("\n" + "=" * 60)
print("SOAL 4: f(x) = x · e^(-x)")
print(f"  f'(x)  = e^(-x)(1-x) = 0  →  x* = {x4_star}")
print(f"  f''({x4_star}) = e^(-1)(1-2) = {ddf4(x4_star):.4f} < 0  →  MAKSIMUM")
print(f"  f({x4_star}) = 1/e ≈ {f4(x4_star):.6f}")

# ─── PROBLEM 5 ───────────────────────────────────────────────────────────────
# f(x) = x·ln(x) - x  →  MIN for x > 0
def f5(x): return x * np.log(x) - x
def df5(x): return np.log(x)
def ddf5(x): return 1.0 / x

x5_star = 1.0
print("\n" + "=" * 60)
print("SOAL 5: f(x) = x·ln(x) - x  (x > 0)")
print(f"  f'(x)  = ln(x) = 0  →  x* = {x5_star}")
print(f"  f''({x5_star}) = 1/{x5_star} = {ddf5(x5_star):.1f} > 0  →  MINIMUM")
print(f"  f({x5_star}) = 1·ln(1) - 1 = {f5(x5_star):.4f}")

# ─── WORD PROBLEM ─────────────────────────────────────────────────────────────
# Open-top cylindrical can, Volume = 500π cm³ → minimize surface area
# V = πr²h = 500π  →  h = 500/r²
# A = πr² (base) + 2πrh (lateral) = πr² + 1000π/r
def A_can(r): return np.pi * r**2 + 1000 * np.pi / r
def dA_can(r): return 2 * np.pi * r - 1000 * np.pi / r**2
def ddA_can(r): return 2 * np.pi + 2000 * np.pi / r**3

r_star = (500)**(1/3)  # ~7.937
h_star = 500 / r_star**2
A_star = A_can(r_star)

print("\n" + "=" * 60)
print("SOAL CERITA: Kaleng silindris terbuka, V = 500π cm³ → Min Luas Permukaan")
print(f"  A(r) = πr² + 1000π/r")
print(f"  A'(r) = 2πr - 1000π/r² = 0  →  r³ = 500  →  r* = ∛500 = {r_star:.4f} cm")
print(f"  A''(r*) = 2π + 2000π/r³ = {ddA_can(r_star):.4f} > 0  →  MINIMUM")
print(f"  h* = 500/r*² = {h_star:.4f} cm")
print(f"  A* = π·r*² + 1000π/r* = {A_star:.4f} cm²")

# ─── SCIPY VALIDATION ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("VALIDASI SciPy:")
res1 = minimize_scalar(lambda x: -f1(x), bounds=(-5, 10), method='bounded')
print(f"  P1 - Max x* = {res1.x:.4f}, f* = {-res1.fun:.4f}")
res2a = minimize_scalar(lambda x: -f2(x), bounds=(-1, 2.5), method='bounded')
res2b = minimize_scalar(f2, bounds=(2, 5), method='bounded')
print(f"  P2 - Max Lokal x* = {res2a.x:.4f}, f* = {-res2a.fun:.4f}")
print(f"  P2 - Min Lokal x* = {res2b.x:.4f}, f* = {res2b.fun:.4f}")
res3a = minimize_scalar(f3, bounds=(1, 3), method='bounded')
res3b = minimize_scalar(f3, bounds=(-3, -1), method='bounded')
print(f"  P3 - Min Lokal x* = {res3a.x:.4f}, f* = {res3a.fun:.4f}")
print(f"  P3 - Min Lokal x* = {res3b.x:.4f}, f* = {res3b.fun:.4f}")
res4 = minimize_scalar(lambda x: -f4(x), bounds=(0, 5), method='bounded')
print(f"  P4 - Max x* = {res4.x:.4f}, f* = {-res4.fun:.6f}")
res5 = minimize_scalar(f5, bounds=(0.01, 5), method='bounded')
print(f"  P5 - Min x* = {res5.x:.4f}, f* = {res5.fun:.4f}")
res_can = minimize_scalar(A_can, bounds=(0.5, 20), method='bounded')
print(f"  SC - Min r* = {res_can.x:.4f} cm, A* = {res_can.fun:.4f} cm²")

# ─── PLOTTING ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#f8f9fa')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

def annotate_point(ax, x, y, label, color, offset=(10, 15)):
    ax.plot(x, y, 'o', color=color, markersize=9, zorder=5)
    ax.annotate(label, xy=(x, y), xytext=offset,
                textcoords='offset points', fontsize=9,
                color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2))

# --- Plot 1 ---
ax1 = fig.add_subplot(gs[0, 0])
xp = np.linspace(-3, 7, 400)
ax1.plot(xp, f1(xp), color=COLORS['curve'], lw=2.5)
ax1.fill_between(xp, f1(xp), alpha=0.12, color=COLORS['fill'])
ax1.axhline(0, color='gray', lw=0.8); ax1.axvline(0, color='gray', lw=0.8)
annotate_point(ax1, x1_star, f1_star, f"MAX\n({x1_star:.0f}, {f1_star:.0f})", COLORS['max'])
ax1.set_title("Soal 1: f(x) = −x² + 4x + 5")
ax1.set_xlabel("x"); ax1.set_ylabel("f(x)")
ax1.set_facecolor('#fdfefe')

# --- Plot 2 ---
ax2 = fig.add_subplot(gs[0, 1])
xp = np.linspace(-0.5, 5, 400)
ax2.plot(xp, f2(xp), color=COLORS['curve'], lw=2.5)
ax2.fill_between(xp, f2(xp), alpha=0.12, color=COLORS['fill'])
ax2.axhline(0, color='gray', lw=0.8); ax2.axvline(0, color='gray', lw=0.8)
annotate_point(ax2, x2a, f2(x2a), f"Max Lokal\n({x2a:.0f}, {f2(x2a):.0f})", COLORS['max'], (15, -25))
annotate_point(ax2, x2b, f2(x2b), f"Min Lokal\n({x2b:.0f}, {f2(x2b):.0f})", COLORS['min'], (10, 20))
ax2.set_title("Soal 2: f(x) = x³ − 6x² + 9x + 1")
ax2.set_xlabel("x"); ax2.set_ylabel("f(x)")
ax2.set_facecolor('#fdfefe')

# --- Plot 3 ---
ax3 = fig.add_subplot(gs[0, 2])
xp = np.linspace(-3, 3, 400)
ax3.plot(xp, f3(xp), color=COLORS['curve'], lw=2.5)
ax3.fill_between(xp, f3(xp), alpha=0.12, color=COLORS['fill'])
ax3.axhline(0, color='gray', lw=0.8); ax3.axvline(0, color='gray', lw=0.8)
annotate_point(ax3, 0, f3(0), f"Max Lokal\n(0, {f3(0):.0f})", COLORS['max'], (12, -25))
annotate_point(ax3, 2, f3(2), f"Min Lokal\n(2, {f3(2):.0f})", COLORS['min'], (10, 15))
annotate_point(ax3, -2, f3(-2), f"Min Lokal\n(−2, {f3(-2):.0f})", COLORS['min'], (-80, 15))
ax3.set_title("Soal 3: f(x) = x⁴ − 8x² + 3")
ax3.set_xlabel("x"); ax3.set_ylabel("f(x)")
ax3.set_facecolor('#fdfefe')

# --- Plot 4 ---
ax4 = fig.add_subplot(gs[1, 0])
xp = np.linspace(-0.5, 6, 400)
ax4.plot(xp, f4(xp), color=COLORS['curve'], lw=2.5)
ax4.fill_between(xp, f4(xp), 0, alpha=0.12, color=COLORS['fill'])
ax4.axhline(0, color='gray', lw=0.8); ax4.axvline(0, color='gray', lw=0.8)
annotate_point(ax4, x4_star, f4(x4_star), f"MAX\n(1, 1/e≈{f4(1):.3f})", COLORS['max'], (10, -30))
ax4.set_title("Soal 4: f(x) = x · e⁻ˣ")
ax4.set_xlabel("x"); ax4.set_ylabel("f(x)")
ax4.set_facecolor('#fdfefe')

# --- Plot 5 ---
ax5 = fig.add_subplot(gs[1, 1])
xp = np.linspace(0.05, 4, 400)
ax5.plot(xp, f5(xp), color=COLORS['curve'], lw=2.5)
ax5.fill_between(xp, f5(xp), alpha=0.12, color=COLORS['fill'])
ax5.axhline(0, color='gray', lw=0.8); ax5.axvline(0, color='gray', lw=0.8)
annotate_point(ax5, x5_star, f5(x5_star), f"MIN\n(1, −1)", COLORS['min'], (12, 20))
ax5.set_title("Soal 5: f(x) = x·ln(x) − x")
ax5.set_xlabel("x"); ax5.set_ylabel("f(x)")
ax5.set_facecolor('#fdfefe')

# --- Plot Word Problem (Can) ---
ax6 = fig.add_subplot(gs[1, 2])
r_vals = np.linspace(0.5, 20, 400)
ax6.plot(r_vals, A_can(r_vals), color=COLORS['curve'], lw=2.5)
ax6.axhline(A_star, color=COLORS['min'], lw=1.2, ls='--', alpha=0.7)
ax6.axvline(r_star, color=COLORS['min'], lw=1.2, ls='--', alpha=0.7)
annotate_point(ax6, r_star, A_star, f"MIN\nr*={r_star:.2f}cm\nA*={A_star:.1f}cm²", COLORS['min'], (15, 30))
ax6.set_title("Soal Cerita: Luas Permukaan Kaleng\nA(r) = πr² + 1000π/r")
ax6.set_xlabel("r (cm)"); ax6.set_ylabel("A (cm²)")
ax6.set_ylim(0, 3000)
ax6.set_facecolor('#fdfefe')

fig.suptitle("Optimasi Non-Linear Satu Variabel — Solusi & Grafik",
             fontsize=15, fontweight='bold', y=0.98, color='#1a252f')

plt.savefig('/home/claude/optimization_plots.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("\nPlot tersimpan: optimization_plots.png")
plt.close()
