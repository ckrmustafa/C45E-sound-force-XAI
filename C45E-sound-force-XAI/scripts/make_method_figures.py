"""Regenerate the method figures (Figures 1-4) for the PeerJ CS submission.

All values are either computed from first principles (kinematics, spindle period)
or transcribed from Table 5 of Mitrovic et al. (2025, Data in Brief 62:112051).
Outputs: PNG (300 dpi, ~3000 px wide) and vector PDF, named "Figure N.*".
"""
import sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#1f1f1e", "#5b5b57", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})

def save(fig, n):
    fig.savefig(f"{OUT}/Figure {n}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/Figure {n}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------- Figure 1: workflow ----------------
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off"); ax.grid(False)
def box(x, y, w, h, title, body, fc="#eef4fc", ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=8.6,
            color=INK2, linespacing=1.35)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))
box(1, 35, 22, 19, "1. Public data",
    "Mendeley Data v2\n(10.17632/y89s8vn8r4.2)\n100 trials: v, ap, f\nFt, Fr, Fa (median, N)\n260 sound features\nRa, Rz (\u00b5m)")
box(27, 35, 22, 19, "2. Pre-processing",
    "Merge on trial ID\nMean of replicate\nRa / Rz readings\nDrop zero-variance\nRAW_* columns")
box(53, 35, 22, 19, "3. Outer evaluation",
    "Repeated k-fold CV\n(k = 10, 5 repeats)\nsame folds for every\nscenario and model")
box(79, 35, 20, 19, "4. Inside each\ntraining fold",
    "\nCorrelation filter\n(|r| > 0.90)\nTop-K sound features\nby |r| with target\nHyper-parameter tuning", fc="#fdf0ea", ec=ORANGE)
box(1, 6, 30, 22, "5. Sensor scenarios",
    "S1  v, ap, f\nS2  S1 + Ft, Fr, Fa\nS3  S1 + K sound features\nS4  S2 + K sound features")
box(35, 6, 30, 22, "6. Six regressors",
    "MLR, SVR (RBF), KNN,\nRandom forest, XGBoost,\nANN (MLP)\nMetrics: RMSE, MAE, R\u00b2, MAPE\npaired comparison across folds")
box(69, 6, 30, 22, "7. Explanation & software",
    "DALEX permutation importance\nShapley (SHAP) attributions\nR-Shiny app: model-based\nresponse surface, exports\n(XLSX, 600 dpi figures)")
arrow(23.8, 44.5, 26.2, 44.5); arrow(49.8, 44.5, 52.2, 44.5); arrow(75.8, 44.5, 78.2, 44.5)
arrow(89, 34.2, 89, 31); ax.annotate("", xy=(16, 28.8), xytext=(89, 31),
    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3, connectionstyle="angle,angleA=180,angleB=90,rad=0"))
arrow(31.8, 17, 34.2, 17); arrow(65.8, 17, 68.2, 17)
save(fig, 1)

# ---------------- Figure 2: kinematic roughness ----------------
f = np.array([0.142, 0.178, 0.214, 0.249, 0.285]); re = 0.8
ra = f**2 / (32 * re) * 1000; rz = f**2 / (8 * re) * 1000
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(f)); w = 0.36
b1 = ax.bar(x - w/2 - 0.01, ra, w, color=BLUE, label=r"$R_{a,\mathrm{theo}} = f^2/(32\,r_\varepsilon)$")
b2 = ax.bar(x + w/2 + 0.01, rz, w, color=ORANGE, hatch="///", edgecolor="white", lw=0,
            label=r"$R_{z,\mathrm{theo}} = f^2/(8\,r_\varepsilon)$")
for bars, vals in ((b1, ra), (b2, rz)):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.2f}", ha="center", va="bottom",
                fontsize=9, color=INK)
ax.set_xticks(x, [f"{v:.3f}" for v in f])
ax.set_xlabel("Feed rate f (mm/rev)"); ax.set_ylabel("Theoretical roughness (µm)")
ax.set_ylim(0, 14.5); ax.legend(loc="upper left")
ax.text(0.99, 0.97, r"nose radius $r_\varepsilon$ = 0.8 mm", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color=INK2)
save(fig, 2)

# ---------------- Figure 3: spindle period vs STFT frame ----------------
v = np.array([160, 189, 219, 248]); D = np.array([56.0, 54.7, 52.6, 48.6])
n = 1000 * v / (math.pi * D); T = 60000 / n; frame = 2048 / 96000 * 1000
fig, ax = plt.subplots(figsize=(8, 4.6))
bars = ax.bar(np.arange(4), T, 0.5, color=BLUE, label="Spindle revolution period")
for b, t, nn in zip(bars, T, n):
    ax.text(b.get_x() + b.get_width()/2, t + 1, f"{t:.1f} ms\n({nn:.0f} rpm)", ha="center",
            va="bottom", fontsize=9, color=INK)
ax.axhline(frame, color=ORANGE, lw=2, ls=(0, (6, 3)), label=f"STFT frame, 2048 samples at 96 kHz ({frame:.2f} ms)")
ax.set_xticks(np.arange(4), [f"{a} m/min\nD = {d:.1f} mm" for a, d in zip(v, D)])
ax.set_xlabel("Cutting speed v and bar diameter D"); ax.set_ylabel("Duration (ms)")
ax.set_ylim(0, 82); ax.legend(loc="upper right")
save(fig, 3)

# ---------------- Figure 4: correlation heatmap (Mitrovic et al., 2025, Table 5) ----------------
labs = ["SCE_mean", "SRO_mean", "SBA_mean", "SFL_mean", "ZCR_mean"]
R = np.array([[1, .984, .913, .903, .939], [.984, 1, .932, .908, .898], [.913, .932, 1, .873, .771],
              [.903, .908, .873, 1, .833], [.939, .898, .771, .833, 1]])
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
fig, ax = plt.subplots(figsize=(7, 5.6)); ax.grid(False)
im = ax.imshow(R, cmap=cmap, vmin=0.75, vmax=1.0)
for i in range(5):
    for j in range(5):
        val = R[i, j]; star = "*" if (i != j and val >= 0.90) else ""
        ax.text(j, i, f"{val:.3f}{star}", ha="center", va="center", fontsize=10,
                color="white" if val >= 0.90 else INK, fontweight="bold" if star else "normal")
ax.set_xticks(range(5), labs, rotation=30, ha="right"); ax.set_yticks(range(5), labs)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Pearson r"); cb.outline.set_visible(False)
save(fig, 4)
print("done")
