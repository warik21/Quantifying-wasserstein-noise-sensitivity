"""
Shift vs Noise experiment for the camera-ready paper.

Demonstrates the practical advantage of W2 over W1 and L2: when comparing a
clean Gaussian blob to (i) a spatially shifted copy and (ii) a noisy copy,
W2 correctly recognizes the shifted copy as more distant for higher noise
levels than W1 or L2.

Produces a 2-panel figure with Δ=3 and Δ=8 pixel shifts on log-log axes,
styled for ICML half-page (single column) inclusion.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.pre_processing import calculate_costs, noise_and_split_image
from utils.calculations import calculate_wasserstein_l2_distances

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
resolution = 32
cost_matrix = calculate_costs((resolution, resolution), metric="euclidean",
                              cyclic=True)
metric_colors = {"L2": "sandybrown", "W1": "#b1182b", "W2": "#2065ab"}

# Paper-ready styling
plt.rcParams.update({
    "font.size": 18, "axes.linewidth": 1.5,
    "axes.labelsize": 20, "axes.titlesize": 20,
    "xtick.labelsize": 16, "ytick.labelsize": 16,
    "xtick.major.width": 1.5, "ytick.major.width": 1.5,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
    "legend.fontsize": 14, "legend.frameon": True, "legend.framealpha": 0.9,
})

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
results_dir = os.path.join(project_root, "results")
os.makedirs(results_dir, exist_ok=True)


def make_blob(n, center_r, center_c, sigma):
    """Gaussian blob on n×n torus, normalized to sum=1."""
    r, c = np.mgrid[0:n, 0:n]
    dr = r - center_r
    dc = c - center_c
    dr = np.where(np.abs(dr) > n / 2, dr - np.sign(dr) * n, dr)
    dc = np.where(np.abs(dc) > n / 2, dc - np.sign(dc) * n, dc)
    img = np.exp(-0.5 * (dr ** 2 + dc ** 2) / sigma ** 2)
    return img / img.sum()


X = make_blob(resolution, 16, 16, 3.0)
sigma_values = np.logspace(np.log10(0.001), np.log10(0.08), 20)
n_trials = 30
deltas = [3, 8]

# ---------------------------------------------------------------------------
# Clean shift distances (constant baselines)
# ---------------------------------------------------------------------------
shift_dists = {}
for delta in deltas:
    Y = make_blob(resolution, 16, 16 + delta, 3.0)
    d = calculate_wasserstein_l2_distances(X, Y, cost_matrix)
    shift_dists[delta] = {
        "W1": d["w1_distance"],
        "W2": d["w2_distance"],
        "L2": d["l2_distance"],
    }
    print(f"Δ={delta}: W1={d['w1_distance']:.4f} W2={d['w2_distance']:.4f} "
          f"L2={d['l2_distance']:.4f}")

# ---------------------------------------------------------------------------
# Noise-induced distances (signed Wasserstein, averaged over trials)
# ---------------------------------------------------------------------------
noise_dists = {m: [] for m in ["W1", "W2", "L2"]}
noise_stds = {m: [] for m in ["W1", "W2", "L2"]}

print("Computing noise distances...")
for sigma in sigma_values:
    trials = {"W1": [], "W2": [], "L2": []}
    for _ in range(n_trials):
        _, pos, neg = noise_and_split_image(X, sigma)
        d = calculate_wasserstein_l2_distances(X + neg, pos, cost_matrix)
        trials["W1"].append(d["w1_distance"])
        trials["W2"].append(d["w2_distance"])
        trials["L2"].append(d["l2_distance"])
    for m in ["W1", "W2", "L2"]:
        noise_dists[m].append(np.mean(trials[m]))
        noise_stds[m].append(np.std(trials[m]))

sigma_arr = np.array(sigma_values)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

for di, delta in enumerate(deltas):
    ax = axes[di]
    for m in ["L2", "W1", "W2"]:
        nd = np.array(noise_dists[m])
        ns = np.array(noise_stds[m])
        ax.plot(sigma_arr, nd, "o-", color=metric_colors[m],
                label=f"{m} noise", linewidth=2.8, markersize=8,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.fill_between(sigma_arr, nd - ns, nd + ns,
                        color=metric_colors[m], alpha=0.12)
        ax.axhline(shift_dists[delta][m], color=metric_colors[m],
                   linestyle="--", linewidth=2.0, alpha=0.65,
                   label=f"{m} shift")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sigma$")
    if di == 0:
        ax.set_ylabel("Distance")
    ax.set_title(rf"Shift $\Delta$ = {delta} pixels")
    ax.legend(ncol=2, loc="lower right", columnspacing=0.8,
              handlelength=1.5, borderpad=0.4, labelspacing=0.3)
    ax.grid(True, alpha=0.25, which="both", linewidth=0.8)

plt.tight_layout()
out = os.path.join(results_dir, "exp3_shift_vs_noise_loglog_3panel.pdf")
plt.savefig(out, format="pdf", dpi=300, bbox_inches="tight")
print(f"Saved: {out}")
