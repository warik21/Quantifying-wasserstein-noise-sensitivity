"""
Eigenvalue / MDS analysis of W1 vs W2 distance matrices.

Produces three panels:
  1. Scatter plot of W2 vs W1 (clean distances) — visual proof that W2 >= W1
  2. Classical MDS eigenvalue spectra — how much structure each metric captures
  3. Side-by-side 2D MDS embeddings — latent geometry comparison
"""

import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size': 14})

# ---------------------------------------------------------------------------
# Paths (relative to this script, matching fig56 conventions)
# ---------------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
results_dir = os.path.join(project_root, 'results', 'rotation experiment')

results_path = os.path.join(results_dir,
                            'distances_between_images_turning_and_moving_noise_02.npy')

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
results = np.load(results_path)       # shape (n, n, 3) — L2, W1, W2
n_images = results.shape[0]

D_L2 = results[:, :, 0]
D_W1 = results[:, :, 1]
D_W2 = results[:, :, 2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def classical_mds_eigen(D):
    """Return eigenvalues & eigenvectors from classical (metric) MDS.

    Given a distance matrix D, computes the doubly-centred Gram matrix
        B = -1/2  H  D^2  H       (H = I - 11^T/n)
    and returns its sorted eigenvalues (descending) and eigenvectors.
    """
    n = D.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ (D ** 2) @ H
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    # eigh returns ascending order — reverse to descending
    idx = np.argsort(eigenvalues)[::-1]
    return eigenvalues[idx], eigenvectors[:, idx]


def mds_embed_2d(D):
    """Return 2-D MDS embedding from a distance matrix."""
    evals, evecs = classical_mds_eigen(D)
    # Use the two largest positive eigenvalues
    coords = evecs[:, :2] * np.sqrt(np.maximum(evals[:2], 0))
    return coords


# ---------------------------------------------------------------------------
# Figure: 3 panels
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# ---- Panel 1: Scatter W2 vs W1 -----------------------------------------
ax = axes[0]

# Extract upper-triangular pairs (exclude diagonal = 0)
iu = np.triu_indices(n_images, k=1)
w1_pairs = D_W1[iu]
w2_pairs = D_W2[iu]

ax.scatter(w1_pairs, w2_pairs, s=30, alpha=0.7, color='#4C72B0', edgecolors='white',
           linewidths=0.3, zorder=3)

# y=x reference line
lims = [0, max(w1_pairs.max(), w2_pairs.max()) * 1.05]
ax.plot(lims, lims, '--', color='#333333', linewidth=1.2, label='$W_2 = W_1$', zorder=2)

# Shade the W2 >= W1 region
ax.fill_between(lims, lims, lims[1], alpha=0.06, color='#4C72B0', zorder=1)

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel('$W_1$ distance', fontsize=16)
ax.set_ylabel('$W_2$ distance', fontsize=16)
ax.set_title('$W_2 \\geq W_1$ (pairwise)', fontsize=18)
ax.legend(fontsize=13, loc='lower right')
ax.set_aspect('equal')

# ---- Panel 2: Eigenvalue spectra ----------------------------------------
ax = axes[1]

evals_W1, _ = classical_mds_eigen(D_W1)
evals_W2, _ = classical_mds_eigen(D_W2)

# Only show positive eigenvalues (the meaningful dimensions)
n_show = min(15, n_images)
indices = np.arange(1, n_show + 1)

ax.bar(indices - 0.18, evals_W1[:n_show], width=0.35, color='#4C72B0',
       label='$W_1$', alpha=0.85, zorder=3)
ax.bar(indices + 0.18, evals_W2[:n_show], width=0.35, color='#DD8452',
       label='$W_2$', alpha=0.85, zorder=3)

ax.axhline(0, color='#888888', linewidth=0.8, zorder=1)
ax.set_xlabel('Eigenvalue index', fontsize=16)
ax.set_ylabel('Eigenvalue', fontsize=16)
ax.set_title('MDS eigenvalue spectra', fontsize=18)
ax.legend(fontsize=13)
ax.set_xticks(indices)

# ---- Panel 3: 2-D MDS embeddings ----------------------------------------
ax = axes[2]

coords_W1 = mds_embed_2d(D_W1)
coords_W2 = mds_embed_2d(D_W2)

# Colour by image index (proxy for rotation angle)
cmap = plt.cm.viridis
colors = cmap(np.linspace(0, 1, n_images))

# Plot W1 embedding
for i in range(n_images):
    ax.scatter(coords_W1[i, 0], coords_W1[i, 1],
               marker='o', s=60, color=colors[i], edgecolors='white',
               linewidths=0.5, zorder=3)

# Plot W2 embedding (triangles)
for i in range(n_images):
    ax.scatter(coords_W2[i, 0], coords_W2[i, 1],
               marker='^', s=60, color=colors[i], edgecolors='white',
               linewidths=0.5, zorder=3)

# Connect corresponding points
for i in range(n_images):
    ax.plot([coords_W1[i, 0], coords_W2[i, 0]],
            [coords_W1[i, 1], coords_W2[i, 1]],
            '-', color=colors[i], alpha=0.35, linewidth=0.8, zorder=2)

# Custom legend
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
           markersize=8, label='$W_1$ embedding'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='gray',
           markersize=8, label='$W_2$ embedding'),
]
ax.legend(handles=legend_elements, fontsize=12, loc='best')
ax.set_xlabel('MDS dim 1', fontsize=16)
ax.set_ylabel('MDS dim 2', fontsize=16)
ax.set_title('2-D MDS embeddings', fontsize=18)
ax.set_aspect('equal')

# Add a colorbar to show rotation angle mapping
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n_images - 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Image index (rotation)', fontsize=13)

# ---------------------------------------------------------------------------
# Save & show
# ---------------------------------------------------------------------------
plt.tight_layout()

out_path = os.path.join(results_dir, 'W1_vs_W2_eigenvalue_analysis.pdf')
plt.savefig(out_path, format='pdf', dpi=300, bbox_inches='tight')
print(f"Saved to {out_path}")
plt.show()
