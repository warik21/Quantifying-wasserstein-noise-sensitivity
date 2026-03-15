import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib import gridspec

from utils.pre_processing import calculate_costs, downscale_grayscale_images, noise_image
from utils.calculations import measure_noise_effects_on_image_pair, run_image_pair_experiment

images_path = "results/rotation experiment/extracted_images_normalized"
results_dir = 'results_gradual_change_images'
resolution = 32
num_exp = 50
n_parallel = 20
force_eval = False
full_path = os.path.join(os.getcwd(), images_path)

images = os.listdir(full_path)
images = [img for img in images if img.endswith('.png')]
images.sort()
images = [np.array(Image.open(os.path.join(full_path, img)).convert('L')) for img in images]
images_curr = downscale_grayscale_images(images, resolution)
images_curr = images_curr[::2]

for i, image in enumerate(images_curr):
    image = np.pad(image, ((16, 16), (16, 16)), mode='constant', constant_values=0)
    image_cropped = image[i + 6:i + 38, i + 6:i + 38]
    images_curr[i] = image_cropped / image_cropped.sum()

# Show all the images in a 4x5 grid
fig, axs = plt.subplots(4, 5, figsize=(10, 8))
for i, ax in enumerate(axs.flat):
    if i < len(images_curr):
        ax.imshow(images_curr[i], cmap='gray')
        ax.set_title(f'Image {i}')
    ax.axis('off')
plt.tight_layout()

metrics = ['L2', 'W1', 'W2']
cost_matrix = calculate_costs((resolution, resolution), metric='euclidean', cyclic=True)

noisy_images = []
noise_param = 0.01

if force_eval:
    results = np.zeros((len(images_curr), len(images_curr), len(metrics)))
    results_noisy = np.zeros((len(images_curr), len(images_curr), len(metrics)))

    for i, image in enumerate(images_curr):
        noised_image = noise_image(image, noise_param=noise_param)
        noisy_images.append(noised_image)
        for j, image2 in enumerate(images_curr):
            if i < j:
                continue
            results_df = run_image_pair_experiment(image, image2,
                                                   cost_matrix=cost_matrix,
                                                   noise_std_values=[noise_param],
                                                   num_exp=num_exp,
                                                   n_parallel=n_parallel)

            if np.array_equal(image, image2) and i != j:
                print("Same image, though different instances:", i, j)
            results_noisy[i, j, 0] = results_df['noisy_vs_noisy_L2'].values[0]
            results_noisy[j, i, 0] = results_noisy[i, j, 0]
            results_noisy[i, j, 1] = results_df['noisy_vs_noisy_W1'].values[0]
            results_noisy[j, i, 1] = results_noisy[i, j, 1]  # Symmetric
            results_noisy[i, j, 2] = results_df['noisy_vs_noisy_W2'].values[0]
            results_noisy[j, i, 2] = results_noisy[i, j, 2]

            results[i, j, 0] = results_df['original_L2'].values[0]
            results[j, i, 0] = results[i, j, 0]
            results[i, j, 1] = results_df['original_W1'].values[0]
            results[j, i, 1] = results[i, j, 1]  # Symmetric
            results[i, j, 2] = results_df['original_W2'].values[0]
            results[j, i, 2] = results[i, j, 2]

    # Save the results
    np.save(os.path.join('results/rotation experiment', 'distances_between_images_turning_and_moving_noise_01.npy'),
            results)
    np.save(
        os.path.join('results/rotation experiment', 'distances_between_noisy_images_turning_and_moving_noise_01.npy'),
        results_noisy)

else:
    results = np.load(os.path.join('results/rotation experiment', 'distances_between_images_turning_and_moving_noise_01.npy'))
    results_noisy = np.load(
        os.path.join('results/rotation experiment', 'distances_between_noisy_images_turning_and_moving_noise_01.npy'))


pair_wspaces = [0.1, 0.1, 0.1]

fig = plt.figure(figsize=(15, 8))
outer = gridspec.GridSpec(1, 3, figure=fig, wspace=0.25)

axs = []
titles = ['L2', 'W1', 'W2']
for i, (title, w) in enumerate(zip(titles, pair_wspaces)):
    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[i], wspace=w
    )
    ax_noiseless = fig.add_subplot(inner[0])
    ax_noisy = fig.add_subplot(inner[1])
    axs.extend([ax_noiseless, ax_noisy])

for k, t in enumerate(titles):
    axs[2*k].imshow(results[:, :, k], cmap='RdBu_r', interpolation='nearest')
    axs[2*k+1].imshow(results_noisy[:, :, k], cmap='RdBu_r', interpolation='nearest')
    axs[2*k].set_title(f'{t} noiseless', fontsize=12, pad=15)
    axs[2*k+1].set_title(f'{t} noisy', fontsize=12, pad=15)

for ax in axs:
    ax.axis('off')
plt.tight_layout()

if not os.path.exists('results/rotation experiment'):
    os.makedirs('results/rotation experiment')
file_name = os.path.join('results/rotation experiment',
                         'original_distances_vs_noisy_distances_between_images_turning_and_moving_noise_05_PuOr_r_5exp.pdf')
plt.savefig(file_name, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()

# --- Noise sensitivity ratio heatmap ---
sensitivity = np.zeros_like(results)
for k in range(len(metrics)):
    with np.errstate(divide='ignore', invalid='ignore'):
        sensitivity[:, :, k] = (results_noisy[:, :, k] - results[:, :, k]) / results[:, :, k]
    # Set diagonal (self-distances = 0) to NaN to avoid division by zero artifacts
    np.fill_diagonal(sensitivity[:, :, k], np.nan)

vmin = np.nanmin(sensitivity)
vmax = np.nanmax(sensitivity)

fig_sens, axs_sens = plt.subplots(1, 3, figsize=(15, 4))
for k, t in enumerate(metrics):
    im = axs_sens[k].imshow(sensitivity[:, :, k], cmap='RdBu_r', interpolation='nearest',
                             vmin=vmin, vmax=vmax)
    axs_sens[k].set_title(f'{t} noise sensitivity ratio', fontsize=12)
    axs_sens[k].axis('off')

fig_sens.colorbar(im, ax=axs_sens.tolist(), shrink=0.8, label='(noisy - noiseless) / noiseless')
plt.tight_layout()
sens_file = os.path.join('results/rotation experiment', 'noise_sensitivity_ratio_heatmap.pdf')
plt.savefig(sens_file, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()

# --- Eigenvalue analysis (all noise levels) ---
noise_levels = ['01', '02', '05']
noise_labels = ['σ = 0.01', 'σ = 0.02', 'σ = 0.05']
metric_colors = {'L2': 'sandybrown', 'W1': '#b1182b', 'W2': '#2065ab'}

# Store eigenvalues for each decomposition
noiseless_eigs = {}
noisy_eigs = {}
diff_eigs = {}   # eigenvalues of (D_noisy - D_clean)
ratio_eigs = {}  # noisy_eig / noiseless_eig per index (relative change)
eigen_records = []

for ni, (nlevel, nlabel) in enumerate(zip(noise_levels, noise_labels)):
    res = np.load(os.path.join('results/rotation experiment',
                               f'distances_between_images_turning_and_moving_noise_{nlevel}.npy'))
    res_noisy = np.load(os.path.join('results/rotation experiment',
                                     f'distances_between_noisy_images_turning_and_moving_noise_{nlevel}.npy'))
    for k, t in enumerate(metrics):
        eigs_clean = np.sort(np.linalg.eigvalsh(res[:, :, k]))[::-1]
        eigs_noisy = np.sort(np.linalg.eigvalsh(res_noisy[:, :, k]))[::-1]
        eigs_diff = np.sort(np.linalg.eigvalsh(res_noisy[:, :, k] - res[:, :, k]))[::-1]
        noiseless_eigs[(nlabel, t)] = eigs_clean
        noisy_eigs[(nlabel, t)] = eigs_noisy
        diff_eigs[(nlabel, t)] = eigs_diff

        # Relative change per eigenvalue: (noisy - noiseless) / |noiseless|
        # Only for eigenvalues where noiseless is non-negligible
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_change = (eigs_noisy - eigs_clean) / np.abs(eigs_clean)
        # Mask near-zero noiseless eigenvalues
        rel_change[np.abs(eigs_clean) < 1e-10] = np.nan
        ratio_eigs[(nlabel, t)] = rel_change

        eigen_records.append({
            'Noise Level': nlabel,
            'Metric': t,
            'Max relative eigenvalue change': np.nanmax(np.abs(rel_change)),
            'Mean relative eigenvalue change': np.nanmean(np.abs(rel_change)),
        })

eigen_df = pd.DataFrame(eigen_records)
print("\nEigenvalue analysis — relative change per eigenvalue:")
print(eigen_df.to_string(index=False))
eigen_csv = os.path.join('results/rotation experiment', 'difference_eigenvalue_analysis.csv')
eigen_df.to_csv(eigen_csv, index=False)

# --- Helper to plot a 1x3 eigenvalue spectrum figure ---
def plot_eigenvalue_spectra(eig_dict, title_prefix, filename, ylabel='Eigenvalue'):
    fig_eig, axs_eig = plt.subplots(1, len(noise_levels), figsize=(15, 4), sharey=True)
    for ni, nlabel in enumerate(noise_labels):
        ax = axs_eig[ni]
        for t in metrics:
            eigs = eig_dict[(nlabel, t)]
            ax.plot(range(1, len(eigs) + 1), eigs, 'o-', color=metric_colors[t],
                    label=t, markersize=4, linewidth=1.5)
        ax.set_title(f'{title_prefix} ({nlabel})', fontsize=13)
        ax.set_xlabel('Eigenvalue index')
        ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
        if ni == 0:
            ax.set_ylabel(ylabel)
        ax.legend()
    plt.tight_layout()
    out_path = os.path.join('results/rotation experiment', filename)
    plt.savefig(out_path, format='pdf', dpi=1200, bbox_inches='tight')
    plt.show()
    print(f'Saved: {out_path}')

plot_eigenvalue_spectra(noiseless_eigs, 'Noiseless distances', 'eigenvalue_spectra_noiseless.pdf')
plot_eigenvalue_spectra(noisy_eigs, 'Noisy distances', 'eigenvalue_spectra_noisy.pdf')
plot_eigenvalue_spectra(diff_eigs, r'$D_{noisy} - D_{clean}$',
                        'eigenvalue_spectra_difference.pdf',
                        ylabel='Eigenvalue')
plot_eigenvalue_spectra(ratio_eigs, 'Relative eigenvalue change',
                        'eigenvalue_spectra_relative_change.pdf',
                        ylabel='(noisy − noiseless) / |noiseless|')

# --- Overlay: clean vs noisy eigenvalue spectra per metric ---
fig_ov, axs_ov = plt.subplots(len(noise_levels), len(metrics), figsize=(15, 12),
                               sharex=True)
for ni, nlabel in enumerate(noise_labels):
    for k, t in enumerate(metrics):
        ax = axs_ov[ni, k]
        eigs_c = noiseless_eigs[(nlabel, t)]
        eigs_n = noisy_eigs[(nlabel, t)]
        idx = range(1, len(eigs_c) + 1)
        ax.plot(idx, eigs_c, 's-', color=metric_colors[t], markersize=4,
                linewidth=1.5, alpha=0.5, label='Clean')
        ax.plot(idx, eigs_n, 'o-', color=metric_colors[t], markersize=4,
                linewidth=1.5, label='Noisy')
        ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
        if ni == 0:
            ax.set_title(t, fontsize=14)
        if k == 0:
            ax.set_ylabel(f'{nlabel}\nEigenvalue', fontsize=11)
        if ni == len(noise_levels) - 1:
            ax.set_xlabel('Eigenvalue index')
        ax.legend(fontsize=9)

plt.tight_layout()
ov_file = os.path.join('results/rotation experiment', 'eigenvalue_spectra_clean_vs_noisy.pdf')
plt.savefig(ov_file, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()
print(f'Saved: {ov_file}')

noisy_images = []
for i, image in enumerate(images_curr):
    noised_image = noise_image(image, noise_param=noise_param)
    noisy_images.append(noised_image)
fig, axs = plt.subplots(4, 10, figsize=(20, 8))
for i in range(4):
    for j in range(10):
        if j < 5:
            axs[i, j].imshow(images_curr[i * 5 + j], cmap='gray')
        else:
            axs[i, j].imshow(noisy_images[i * 5 + (j - 5)], cmap='gray')
        axs[i, j].axis('off')
axs[0, 2].set_title('Original Images', fontsize=20)
axs[0, 7].set_title('Noisy Images', fontsize=20)
plt.tight_layout()
file_name = os.path.join('results/rotation experiment', 'images_object_side_by_side_turning_and_moving_noise_05.pdf')
plt.savefig(file_name, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()