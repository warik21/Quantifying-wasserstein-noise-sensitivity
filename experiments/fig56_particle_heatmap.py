import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.pre_processing import calculate_costs, downscale_grayscale_images, noise_image
from utils.calculations import measure_noise_effects_on_image_pair, run_image_pair_experiment

# Resolve paths relative to the project root, not the current working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROTATION_DIR = os.path.join(PROJECT_ROOT, "results", "rotation experiment")
images_path = os.path.join(ROTATION_DIR, "extracted_images_normalized")
results_dir = os.path.join(PROJECT_ROOT, "results_gradual_change_images")
resolution = 32
num_exp = 50
n_parallel = 20
force_eval = False
full_path = images_path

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
    np.save(os.path.join(ROTATION_DIR, 'distances_between_images_turning_and_moving_noise_01.npy'),
            results)
    np.save(
        os.path.join(ROTATION_DIR, 'distances_between_noisy_images_turning_and_moving_noise_01.npy'),
        results_noisy)

else:
    results = np.load(os.path.join(ROTATION_DIR, 'distances_between_images_turning_and_moving_noise_01.npy'))
    results_noisy = np.load(
        os.path.join(ROTATION_DIR, 'distances_between_noisy_images_turning_and_moving_noise_01.npy'))


# Figure 7: distance matrix heatmaps — 2 rows (clean/noisy) x 3 cols (L2, W1, W2)
titles = ['L2', 'W1', 'W2']
fig, axs = plt.subplots(2, 3, figsize=(7.5, 5.5))

for k, t in enumerate(titles):
    axs[0, k].imshow(results[:, :, k], cmap='RdBu_r', interpolation='nearest')
    axs[1, k].imshow(results_noisy[:, :, k], cmap='RdBu_r', interpolation='nearest')
    axs[0, k].set_title(t)
    axs[0, k].set_xticks([])
    axs[0, k].set_yticks([])
    axs[1, k].set_xticks([])
    axs[1, k].set_yticks([])

axs[0, 0].set_ylabel('Clean')
axs[1, 0].set_ylabel('Noisy')

plt.tight_layout()

if not os.path.exists(ROTATION_DIR):
    os.makedirs(ROTATION_DIR)
file_name = os.path.join(ROTATION_DIR,
                         'original_distances_vs_noisy_distances_between_images_turning_and_moving_noise_05_PuOr_r_5exp.pdf')
plt.savefig(file_name, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()

# Figure 6: 2 rows (clean/noisy) x 7 cols of E. coli hsp90 projections
noisy_images = []
for i, image in enumerate(images_curr):
    noised_image = noise_image(image, noise_param=noise_param)
    noisy_images.append(noised_image)

n_show = 7
# Pick 7 consecutive images from the start of the sequence so the structural
# change between adjacent panels is small.
sel = np.arange(n_show)

fig, axs = plt.subplots(2, n_show, figsize=(2.0 * n_show, 4.5))
for j, idx in enumerate(sel):
    axs[0, j].imshow(images_curr[idx], cmap='gray')
    axs[1, j].imshow(noisy_images[idx], cmap='gray')
    axs[0, j].set_xticks([])
    axs[0, j].set_yticks([])
    axs[1, j].set_xticks([])
    axs[1, j].set_yticks([])

axs[0, 0].set_ylabel('Clean')
axs[1, 0].set_ylabel('Noisy')

plt.tight_layout()
file_name = os.path.join(ROTATION_DIR, 'images_object_side_by_side_turning_and_moving_noise_05.pdf')
plt.savefig(file_name, format='pdf', dpi=1200, bbox_inches='tight')
plt.show()