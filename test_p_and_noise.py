import numpy as np
import ot
from utils.pre_processing import calculate_costs, downscale_grayscale_images, noise_and_split_image
from PIL import Image
import os

images_path = "results/rotation experiment/extracted_images_normalized"
images = [f for f in os.listdir(images_path) if f.endswith('.png')]
images.sort()
image_arrays = [np.array(Image.open(os.path.join(images_path, img)).convert('L')) for img in images]
images_curr = downscale_grayscale_images(image_arrays, 32)
images_curr = [img / img.sum() for img in images_curr[::2]]  # Take a few
img1 = images_curr[0].flatten()
img2 = images_curr[5].flatten() # A rotated/translated pair

cost_matrix = calculate_costs((32, 32), metric='euclidean', cyclic=True)

print("--- Clean Images: Increasing p ---")
for p in [1, 2, 3, 6]:
    try:
        dist = ot.emd2(img1, img2, cost_matrix**p)**(1/p)
        print(f"W{p} clean = {dist:.4f}")
    except Exception as e:
        print(f"W{p} clean = ERROR ({e})")

print("\n--- Noisy Images: Increasing Noise ---")
for n in [0.02, 0.1, 0.3, 0.5]:
    _, pos1, neg1 = noise_and_split_image(images_curr[0], n)
    _, pos2, neg2 = noise_and_split_image(images_curr[5], n)
    
    noisy1 = (pos1 + neg2).flatten()
    noisy2 = (pos2 + neg1).flatten()
    noisy1 /= noisy1.sum()
    noisy2 /= noisy2.sum()
    
    cost1 = ot.emd2(noisy1, noisy2, cost_matrix)
    cost2 = ot.emd2(noisy1, noisy2, cost_matrix**2)**(1/2)
    
    print(f"Noise {n:.2f}: W1 = {cost1:.4f}, W2 = {cost2:.4f}, W2/W1 = {cost2/cost1:.2f}")
