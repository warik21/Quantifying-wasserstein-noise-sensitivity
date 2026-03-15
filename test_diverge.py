import numpy as np
import ot
from utils.pre_processing import calculate_costs, downscale_grayscale_images, noise_and_split_image
from PIL import Image
import os
import matplotlib.pyplot as plt

images_path = "results/rotation experiment/extracted_images_normalized"
images = [f for f in os.listdir(images_path) if f.endswith('.png')]
images.sort()
image_arrays = [np.array(Image.open(os.path.join(images_path, img)).convert('L')) for img in images]
images_curr = downscale_grayscale_images(image_arrays, 32)
images_curr = images_curr[::2][:20]  # Take 20 frames

# Add rogue mass
for i in range(len(images_curr)):
    img = np.pad(images_curr[i], ((16, 16), (16, 16)), mode='constant', constant_values=0)
    img = img[i + 6:i + 38, i + 6:i + 38]
    img = img / img.sum()
    
    alpha = (i / 19.0) * 0.15 # 0% to 15% rogue mass
    rogue = np.zeros_like(img)
    rogue[31, 31] = 1.0
    
    blended = (1 - alpha) * img + alpha * rogue
    images_curr[i] = blended / blended.sum()

cost_matrix = calculate_costs((32, 32), metric='euclidean', cyclic=False)

w1_res = np.zeros((20, 20))
w2_res = np.zeros((20, 20))

for i in range(20):
    for j in range(i+1, 20):
        cost1 = ot.emd2(images_curr[i].flatten(), images_curr[j].flatten(), cost_matrix)
        cost2 = ot.emd2(images_curr[i].flatten(), images_curr[j].flatten(), cost_matrix**2)**0.5
        w1_res[i, j] = cost1; w1_res[j, i] = cost1
        w2_res[i, j] = cost2; w2_res[j, i] = cost2

print(f"Max W1: {w1_res.max():.2f}")
print(f"Max W2: {w2_res.max():.2f}")
print("Done")
