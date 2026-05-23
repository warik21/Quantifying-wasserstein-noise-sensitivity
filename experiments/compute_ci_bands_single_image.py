"""
Compute 95% CI bands for figure 3 (single-image experiment).
Single-threaded to avoid memory issues.
"""

import random
import numpy as np
import pandas as pd
import os
import gc
from dotenv import load_dotenv, find_dotenv

from utils.pre_processing import (
    downscale_grayscale_images, calculate_costs, read_dotmark_image,
    noise_and_split_image
)
from utils.calculations import calculate_wasserstein_l2_distances

load_dotenv(find_dotenv())


def main():
    # Same setup as fig2
    category = 'MicroscopyImages'
    resolution_og = 32
    resolution = 32
    noise_values = np.logspace(start=-7, stop=0, num=40)
    num_exp = 100

    image_numbers = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10']
    images = [read_dotmark_image(category, resolution_og, i)
              for i in range(1, len(image_numbers) + 1)]
    images_curr = downscale_grayscale_images(images, resolution)

    cost_matrix = calculate_costs((resolution, resolution),
                                  metric='euclidean', cyclic=True)

    results_dir = 'results/two_image_experiments/CryoEM'
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(
        results_dir,
        f'CryoEM_torus_lean_single_image_{resolution}_torus_lean_single_image_torus_cost_matrix.csv'
    )

    rows = []
    for i, noise_std in enumerate(noise_values):
        print(f"[{i+1}/{len(noise_values)}] sigma={noise_std:.2e}", end="", flush=True)

        w1_trials = []
        w2_trials = []
        l2_trials = []

        for _ in range(num_exp):
            image = random.choice(images_curr)
            _, pos, neg = noise_and_split_image(image, noise_std)
            d = calculate_wasserstein_l2_distances(image + neg, pos, cost_matrix)
            w1_trials.append(d['w1_distance'])
            w2_trials.append(d['w2_distance'])
            l2_trials.append(d['l2_distance'])

        def mean(lst):
            return sum(lst) / len(lst)

        def std(lst, m):
            return (sum((x - m) ** 2 for x in lst) / (len(lst) - 1)) ** 0.5

        def ci_95(lst):
            from scipy.stats import t as t_dist
            n = len(lst)
            m = mean(lst)
            s = std(lst, m)
            t_crit = t_dist.ppf(0.975, df=n - 1)
            margin = t_crit * s / n ** 0.5
            return m - margin, m + margin

        row = {
            'noise_std': noise_std,
            'W1_distance_avg': mean(w1_trials),
            'W2_distance_avg': mean(w2_trials),
            'L2_distance_avg': mean(l2_trials),
            'resolution': resolution,
        }

        for name, trials in [('W1', w1_trials), ('W2', w2_trials), ('L2', l2_trials)]:
            lo, hi = ci_95(trials)
            row[f'{name}_distance_avg_ci_lo'] = lo
            row[f'{name}_distance_avg_ci_hi'] = hi

        rows.append(row)
        print(f"  W1={row['W1_distance_avg']:.6f}")

        del w1_trials, w2_trials, l2_trials, d
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {output_path} ({len(df)} rows, {len(df.columns)} columns)")


if __name__ == '__main__':
    main()
