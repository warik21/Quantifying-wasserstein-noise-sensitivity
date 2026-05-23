"""
Compute 95% CI bands for figure 5 (two point masses experiment).
Single-threaded to avoid memory issues.
"""

import numpy as np
import pandas as pd
import os
import gc

from utils.pre_processing import calculate_costs
from utils.calculations import (
    calculate_wasserstein_l2_distances, compare_noisy_image_pairs
)


def main():
    # Same setup as fig7
    resolution = 32
    noise_values = np.logspace(start=-7, stop=-1, num=50)
    num_exp = 100

    results_dir = 'results/results_two_squares'
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(
        results_dir, 'Point_Squares_two_images_32_torus_big_range_results.csv'
    )

    image1 = np.zeros((resolution, resolution))
    image2 = np.zeros((resolution, resolution))
    image1[8, 8] = 1
    image2[24, 24] = 1

    cost_matrix = calculate_costs((resolution, resolution),
                                  metric='euclidean', cyclic=True)

    base = calculate_wasserstein_l2_distances(image1, image2, cost_matrix)

    rows = []
    for i, noise_std in enumerate(noise_values):
        print(f"[{i+1}/{len(noise_values)}] sigma={noise_std:.2e}", end="", flush=True)

        w1_trials = []
        w2_trials = []
        w3_trials = []
        l2_trials = []

        for _ in range(num_exp):
            d = compare_noisy_image_pairs(image1, image2, noise_std, cost_matrix)
            w1_trials.append(d['w1_distance'])
            w2_trials.append(d['w2_distance'])
            w3_trials.append(d['w3_distance'])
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
            'original_W1': base['w1_distance'],
            'original_W2': base['w2_distance'],
            'original_W3': base['w3_distance'],
            'original_L2': base['l2_distance'],
            'noisy_vs_noisy_W1': mean(w1_trials),
            'noisy_vs_noisy_W2': mean(w2_trials),
            'noisy_vs_noisy_W3': mean(w3_trials),
            'noisy_vs_noisy_L2': mean(l2_trials),
            'W1_ratio': mean(w1_trials) / base['w1_distance'],
            'W2_ratio': mean(w2_trials) / base['w2_distance'],
            'W3_ratio': mean(w3_trials) / base['w3_distance'],
            'L2_ratio': mean(l2_trials) / base['l2_distance'],
            'resolution': resolution,
        }

        for name, trials in [('W1', w1_trials), ('W2', w2_trials),
                              ('W3', w3_trials), ('L2', l2_trials)]:
            lo, hi = ci_95(trials)
            row[f'noisy_vs_noisy_{name}_ci_lo'] = lo
            row[f'noisy_vs_noisy_{name}_ci_hi'] = hi
            row[f'{name}_ratio_ci_lo'] = lo / base[f'{name.lower()}_distance']
            row[f'{name}_ratio_ci_hi'] = hi / base[f'{name.lower()}_distance']

        rows.append(row)
        print(f"  W1={row['noisy_vs_noisy_W1']:.6f}")

        del w1_trials, w2_trials, w3_trials, l2_trials, d
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nSaved {output_path} ({len(df)} rows, {len(df.columns)} columns)")


if __name__ == '__main__':
    main()
