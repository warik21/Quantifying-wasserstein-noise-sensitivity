import math

import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np
from scipy.stats import linregress

from utils.paper_style import PAPER_RCPARAMS

# Apply camera-ready paper styling on import. Override per-figure if needed.
plt.rcParams.update(PAPER_RCPARAMS)


def fit_power_law(x, y):
    """
    Fits a power-law relationship of the form y ≈ a * x^b using log-log regression.

    Parameters:
        x (array-like): Independent variable (noise variance).
        y (array-like): Dependent variable (distance metric).

    Returns:
        a (float): Scale factor in y = a * x^b
        b (float): Exponent in y = a * x^b
    """
    log_x = np.log(x)
    log_y = np.log(y)
    slope, intercept, _, _, _ = linregress(log_x, log_y)
    return np.exp(intercept), slope  # Convert back from log-space


def fit_power_law_fixed_exponent(x, y, exponent=0.5):
    """
    Fits a power-law relationship y ≈ a * x^b for a fixed exponent b.

    The model is y = a * x^exponent. Taking logs, we get log(y) = log(a) + exponent * log(x).
    This means log(a) = log(y) - exponent * log(x). We find the best 'a' by
    taking the mean of this expression over all data points.

    Parameters:
        x (array-like): Independent variable.
        y (array-like): Dependent variable.
        exponent (float): The fixed exponent 'b' for the power law.

    Returns:
        a (float): The fitted scale factor.
        b (float): The fixed exponent.
    """
    log_x = np.log(x)
    log_y = np.log(y)
    # Calculate log(a) as the mean of (log(y) - exponent * log(x))
    log_a = np.mean(log_y - exponent * log_x)
    a = np.exp(log_a)
    return a, exponent


def fit_all_distances(df) -> dict:
    """
    Fit power-law relationships for all *_distance_avg columns present.
    - For Wk_distance_avg, also fit a fixed exponent = 1/k.
    Returns: {metric: (a, b), f"{metric}_fixed": (a, b_fixed) for Wk}.
    """
    x = df["noise_std"]
    # Fit only columns that actually exist
    metrics_to_fit = [m for m in [
        "W1_distance_avg", "W2_distance_avg", "L2_distance_avg",
    ] if m in df.columns]

    fits = {}
    for metric in metrics_to_fit:
        y = df[metric]
        fits[metric] = fit_power_law(x, y)

        # If it's a Wasserstein metric, extract p and fit with fixed exponent = 1/p
        p = re.match(r"^W(\d+)_", metric)
        if p:
            k = int(p.group(1))          # works for W1, W2, ..., W100, ...
            exp = 1.0 / k
            fits[f"{metric}_fixed"] = fit_power_law_fixed_exponent(x, y, exponent=exp)

    return fits


def plot_fitted_curves(results_df, fits, prefix, save):
    """
    Plots the original distance metrics along with their power-law fits in 3 side-by-side subplots.

    Parameters:
        results_df (DataFrame): Data containing noise variance and distances.
        fits (dict): Fitted parameters {metric: (a, b)}
        save (bool): Whether to save the plots.
        prefix (str): Prefix for the saved plot filenames.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    plt.rcParams['axes.labelsize'] = 18   # default label font size
    plt.rcParams['xtick.labelsize'] = 18  # x-tick font size
    plt.rcParams['ytick.labelsize'] = 18  # y-tick font size

    colors = {"W1_distance_avg": "#d0747f", "W2_distance_avg": "#2065ab", "L2_distance_avg": "sandybrown",}
    markers = {"W1_distance_avg": "o", "W2_distance_avg": "s", "L2_distance_avg": "^",}

    metrics_to_plot = ["L2_distance_avg", "W1_distance_avg", "W2_distance_avg"]
    
    x_original = results_df["noise_std"]
    res = results_df['resolution'].iloc[0]

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        
        if metric not in fits:
            print(f"No fitted parameters for {metric}.")
            continue

        y_original = results_df[metric]

        # Plot original data
        ax.plot(x_original, y_original, markersize=4, color=colors[metric],
                marker=markers[metric], linestyle='None', label='Distance')
        ci_lo_col = metric + '_ci_lo'
        ci_hi_col = metric + '_ci_hi'
        if ci_lo_col in results_df.columns and ci_hi_col in results_df.columns:
            ax.fill_between(x_original, results_df[ci_lo_col], results_df[ci_hi_col],
                            color=colors[metric], alpha=0.15)
        
        # Get fit parameters and plot fit
        if metric.startswith("W"):
            a, b = fits[metric+'_fixed']
        else:
            a, b = fits[metric]
            
        if metric != "W2_distance_avg":
            label_fit = fr"Fit: $ {a:.3f}\;\sigma$"
        else:
            label_fit = f"Fit: $ {a:.3f}\;\\sqrt{{\\sigma}}$"
        ax.plot(x_original, a * x_original ** b, label=label_fit, 
                color=colors[metric], linewidth=2)
        
        # Plot theoretical bounds for Wasserstein metrics
        if metric == "W1_distance_avg":
            const = 2 * res * math.log2(res) + (res / (2 * math.sqrt(math.pi)))
            # const = 4 * res / math.sqrt(math.pi)
            ax.plot(x_original, const * x_original,
                    color=colors[metric], linestyle='--', linewidth=2, 
                    # label=f'$\\frac{{2}}{{\\sqrt{{\\pi}}}} * n * log_2(n) * \\sigma + \\frac{{1}}{{2 * \\sqrt{{\\pi}}}} * n * \\sigma$')
                    label='Theoretical bound')
            const_lower = res / math.sqrt(2 * math.pi)
            ax.plot(x_original, const_lower * x_original,
                    color=colors[metric], linestyle='--', linewidth=2)
        elif metric == "W2_distance_avg":
            const1 = (4 * res) / math.sqrt(math.pi)
            p = 2
            ax.plot(x_original, ((const1 * x_original) ** (1/p)),
                    color=colors[metric], linestyle='--', linewidth=2,
                    #label=f'$\\frac{{4}}{{\\sqrt{{\\pi}}}} * n * \\sigma$'
                    label='Theoretical bound'
                    )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$\\sigma$", fontsize=24)
        ax.set_title(metric.replace('_distance_avg', ''), fontsize=20)
        ax.set_xlim(min(x_original), max(x_original))
        ax.grid()
        ax.legend(fontsize=12, loc="best")

    axes[0].set_ylabel("$d\\,(\\mu+\\varepsilon, \\mu)$", fontsize=24)
    
    plt.tight_layout()

    if save:
        plt.savefig(f'{prefix}distances_vs_noise_avg_subset.pdf', format='pdf', dpi=1200)
        plt.savefig(f'{prefix}distances_vs_noise_avg_subset.png', format='png', dpi=1200)

    plt.show()


def plot_distance_ratios(df, file_prefix, save_fig=True):
    """
    Plots distance ratios and returns the Figure and Axes objects.
    The function signature is preserved.
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    plot_configs = [
        {'col': 'W1_ratio', 'label': r'$W_1 : \frac{W_1(\mu_\sigma, \nu_\sigma)}{W_1(\mu, \nu)}$', 'color': '#b1182b'},
        {'col': 'W2_ratio', 'label': r'$W_2 : \frac{W_2(\mu_\sigma, \nu_\sigma)}{W_2(\mu, \nu)}$', 'color': '#2065ab'},
        {'col': 'L2_ratio', 'label': r'$L_2 : \frac{\|\mu_\sigma - \nu_\sigma\|_2}{\|\mu - \nu\|_2}$', 'color': 'sandybrown'},
    ]

    for config in plot_configs:
        ax.plot(df['noise_std'], df[config['col']], label=config['label'], color=config['color'])

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\sigma$', fontsize=28)
    ax.set_ylabel(r'Distance Ratio', fontsize=28)
    ax.legend(fontsize=28, loc='best')
    ax.grid(True)

    if save_fig:
        file_name = f'{file_prefix}_distance_ratios'
        plt.savefig(f'{file_name}.pdf', format='pdf', dpi=1200, bbox_inches='tight')

    plt.show()


def plot_distance_differences(df, file_prefix, save_fig=True):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    resolution = df['resolution'].iloc[0]
    d = math.sqrt(2) / 2
    const1 = 4 * resolution * np.log2(resolution) / math.sqrt(math.pi)
    const2 = resolution * 2 / math.sqrt(math.pi)
    const_total = const1 + const2

    dist_plots = [
        ('noisy_vs_noisy_W1', '$W_1(\\mu_\\sigma, \\nu_\\sigma)$', '#b1182b',
         df['original_W1'] + (math.sqrt(1/2) * const_total * df['noise_std'])),
        ('noisy_vs_noisy_W2', '$W_2(\\mu_\\sigma, \\nu_\\sigma)$', '#2065ab',
         (d ** (1-0.5)) * (df['original_W1'] ** 0.5) + d * ((const_total * df['noise_std']) ** 0.5)),
        ('noisy_vs_noisy_W3', '$W_3(\\mu_\\sigma, \\nu_\\sigma)$', 'sandybrown',
         (d ** (1-1/3)) * (df['original_W1'] ** (1/3)) + d * ((const_total * df['noise_std']) ** (1/3))),
    ]

    for col, label, color, bound in dist_plots:
        ax.plot(df['noise_std'], df[col], label=label, color=color, linewidth=2)
        ax.plot(df['noise_std'], bound, color=color, linestyle='--', linewidth=2)
        ci_lo, ci_hi = col + '_ci_lo', col + '_ci_hi'
        if ci_lo in df.columns and ci_hi in df.columns:
            ax.fill_between(df['noise_std'], df[ci_lo], df[ci_hi],
                            color=color, alpha=0.15)

    ax.set_xlabel(r'$\sigma$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylabel(r'$d\,(\mu+\varepsilon_\mu, \nu+\varepsilon_\nu)$')
    ax.legend()
    ax.set_xlim(min(df['noise_std']), max(df['noise_std']))
    ax.grid(True)
    if save_fig:
        file_name = f'{file_prefix}_distance_differences_W1_W2_W3_W4'
        fig.savefig(f'{file_name}.pdf', format='pdf', dpi=1200, bbox_inches='tight')
    plt.show()

def visualize_single_image_results(results_df, file_prefix, save_fig=True):
    """Visualize the results of single image experiments."""
    # Fitted curves
    fits = fit_all_distances(results_df)

    plot_fitted_curves(results_df, fits, save=save_fig, prefix=file_prefix)

    return fits


def plot_multiple_distance_ratios(
        results_dfs: list[pd.DataFrame],
        subplot_titles: list[str],
        file_prefix: str,
        save_fig: bool = True
):
    """
    Plots distance ratios from multiple DataFrames in adjacent subplots
    with a shared x-axis and a single, common x-label.
    """

    # Larger fonts than PAPER_RCPARAMS defaults — the 2x2 grid is large enough
    # that the per-axis text needs to be bumped for readability.
    label_fs, title_fs, tick_fs, legend_fs = 18, 18, 16, 18

    # 1. Create subplots with shared x and y axes (2x2 grid)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(8.5, 7),
        sharex=True,
        sharey=True
    )

    # Flatten the 2x2 axes array into a 1D list so the zip loop below works unchanged
    axes = axes.flatten()

    for ax, df, title in zip(axes, results_dfs, subplot_titles):

        ax.plot(df['noise_std'], df['W1_ratio'],
                label=r'$W_1$', color='#b1182b', alpha=0.7, linewidth=3)
        ax.plot(df['noise_std'], df['W2_ratio'],
                label=r'$W_2$', color='#2065ab', alpha=0.7, linewidth=3)
        ax.plot(df['noise_std'], df['L2_ratio'],
                label=r'$L_2$', color='sandybrown', alpha=0.7, linewidth=3)

        # Only set xlabel on bottom row to avoid clutter (indices 2 and 3)
        if ax in axes[-2:]:
            ax.set_xlabel(r'$\sigma$', fontsize=label_fs)

        ax.set_xlim(df['noise_std'].min(), df['noise_std'].max())

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(title, fontsize=title_fs)
        ax.grid()
        ax.tick_params(labelsize=tick_fs)

        # Prominent y=1 reference line
        ax.axhline(y=1, color='black', linewidth=1.8, linestyle='--', zorder=2)

    # 4. Add shared elements and finalize the layout
    # Apply ylabel to both plots in the left column
    axes[0].set_ylabel('Distance Ratio', fontsize=label_fs)
    axes[2].set_ylabel('Distance Ratio', fontsize=label_fs)

    # Show "1" instead of "10^0" on the y-axis
    from matplotlib.ticker import FuncFormatter
    y_fmt = FuncFormatter(lambda val, pos: f'{int(val)}' if val == 1 else f'$10^{{{int(np.log10(val))}}}$')
    for ax in axes:
        ax.yaxis.set_major_formatter(y_fmt)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(0.5, -0.02), ncol=len(labels),
               fontsize=legend_fs)

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    if save_fig:
        file_name = f'{file_prefix}multiple_types_ratios_comparison.pdf'
        fig.savefig(file_name, format='pdf', dpi=1200, bbox_inches='tight')

    plt.show()