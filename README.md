# Quantifying the Noise Sensitivity of the Wasserstein Metric for Images

Source code and experiments for the paper **"Quantifying the noise sensitivity
of the Wasserstein metric for images."** We study how the signed Wasserstein
discrepancy between images on a fixed pixel grid behaves under pixel-wise
additive Gaussian noise.
Full paper can be found at https://arxiv.org/abs/2510.01015

## Setup

```bash
pip install -r requirements.txt
```

- Figures render text with LaTeX (`text.usetex=True`), so LaTeX must be on your
  `PATH`. Without it, set `text.usetex=False` in `utils/paper_style.py`.
- Figures 1–5 need the [DOTmark 1.0](https://www.di.ens.fr/~rabin/dotmark/)
  dataset. Copy `.env.example` to `.env` and set `DOTMARK_DIR` to its
  `Pictures/` directory. Figures 6–9 use bundled data.

## Reproducing the figures

Run from the repo root: `PYTHONPATH=. python experiments/<script>.py`.
Scripts load cached results from `results/` by default; set `force_eval = True`
in a script to recompute (slow).

| Fig | Script |
|---|---|
| 1 | `fig1_distance_ratios_microscopy_images.py` |
| 2 | `fig2_distances_microscopy_image_with_fits.py` |
| 3 | `fig3_distances_with_bounds_microscopy.py` |
| 4 | `fig7_distances_with_bounds_two_squares.py` |
| 5 | `fig4_multiple_image_types_ratios.py` |
| 6 & 7 | `fig56_particle_heatmap.py` |
| 8 | `fig_shift_vs_noise.py` |
| 9 | `fig8_transport_maps.py` |

The 95% CI bands in figures 2 and 4 come from `compute_ci_bands_single_image.py`
and `compute_ci_bands_two_squares.py`; run these before those figures to
regenerate the bands.
