"""Fluorescence images of SUM159 cells (Fig. 5). Writes cells.csv, cells_tile_borders.csv and cells_images.npz."""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from vms.data import TABLES, cell, noisy, save
from vms.metrics import metrics
from vms.modes import blur_matrix, vms_matrix, windowed_matrix

S, PAD, M, PEAK = 5.42, 27, 8, 1e4         # PSF width and margin (pixels), modes per axis, peak photons per pixel
u, x = np.arange(400.), np.arange(-PAD, 400. + PAD)
G, B = blur_matrix(S, x, u), windowed_matrix(M, S, 2 * S, x, u, S / 2)
TILE = vms_matrix(M, S, np.arange(66) - 32.5, np.arange(50) - 24.5)


def separate_tiles(y):
    """Original procedure: independent 50 x 50 tiles, each reconstructed from its own 66 x 66 patch."""
    R = np.zeros((400, 400))
    for a in range(0, 400, 50):
        for b in range(0, 400, 50):
            R[a:a + 50, b:b + 50] = TILE @ y[PAD + a - 8:PAD + a + 58, PAD + b - 8:PAD + b + 58] @ TILE.T
    return R


def border_step(r):
    """Mean intensity step across the tile borders relative to the mean step elsewhere."""
    g, b = np.abs(np.diff(r, axis=1)), np.arange(49, 399, 50)
    return g[:, b].mean() / g[:, np.setdiff1d(np.arange(399), b)].mean()


rows, steps, keep = [], [], {}
for i in (1, 2, 3):
    obj = cell(i)
    y0 = G @ obj @ G.T
    for seed in range(4):
        y = noisy(y0, PEAK, seed)
        R = {'Direct': y[PAD:-PAD, PAD:-PAD], 'VMS, separate tiles': separate_tiles(y), 'VMS, blended windows': B @ y @ B.T}
        for k, v in R.items():
            m, raw = metrics(np.clip(v, 0, None), obj), metrics(v, obj)
            rows.append(dict(cell=i, seed=seed, method=k, **m, PSNR_unclipped=raw['PSNR']))
        if seed == 0:
            keep.update({f'object_{i}': obj, **{f'{k}_{i}': v.astype(np.float32) for k, v in R.items()}})
            steps += [dict(cell=i, image=k, ratio=border_step(np.clip(v, 0, None))) for k, v in {'object': obj, **R}.items()]
T, E = pd.DataFrame(rows), pd.DataFrame(steps)
save(T, 'cells.csv', index=False)
save(E, 'cells_tile_borders.csv', index=False)
np.savez_compressed(TABLES / 'cells_images.npz', **keep)
print(T.pivot_table(index='cell', columns='method', values='PSNR', margins=True).round(2).to_string())
print('change of the PSNR by clipping (dB)', (T.PSNR - T.PSNR_unclipped)[T.method == 'VMS, blended windows'].abs().max().round(3))
print(E.groupby('image').ratio.mean().round(2).to_string())
