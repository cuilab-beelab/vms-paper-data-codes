"""Reconstruction of the measured optical pairs (Fig. 2c-e).

Writes results/tables/optical_pairs.csv (one row per image) and optical_pairs_images.npz.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates

from vms.data import DISC_EDGE, DISC_RADIUS, LAYOUT, SEPARATION, TABLES, UM, optical_tiles, save
from vms.metrics import DIP, dip_contrast
from vms.modes import MeasuredResponse, soft_disc

BIN = 4
PX = BIN * UM                                    # um per binned pixel
X = np.arange(-240, 240.1, 4.) * LAYOUT          # points of the reconstruction (um)
M, WIDTH, CUTOFF = 14, 60 * LAYOUT, .02          # modes per axis, basis width (um), singular-value cutoff


def prepare(im):
    """Subtract a plane fitted outside the spot and return the image with its centroid."""
    n = im.shape[0]
    y, x = np.mgrid[:n, :n]
    b = np.median(im)
    q = gaussian_filter(im, 3)
    w = np.clip(q - b - .4 * (q.max() - b), 0, None)
    cx, cy = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    far = np.hypot(x - cx, y - cy) > 65
    A = np.c_[np.ones(far.sum()), x[far] - cx, y[far] - cy]
    k = np.linalg.lstsq(A, im[far], rcond=None)[0]
    return im - (k[0] + k[1] * (x - cx) + k[2] * (y - cy)), cx, cy


resp = MeasuredResponse(M, WIDTH, soft_disc(DISC_RADIUS, DISC_EDGE), 160, PX)
mid, rows, keep = len(X) // 2, [], {}
for g, i, tile in optical_tiles(binning=BIN):
    im, cx, cy = prepare(tile)
    rec = resp.reconstruct(resp.coefficients(im, cx, cy), CUTOFF, X, X)
    yy, xx = cy + np.repeat(np.arange(-5, 6), len(X)), np.tile(cx + X / PX, 11)
    direct = map_coordinates(gaussian_filter(im, 1.5), [yy, xx], order=1).reshape(11, -1).mean(0)
    profile = rec[mid - 3:mid + 4].mean(0)
    rows.append(dict(separation_um=SEPARATION[g], file=i, dip_direct=dip_contrast(direct, X)[0],
                     dip_vms=dip_contrast(np.clip(profile, 0, None), X)[0], peak_distance_um=dip_contrast(profile, X)[1]))
    if i == 1:
        keep.update({f'direct_{g}': im, f'center_{g}': np.array([cx, cy]), f'vms_{g}': rec, f'profile_{g}': direct})

T = pd.DataFrame(rows).sort_values(['separation_um', 'file'])
save(T, 'optical_pairs.csv', index=False)
np.savez_compressed(TABLES / 'optical_pairs_images.npz', x_um=X, pixel_um=PX, **keep)
m = T.groupby('separation_um')[['dip_direct', 'dip_vms', 'peak_distance_um']].agg(['mean', 'std'])
print(m.round(3).to_string())
for c, name in (('dip_direct', 'direct image'), ('dip_vms', 'virtual mode sorting')):
    d = m[c]['mean']
    first = min(s for s in d.index if (d[d.index >= s - 1e-6] >= DIP).all())
    print(f'{name}: resolved from {first:.1f} um, dip contrast {d[first]:.2f} +- {m[c]["std"][first]:.2f}, N = {(T.separation_um == first).sum()}')
e = m['peak_distance_um']['mean']
e = e[e.index > 22]
print(f'peak distance from 23 um: largest deviation {abs(e - e.index).max():.1f} um')
