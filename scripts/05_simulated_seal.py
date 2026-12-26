"""Seal of the University of Colorado with overlapping windows (Fig. 3k-n). Writes seal.csv and seal_images.npz."""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from vms.data import TABLES, noisy, save, seal
from vms.modes import blur_matrix, windowed_matrix

S, PAD, M = 4.0625, 20, 25                 # PSF width and margin (pixels), modes per axis
obj = seal()
u, x = np.arange(200.), np.arange(-PAD, 200. + PAD)
G = blur_matrix(S, x, u)
y = noisy(G @ obj @ G.T, 1e18, 0)
B = windowed_matrix(M, S, 3 * S, x, u, S / 2)
U, sv, V = np.linalg.svd(G, full_matrices=False)
SS = np.outer(sv, sv)
psnr = lambda r: -10 * np.log10(((np.clip(r, 0, None) - obj)**2).mean())
wiener = max((V.T @ ((U.T @ y @ U) * SS / (SS**2 + c)) @ V for c in np.logspace(-15, -9, 13)), key=psnr)
R = {'Direct': y[PAD:-PAD, PAD:-PAD], f'VMS {M}x{M}': B @ y @ B.T, 'Wiener': wiener}
from vms.metrics import clip01, metrics  # noqa: E402
T = pd.DataFrame([dict(method=k, **metrics(clip01(v), obj)) for k, v in R.items()])
save(T, 'seal.csv', index=False)
np.savez_compressed(TABLES / 'seal_images.npz', object=obj, **{k.replace(' ', '_'): v.astype(np.float32) for k, v in R.items()})
print(T.round(3).to_string(index=False))
