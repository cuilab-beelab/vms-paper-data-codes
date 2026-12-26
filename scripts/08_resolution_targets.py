"""Numerical three-bar target and solid squares (Fig. S16), and the gain for a point source (Fig. S9c).

Writes three_bar_target.csv, three_bar_limits.csv, solid_squares.csv, resolution_gain.csv and targets_images.npz.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd

from vms.data import TABLES, noisy, save
from vms.deconvolution import GaussianBlur
from vms.metrics import DIP
from vms.modes import basis, vms_matrix

S, N = 20., 401                                    # PSF width (pixels), image size
u = np.arange(N) - 200.
F, T = GaussianBlur(S, N), {M: vms_matrix(M, S, u, u) for M in (6, 8, 12, 20)}
CASES = ((1e6, 6), (1e6, 8), (1e10, 12), (1e18, 20))       # peak photons per sigma^2, modes per axis


def bars(w):
    """Three bars of width w and length 5w with gaps w (pixels)."""
    p = ((np.abs(u) <= w / 2) | (np.abs(np.abs(u) - 2 * w) <= w / 2)).astype(float)
    return np.outer((np.abs(u) <= 2.5 * w).astype(float), p)


def dip(r, w):
    h = max(1, int(5 * w / 6))
    p = np.clip(r[200 - h:201 + h].mean(0), 0, None)
    s = lambda a, b: p[(u >= a * w) & (u <= b * w)]
    peak = (s(-.5, .5).max() + s(-2.6, -1.4).max() + s(1.4, 2.6).max()) / 3
    return 1 - (s(-1.4, -.6).min() + s(.6, 1.4).min()) / 2 / peak


rows, keep, rng = [], {}, np.random.default_rng(0)
for w in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24, 26, 28, 30, 34, 38, 42):
    y0 = F.G @ bars(w) @ F.G.T
    rows.append(dict(width=w / S, method='Direct', photons_per_sigma2=np.inf, dip=dip(y0, w)))
    for p, M in CASES:
        for seed in range(32):
            y = noisy(y0, p / S**2, seed)
            rows.append(dict(width=w / S, method=f'VMS {M}x{M}', photons_per_sigma2=p, seed=seed, dip=dip(T[M] @ y @ T[M].T, w)))
for w in (.6, .8, 1., 1.6):
    y0 = F.G @ bars(w * S) @ F.G.T
    y1, y2 = noisy(y0, 1e6 / S**2, rng), noisy(y0, 1e18 / S**2, rng)
    for k, v in (('object', bars(w * S)), ('direct', y1), ('vms8', T[8] @ y1 @ T[8].T), ('vms20', T[20] @ y2 @ T[20].T)):
        keep[f'{k}_{w}'] = v[100:301, 100:301].astype(np.float32)
B = pd.DataFrame(rows)
save(B, 'three_bar_target.csv', index=False)
np.savez_compressed(TABLES / 'targets_images.npz', **keep)


def limit(v):
    """Smallest bar width with a dip contrast of 26.4% (last crossing, linear interpolation)."""
    x, v = v.index.values, v.values
    i = np.where((v[:-1] < DIP) & (v[1:] >= DIP))[0][-1]
    return x[i] + (DIP - v[i]) / (v[i + 1] - v[i]) * (x[i + 1] - x[i])


L = pd.Series({k: limit(g.groupby('width').dip.mean()) for k, g in B.groupby('method')}).rename('smallest_width')
L = pd.DataFrame(L)
L['gain'] = L.smallest_width['Direct'] / L.smallest_width
save(L, 'three_bar_limits.csv', index_label='method')
print(L.round(2).to_string())

# ---- solid squares, noise free
n = 361
q = np.arange(n) - 180.
F2, T2 = GaussianBlur(S, n), {M: vms_matrix(M, S, q, q) for M in (8, 20)}
rows = []
for a in (.5, .75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10):
    e = np.clip(a * S / 2 - np.abs(q) + .5, 0, 1)
    o = np.outer(e, e)
    y = F2.G @ o @ F2.G.T
    for k, r in {'Direct': y, **{f'VMS {M}x{M}': t @ y @ t.T for M, t in T2.items()}}.items():
        rse = lambda z: np.linalg.norm(z - o) / np.linalg.norm(o)
        rows.append(dict(side=a, method=k, center=r[180, 180], maximum=r.max(), rse_unclipped=rse(r), rse=rse(np.clip(r, 0, None))))
Q = pd.DataFrame(rows)
save(Q, 'solid_squares.csv', index=False)
for c in ('center', 'maximum', 'rse'):
    print(c)
    print(Q.pivot(index='method', columns='side', values=c).round(2).to_string())

# ---- width of a reconstructed point source
v = np.linspace(-4, 4, 8001)


def width(M):
    p = (basis(np.array([0.]), np.sqrt(2), M).T @ basis(v, np.sqrt(2), M))[0]
    i = np.where(np.diff((p >= p.max() / 2).astype(int)))[0]
    return v[i[i > 4000][0]] - v[i[i < 4000][-1]]


gain = pd.DataFrame(dict(M=np.arange(3, 31)))
gain['gain'] = [np.sqrt(8 * np.log(2)) / width(M) for M in gain.M]
gain['rule'] = .62 * np.sqrt(gain.M)
save(gain, 'resolution_gain.csv', index=False)
print(gain[gain.M.isin([7, 8, 10, 12, 20])].round(2).to_string(index=False))
