"""Exact relation between physical ports and virtual coefficients (Eq. S1), and the rule for the number of modes.

Writes port_powers.csv, photon_rule_fit.csv, photon_rule_test.csv.
"""
from math import factorial

import _path  # noqa: F401
import numpy as np
import pandas as pd
from PIL import Image

from vms.data import DATA, letters, noisy, save
from vms.deconvolution import GaussianBlur
from vms.modes import blur_matrix, vms_matrix

S = 24.9                                       # PSF width (pixels)
hermite = lambda m, z: np.polynomial.hermite.hermval(z, [0] * m + [1])

# ---------------------------------------------------------------- 1. port powers calculated from a recorded image
obj, u = letters(), np.arange(300) - 149.5
x = np.arange(-150, 450) - 149.5
G = blur_matrix(S, x, u)
image = G @ obj @ G.T
R = lambda m: (u / 2 / S)**m * np.exp(-u * u / 8 / S**2) / np.sqrt(factorial(m))                              # field kernel, Table S2
Phi = lambda m: hermite(m, x / S) * np.exp(-x * x / 2 / S**2) / np.sqrt(2 * np.pi) / S / np.sqrt(2.**m * factorial(m))
ports = [(m, n) for m in range(5) for n in range(5)]
physical = np.array([(R(m)**2) @ obj.T @ (R(n)**2) for m, n in ports])                                        # Eq. (3)
constant = np.array([4 * np.pi * S**2 * np.sqrt(float(factorial(2 * m) * factorial(2 * n))) / (2**(m + n) * factorial(m) * factorial(n)) for m, n in ports])
virtual = lambda im: constant * np.array([Phi(2 * m) @ im.T @ Phi(2 * n) for m, n in ports])                  # Eq. (S1)
print(f'noise free: largest relative difference over 25 ports {abs(virtual(image) / physical - 1).max():.0e}')
rows = []
for p in (1e3, 1e4, 1e6):
    e = np.array([virtual(noisy(image, p, k)) / physical - 1 for k in range(50)])
    rows += [dict(photons_per_pixel=p, m=m, n=n, physical=a, rms_relative_error=b) for (m, n), a, b in zip(ports, physical, np.sqrt((e**2).mean(0)))]
P = pd.DataFrame(rows)
save(P, 'port_powers.csv', index=False)
print(P.groupby('photons_per_pixel').rms_relative_error.agg(['median', 'max']).to_string(float_format='%.4f'))

# ---------------------------------------------------------------- 2. photon number for a 10% error caused by shot noise alone
objects = {'letters': obj}
for i in (1, 2, 3):
    a = np.array(Image.open(DATA / 'objects' / f'cell_{i}.png').convert('L').resize((170, 170), Image.LANCZOS), float)
    objects[f'cell {i}'] = np.pad((a - a.min()) / (a.max() - a.min()), 65)
rows = []
for name, o in objects.items():
    B = G @ o @ G.T
    B /= B.max()
    for M in range(4, 26, 2):
        T = vms_matrix(M, S, x, u)
        rows.append(dict(object=name, M=M, photons_per_sigma2=((T**2) @ B @ (T**2).T).sum() / ((T @ B @ T.T)**2).sum() / .1**2 * S**2))
Q = pd.DataFrame(rows)
save(Q, 'photon_rule_fit.csv', index=False)
q = Q[(Q.M >= 8) & (Q.M <= 20)]
a, b = np.polyfit(q.M, np.log10(q.photons_per_sigma2), 1)
print(f'log10(N) = {a:.3f} M {b:+.3f}, factor per additional mode {10**a:.1f}')

# ---------------------------------------------------------------- 3. test on twelve new objects
rng = np.random.default_rng(11)
Y, X = np.mgrid[:300, :300] - 149.5


def new_object(k):
    """Four to eight random rectangles, ellipses or lines."""
    f = np.zeros((300, 300))
    for _ in range(rng.integers(4, 9)):
        cx, cy = rng.uniform(-85, 85, 2)
        th = rng.uniform(0, np.pi)
        a, b = (X - cx) * np.cos(th) + (Y - cy) * np.sin(th), -(X - cx) * np.sin(th) + (Y - cy) * np.cos(th)
        w, h = rng.uniform(12, 45, 2)
        level = rng.uniform(.4, 1)
        shape = [(np.abs(a) < w / 2) & (np.abs(b) < h), (a / w)**2 + (b / h)**2 < .5, (np.abs(a) < 5) & (np.abs(b) < 60)][k % 3]
        f = np.maximum(f, level * shape)
    return f / f.max()


F, T, rows = GaussianBlur(S, 300), {M: vms_matrix(M, S, u, u) for M in range(3, 26)}, []
for k in range(12):
    o = new_object(k)
    y0 = F.G @ o @ F.G.T
    psnr = lambda r: -10 * np.log10(((np.clip(r, 0, None) - o)**2).mean())
    for p in (1e3, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14):
        Y8 = [noisy(y0, p, 100 * seed + k) for seed in range(8)]                    # mean PSNR over eight noise realizations
        v = {M: np.mean([psnr(t @ y @ t.T) for y in Y8]) for M, t in T.items()}
        best, rule = max(v, key=v.get), int(np.clip(round((np.log10(p * S * S) + .582) / .885), 3, 25))
        rows.append(dict(object=k + 1, photons_per_sigma2=p * S * S, best_M=best, rule_M=rule, psnr_direct=np.mean([psnr(y) for y in Y8]), psnr_best=v[best], psnr_rule=v[rule]))
D = pd.DataFrame(rows)
D['loss'] = D.psnr_best - D.psnr_rule
save(D, 'photon_rule_test.csv', index=False)
print(f'{len(D)} cases: at most one mode off in {100 * ((D.best_M - D.rule_M).abs() <= 1).mean():.0f}%, loss of PSNR {D.loss.median():.2f} dB (median), {D.loss.max():.1f} dB (largest)')
