"""Benchmark on the CU letters: all methods on the same noisy images (Fig. 3a-j, o-u, Table S3) and the
photon dependence of virtual mode sorting (Fig. S9a, b).

Default: uses the tuned parameters listed below (Supplementary Section S8). With --tune, the parameters are searched
again for the highest PSNR (letters_parameter_search.csv). Writes table_S3.csv, letters_all_runs.csv, letters_photons.csv,
letters_spectra.csv and letters_images.npz.
"""
import argparse

import _path  # noqa: F401
import numpy as np
import pandas as pd
from numpy.fft import fft2, fftfreq, fftshift

from vms.data import TABLES, letters, noisy, save
from vms.deconvolution import GaussianBlur, run
from vms.metrics import clip01, metrics
from vms.modes import pms_matrix, vms_matrix

S, N, PEAK, SEEDS = 24.9, 300, 1e18, 8              # PSF width (pixels), image size, peak photons per pixel, realizations
PARAMETERS = {'Wiener': 4.2e-19, 'RL': (3e-3, 4000), 'ISTA': (1e-6, 600), 'FISTA': (1e-5, 4000), 'TV': (1e-5, 4000)}
GRID = {'RL': (0, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2), 'ISTA': (1e-6, 1e-4, 1e-3, 3e-3, 1e-2),
        'FISTA': (1e-6, 1e-5, 1e-4, 1e-3, 3e-3), 'TV': (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 4e-3)}
STEPS = (50, 100, 200, 300, 600, 1000, 1500, 2000, 3000, 4000)
LEVELS = (1e3, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16, 1e18)

arg = argparse.ArgumentParser()
arg.add_argument('--tune', action='store_true', help='search the parameters of all methods again')
arg = arg.parse_args()

obj, F, u = letters(), GaussianBlur(S, N), np.arange(N) - (N - 1) / 2
blurred = F.G @ obj @ F.G.T
image = lambda photons, seed: noisy(blurred, photons, 1000 * seed + int(round(10 * np.log10(photons))))
psnr = lambda r: metrics(clip01(r), obj)['PSNR']
T = {M: vms_matrix(M, S, u, u) for M in range(3, 26)}

y0 = image(PEAK, 0)
if arg.tune:
    Y = [image(PEAK, seed) for seed in range(SEEDS)]
    PARAMETERS['Wiener'] = max(np.logspace(-22, 0, 177), key=lambda c: np.mean([psnr(F.wiener(y, c)) for y in Y]))
    print(f"Wiener {PARAMETERS['Wiener']:.1e}")
    search = []
    for k in GRID:
        found = [(psnr(v), lam, i) for lam in GRID[k] for i, v in run(k, F, y0, lam, STEPS).items()]
        search += [dict(method=k, parameter=lam, iterations=i, PSNR=q) for q, lam, i in found]
        best = max(found)
        PARAMETERS[k] = best[1:]
        print(k, PARAMETERS[k], f'{best[0]:.2f} dB', flush=True)
    search += [dict(method='Wiener', parameter=c, iterations=1, PSNR=psnr(F.wiener(y0, c))) for c in np.logspace(-22, 0, 45)]
    save(pd.DataFrame(search), 'letters_parameter_search.csv', index=False)
wiener = PARAMETERS.pop('Wiener')

# ---------------------------------------------------------------- Table S3
rows, first = [], {}
for M in (20, 35):
    P = pms_matrix(M, S, u)
    v = P @ obj @ P.T
    rows.append(dict(method=f'PMS {M}x{M}', seed=0, **metrics(clip01(v), obj)))
    if M == 20:
        first['PMS 20x20'] = v
for seed in range(SEEDS):
    y = image(PEAK, seed)
    R = {'Direct': y, 'VMS 20x20': T[20] @ y @ T[20].T, 'Wiener': F.wiener(y, wiener)}
    for k, (lam, it) in PARAMETERS.items():
        R[k] = run(k, F, y, lam, (it,))[it]
    for k, v in R.items():
        rows.append(dict(method=k, seed=seed, **metrics(clip01(v), obj)))
        if k in ('VMS 20x20', 'Wiener'):
            rows.append(dict(method=k + ', unclipped', seed=seed, **metrics(v / v.max(), obj)))
    if seed == 0:
        first.update(R)
    print('realization', seed + 1, 'done', flush=True)
runs = pd.DataFrame(rows)
save(runs, 'letters_all_runs.csv', index=False)
order = ['Direct', 'VMS 20x20', 'VMS 20x20, unclipped', 'Wiener', 'Wiener, unclipped', 'RL', 'ISTA', 'FISTA', 'TV', 'PMS 20x20', 'PMS 35x35']
S3 = runs.groupby('method')[['PSNR', 'SSIM', 'RSE', 'RSP']].agg(['mean', 'std']).loc[order]
S3.columns = [f'{a}_{b}' for a, b in S3.columns]
save(S3, 'table_S3.csv')
print(S3.round(3).to_string())
np.savez_compressed(TABLES / 'letters_images.npz', object=obj, **{k.replace(' ', '_'): v.astype(np.float32) for k, v in first.items()})

# ---------------------------------------------------------------- radially averaged spectra (Fig. 3s-u)
fr = np.hypot(*np.meshgrid(fftshift(fftfreq(N)), fftshift(fftfreq(N)))) * S
bins = np.arange(0, 1.55, .1 / 1.5)
ring = np.digitize(fr, bins)
spectrum = lambda a: fftshift(fft2(a - a.mean()))
FO, rows = spectrum(obj), []
for k in ['object', *first]:
    A = spectrum(obj if k == 'object' else first[k])
    for j in range(2, len(bins)):
        q = ring == j
        rows.append(dict(method=k, frequency=(bins[j] + bins[j - 1]) / 2, power=(np.abs(A[q])**2).mean(),
                         amplitude_ratio=np.abs(A[q]).mean() / np.abs(FO[q]).mean(), error=np.abs(A[q] - FO[q]).mean() / np.abs(FO[q]).mean()))
SP = pd.DataFrame(rows)
save(SP, 'letters_spectra.csv', index=False)
print(SP.pivot(index='frequency', columns='method', values='error').iloc[:12].round(2).to_string())

# ---------------------------------------------------------------- photon dependence (Fig. S9a, b)
rows = []
for p in LEVELS:
    y = image(p, 0)
    best = max(T, key=lambda M: psnr(T[M] @ y @ T[M].T))
    for seed in range(SEEDS):
        y = image(p, seed)
        for k, v in (('Direct', y), ('VMS 20x20', T[20] @ y @ T[20].T), ('VMS, best M', T[best] @ y @ T[best].T)):
            rows.append(dict(photons_per_sigma2=p * S * S, method=k, best_M=best, seed=seed, PSNR=psnr(v)))
PH = pd.DataFrame(rows)
save(PH, 'letters_photons.csv', index=False)
print(PH.pivot_table(index=['photons_per_sigma2', 'best_M'], columns='method', values='PSNR').round(2).to_string())
