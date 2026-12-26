"""Measured image of the CU pattern (Fig. 4, Table S4). Writes table_S4.csv, cu_pattern_parameters.csv and cu_pattern_images.npz."""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from networks.inference import direct_network, vms_networks
from vms.data import TABLES, cu_pattern, save
from vms.deconvolution import KernelBlur, run
from vms.metrics import clip01, metrics
from vms.modes import soft_disc

in_focus, defocused = cu_pattern()
rim = np.median(np.r_[defocused[:6].ravel(), defocused[-6:].ravel(), defocused[:, :6].ravel(), defocused[:, -6:].ravel()])
direct = defocused - rim
view = (in_focus - in_focus.min()) / (in_focus.max() - in_focus.min())
truth = (view > .5).astype(float)

# ---- blur between the in-focus and the defocused image: a disc with a soft edge
f = np.fft.fftfreq(120)
FX, FY = np.meshgrid(f, f)
pad = np.zeros((120, 120))
pad[30:90, 30:90] = in_focus - np.median(in_focus)
FO = np.fft.fft2(pad)


def blurred(p):
    H = KernelBlur(soft_disc(p[4], abs(p[5])), 60).H * np.exp(-2j * np.pi * (FX * p[2] + FY * p[3]))
    return p[0] + p[1] * np.real(np.fft.ifft2(FO * H))[30:90, 30:90]


p = least_squares(lambda q: (blurred(q) - defocused).ravel(), [.05, 1.5, 0, 0, 7., 1.5]).x
radius, edge = p[4], abs(p[5])
print(f'measured blur: disc of radius {radius:.2f} pixels with an edge of {edge:.2f} pixels')

# ---- reconstructions, parameters tuned for the highest PSNR
F, y = KernelBlur(soft_disc(radius, edge), 60), direct / direct.max()
psnr = lambda r: metrics(clip01(r), truth)['PSNR'] if r.max() > 0 else -9
R = {'Direct image': direct, 'VMS': vms_networks(defocused), 'Network alone': direct_network(defocused)}
best = {}
c = max(np.logspace(-6, 1, 85), key=lambda c: psnr(F.wiener(direct, c)))
R['Wiener'], best['Wiener'] = F.wiener(direct, c), (c, 1)
STEPS = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 200, 500, 1000, 2000, 4000)
for k, grid in (('RL', (0, .002, .01, .02, .03, .04, .06, .1, .2)), ('ISTA', (1e-4, 1e-3, 3e-3, .01, .02, .03, .04, .06, .08, .1, .2)),
                ('FISTA', (1e-4, 1e-3, 3e-3, .01, .02, .03, .04, .06, .08, .1, .2)), ('TV', (1e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, .01, .02, .05, .1))):
    q = max(((psnr(v), lam, i, v) for lam in grid for i, v in run(k, F, y, lam, STEPS).items()), key=lambda a: a[0])
    R[k], best[k] = q[3], q[1:3]
T = pd.DataFrame({k: metrics(clip01(v), truth) for k, v in R.items()}).T
save(T, 'table_S4.csv', index_label='method')
save(pd.DataFrame(best, index=['parameter', 'iterations']).T, 'cu_pattern_parameters.csv', index_label='method')
np.savez_compressed(TABLES / 'cu_pattern_images.npz', in_focus=view, **{k.replace(' ', '_'): v for k, v in R.items()})
print(T.round(2).to_string())
print(best)
