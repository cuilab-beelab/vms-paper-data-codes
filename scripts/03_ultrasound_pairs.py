"""Reconstruction of the measured ultrasound pairs (Fig. 2f-h) and test of the linear forward model.

Writes ultrasound_pairs.csv, ultrasound_forward_model.csv and ultrasound_pairs_images.npz.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from vms.data import TABLES, save, ultrasound_maps
from vms.metrics import DIP, dip_contrast
from vms.modes import MeasuredResponse

H = .05                                       # mm, scan step
HOLE = .5                                     # mm, radius of the holes
X = np.arange(-1.6, 1.601, .025)              # points of the reconstruction (mm)
M, WIDTH, CUTOFF, BLUR = 6, .4, .03, .51      # modes per axis, basis width (mm), cutoff, blur width (mm)
maps = ultrasound_maps()

g = np.arange(-80, 81) * H
XX, YY = np.meshgrid(g, g)


def two_holes(D, x0, y0, th, sx, sy):
    """Echo missing at two holes at the distance D (union of two discs), blurred by the beam."""
    disc = lambda x, y: np.clip((HOLE - np.hypot(XX - x, YY - y)) / H + .5, 0, 1)
    dx, dy = D / 2 * np.cos(th), D / 2 * np.sin(th)
    o = np.maximum(disc(x0 - dx, y0 - dy), disc(x0 + dx, y0 + dy))
    return gaussian_filter(o, [sy / H, sx / H])[40:121, 40:121]


def invert(a):
    """Signal drop relative to the plate level (plane through the rim of the map), and its centroid."""
    y, x = np.mgrid[:81, :81]
    rim = np.hypot(x - 40, y - 40) > 38
    k = np.linalg.lstsq(np.c_[np.ones(rim.sum()), x[rim] - 40, y[rim] - 40], a[rim], rcond=None)[0]
    v = k[0] + k[1] * (x - 40) + k[2] * (y - 40) - a
    s = gaussian_filter(v, 1)
    w = np.clip(s - .4 * s.max(), 0, None)
    return v / s.max(), (w * x).sum() / w.sum(), (w * y).sum() / w.sum()


# ---- response of one hole
f = np.arange(-160, 161) * .025
FX, FY = np.meshgrid(f, f)
one = gaussian_filter(np.clip((HOLE - np.hypot(FX, FY)) / .025 + .5, 0, 1), BLUR / .025)
hole = lambda r: np.interp(r, f[160:], one[160, 160:])
print(f'FWHM of the response of one hole: {2 * np.interp(-one.max() / 2, -one[160, 160:], f[160:]):.2f} mm')

resp = MeasuredResponse(M, WIDTH, hole, 120, H)
mid, rows, keep, pose = len(X) // 2, [], {}, {}
for (D, k), a in maps.items():
    v, cx, cy = invert(a)
    fit = min((least_squares(lambda p: (p[0] * two_holes(p[4], p[2], p[3], p[5], p[6], p[7]) + p[1] - v).ravel(),
                             [1.5, 0, (cx - 40) * H, (cy - 40) * H, max(D, .3), th, .45, .45],
                             x_scale=[1, .1, .1, .1, .2, .3, .1, .1]) for th in (0, 1.57)), key=lambda q: q.cost)
    pose[D, k] = fit.x[[2, 3, 5]]
    v = v - fit.x[1]
    rec = resp.reconstruct(resp.coefficients(v, cx, cy), CUTOFF, X, X)
    yy, xx = cy + np.repeat(np.arange(-3, 4), len(X)), np.tile(cx + X / H, 7)
    direct = map_coordinates(v, [yy, xx], order=1).reshape(7, -1).mean(0)
    profile = rec[mid - 6:mid + 7].mean(0)
    rows.append(dict(separation_mm=D, scan=k, dip_direct=dip_contrast(direct, X)[0], dip_vms=dip_contrast(np.clip(profile, 0, None), X)[0],
                     peak_distance_mm=dip_contrast(profile, X)[1]))
    if k == 1:
        keep.update({f'direct_{D}': v, f'center_{D}': np.array([cx, cy]), f'vms_{D}': rec, f'profile_{D}': direct})
T = pd.DataFrame(rows)
save(T, 'ultrasound_pairs.csv', index=False)
np.savez_compressed(TABLES / 'ultrasound_pairs_images.npz', x_mm=X, step_mm=H, **keep)
print(T.groupby('separation_mm')[['dip_direct', 'dip_vms', 'peak_distance_mm']].agg(['mean', 'std']).round(3).to_string())
print('separations with a dip contrast above 26.4%:', [D for D, q in T.groupby('separation_mm').dip_vms.mean().items() if D > 1 and q >= DIP])

# ---- one linear model for all separations: amplitude against squared amplitude
y, x = np.mgrid[:81, :81] - 40.
rim = np.hypot(x, y) > 38
A = np.c_[np.ones(rim.sum()), x[rim], y[rim]]
out = []
for name, power in (('amplitude', 1), ('squared amplitude', 2)):
    keys, start, data = [k for k in maps if k[1] == 1], [], []
    for k in keys:
        a = maps[k]**power
        c = np.linalg.lstsq(A, a[rim], rcond=None)[0]
        data.append(a / c[0])
        start += [1, c[1] / c[0], c[2] / c[0], *pose[k]]

    def residual(q):
        r = []
        for i, k in enumerate(keys):
            c0, c1, c2, x0, y0, th = q[2 + 6 * i:8 + 6 * i]
            r.append((c0 + c1 * x + c2 * y - q[0] * two_holes(k[0], x0, y0, th, q[1], q[1]) - data[i]).ravel())
        return np.concatenate(r)

    s = least_squares(residual, [.7, .5] + start, x_scale=[.1, .1] + [1, .01, .01, .1, .1, .3] * len(keys), max_nfev=12)
    drop = np.mean([1 - d.min() for d in data])
    out.append(dict(model='linear in the ' + name, blur_width_mm=s.x[1], amplitude=s.x[0], rms_residual_over_drop=residual(s.x).std() / drop))
R = pd.DataFrame(out)
save(R, 'ultrasound_forward_model.csv', index=False)
print(R.round(3).to_string(index=False))
