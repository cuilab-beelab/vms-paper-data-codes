"""Two-point readouts of the optical pairs and their Fisher information (Fig. S2).

Readouts of the same recorded images: J20/J00, J10/J00, the central pixel and a ten-parameter maximum-likelihood
(ML) fit with its Cramer-Rao bound (CRB). Writes readouts.csv, readouts_summary.csv and fisher_information.csv.
"""
import time

import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq, least_squares

from vms.data import RELIABLE, SEPARATION, UM, optical_tiles, save

BIN = 3
PX = BIN * UM                                  # um per binned pixel
N = 900 // BIN
Q = np.arange(N) - (N - 1) / 2
U, V = np.meshgrid(Q, Q)


# ---------------------------------------------------------------- virtual coefficients
def modes(c, s):
    z = (Q - c) / s
    e = np.exp(-z * z / 2)
    return np.array([e, 2 * z * e / 2**.5, (4 * z * z - 2) * e / 8**.5])


def J(p, cx, cy, s):
    """J00, J10, J01, J20, J02 for modes of width s centered at (cx, cy)."""
    m = modes(cy, s) @ p @ modes(cx, s).T
    return m[0, 0], m[0, 1], m[1, 0], m[0, 2], m[2, 0]


def center(p, s=55., c=(0., 0.)):
    """Center for which the first-order coefficients vanish."""
    cx, cy = c
    for _ in range(60):
        j = J(p, cx, cy, s)
        dx, dy = 2**.5 * s * j[1] / j[0], 2**.5 * s * j[2] / j[0]
        cx, cy = cx + .7 * dx, cy + .7 * dy
        if abs(dx) + abs(dy) < 1e-6:
            break
    return cx, cy


def separation_j20(p, c, s):
    """Eq. (S3): d = s sqrt(8 sqrt2 J20/J00)."""
    j = J(p, *c, s)
    return s * np.sqrt(8 * 2**.5 * max(j[3] / j[0], 0))


FAR = (np.hypot(U, V) > 105) & (np.maximum(abs(U), abs(V)) < 140)
PLANE = np.c_[np.ones(FAR.sum()), U[FAR], V[FAR]]


def subtract_background(t):
    b = np.linalg.lstsq(PLANE, t[FAR], rcond=None)[0]
    return t - (b[0] + b[1] * U + b[2] * V)


# ---------------------------------------------------------------- maximum-likelihood fit
def model(t):
    b, bx, by, A1, A2, cx, cy, th, D, s = t
    ux, uy = np.cos(th) * D / 2, np.sin(th) * D / 2
    g = lambda x, y: np.exp(-((U - x)**2 + (V - y)**2) / (2 * s * s))
    return b + bx * U / N + by * V / N + A1 * g(cx - ux, cy - uy) + A2 * g(cx + ux, cy + uy)


def ml_fit(im):
    """Separation and its CRB in binned pixels, best of three starting separations."""
    bg = np.median(im)
    amp = im.max() - bg
    w = np.clip(im - bg - .3 * amp, 0, None)
    cx, cy = (U * w).sum() / w.sum(), (V * w).sum() / w.sum()
    lo = [0, -50, -50, 0, 0, cx - 40, cy - 40, -.8, 0, 5]
    hi = [255, 50, 50, 400, 400, cx + 40, cy + 40, .8, 90, 60]
    r = min((least_squares(lambda t: (model(t) - im).ravel(), [bg, 0, 0, amp, amp, cx, cy, 0., D, 18.], bounds=(lo, hi),
                           x_scale='jac', max_nfev=200) for D in (10., 5., 17.)), key=lambda q: q.cost)
    sigma = (model(r.x) - im).std()
    eps = np.maximum(1e-4, 1e-4 * np.abs(r.x))
    G = np.array([((model(r.x + eps * (np.arange(10) == i)) - model(r.x)) / eps[i]).ravel() for i in range(10)]).T
    return r.x[8], np.sqrt((sigma**2 * np.linalg.inv(G.T @ G + 1e-12 * np.eye(10)))[8, 8])


# ---------------------------------------------------------------- scalar readouts of the original Fig. 2b
xs = np.linspace(-1, 1, 900)
XS, YS = np.meshgrid(xs, xs)
W0 = .15
G2 = np.exp(-(XS**2 + YS**2) / (4 * W0**2))
B10 = np.abs(2 * XS / (2**.5 * W0)) * G2


def scalar_readouts(t):
    """|HG10| coefficient and central pixel of a normalized image."""
    unit = lambda a: (a - a.min()) / (a.max() - a.min())

    def shift(a):
        h = np.argwhere(a > .5)
        return np.roll(a, (int(450 - h[:, 0].mean()), int(450 - h[:, 1].mean())), axis=(0, 1))
    p = shift(unit(gaussian_filter(shift(unit(t)), 1.)))
    return (B10 * p).sum(), p[450, 450]


rows, images = [], {}
for g, i, tile in optical_tiles(registered=True):
    im = tile.reshape(N, BIN, N, BIN).mean((1, 3))
    p = subtract_background(im)
    w = np.clip(p - .3 * p.max(), 0, None)
    c = center(p, c=((U * w).sum() / w.sum(), (V * w).sum() / w.sum()))
    width = brentq(lambda s: J(p, *c, s)[4] / J(p, *c, s)[0], 12, 40)       # spot width perpendicular to the pair axis
    d, crb = ml_fit(im)
    a, b = scalar_readouts(tile.astype(np.float32) / 255)
    images[g, i] = p, c
    rows.append(dict(label=g, separation_um=SEPARATION[g], file=i, width_um=width * PX, ml_um=d * PX, crb_um=crb * PX, hg10=a, pixel=b))
T = pd.DataFrame(rows)
s0 = T.width_um.mean() / PX                       # one fixed width for all images
T['j20_um'] = [separation_j20(*images[g, i], s0) * PX for g, i in zip(T.label, T.file)]


def calibrate(col):
    """Quadratic calibration on the readings themselves, from 23 um. Returns separations and the scatter."""
    q = T[T.separation_um > RELIABLE]
    c = np.polyfit(q.separation_um, q[col], 2)
    u = np.linspace(.08, .26, 200) * 1000 * SEPARATION[.05] / 50
    v = np.polyval(c, u)
    o = np.argsort(v)
    T.loc[q.index, col + '_um'] = np.interp(q[col], v[o], u[o])
    h = q.groupby('separation_um')[col].std()
    return h / np.abs(np.polyval(np.polyder(c), h.index))


scatter = pd.DataFrame({'j10_um': calibrate('hg10'), 'pixel_um': calibrate('pixel')})
T = T.sort_values(['separation_um', 'file'])
save(T.drop(columns='label'), 'readouts.csv', index=False)
hi = T[T.separation_um > RELIABLE]
h = hi.groupby('separation_um')
scatter['j20_um'], scatter['ml_um'], scatter['crb_um'], scatter['images'] = h.j20_um.std(), h.ml_um.std(), h.crb_um.mean(), h.size()
save(scatter, 'readouts_summary.csv')
print(f'images {len(T)}, fixed width {s0 * PX:.1f} um')
for k in ('j20_um', 'ml_um'):
    print(f'{k}: rms deviation from the fabricated separation {np.sqrt(((hi[k] - hi.separation_um)**2).mean()):.1f} um')
for k in ('pixel_um', 'j10_um', 'j20_um', 'ml_um', 'crb_um'):
    print(f'{k}: scatter {scatter[k].min():.2f} to {scatter[k].max():.2f} um, rms average {np.sqrt((scatter[k]**2).mean()):.2f} um')

# ---------------------------------------------------------------- Fisher information, Gaussian PSF with s = 1, center known
# The pair lies along x, and the two-dimensional image is pair(x) gauss(y). The second axis carries no information on the
# separation, so the full image has the information of pair(x). The readouts are weighted along y as well, with the mode
# function for the coefficients and with one pixel for the central pixel, which reduces their share.
z = np.arange(-14, 14.0005, .002)
dz = z[1] - z[0]
pair = lambda d: (np.exp(-(z - d / 2)**2 / 2) + np.exp(-(z + d / 2)**2 / 2)) / 2 / np.sqrt(2 * np.pi)
gauss = pair(0)
g0 = np.exp(-z * z / 2)
h1, h2 = np.abs(2 * z) * g0 / np.sqrt(2), (4 * z * z - 2) * g0 / np.sqrt(8)


def fi_image(d, e=1e-4):
    p, q = pair(d), (pair(d + e) - pair(d - e)) / 2 / e
    return (q * q / np.maximum(p, 1e-300)).sum() * dz


def fi_ratio(d, w1, w0, e=1e-3):
    """Ratio of two coefficients with the weights w1(x) g0(y) and w0(x) g0(y)."""
    m = lambda d, w: (pair(d) * w).sum() * dz
    r = m(d, w1) / m(d, w0)
    dr = (m(d + e, w1) / m(d + e, w0) - m(d - e, w1) / m(d - e, w0)) / 2 / e
    along_y = ((gauss * g0).sum() * dz)**2 / ((gauss * g0 * g0).sum() * dz)        # equal to sqrt(3)/2
    return along_y * dr * dr / ((pair(d) * (w1 - r * w0)**2).sum() * dz / m(d, w0)**2)


def fi_pixel(d, width=.1, e=1e-3):
    """Central pixel with a side of width."""
    inside = abs(z) < width / 2
    f = lambda d: (pair(d) * inside).sum() * dz * (gauss * inside).sum() * dz
    return ((f(d + e) - f(d - e)) / 2 / e)**2 / (f(d) * (1 - f(d)))



dd = np.linspace(.05, 5, 100)
S = dd**2 / 16
F = pd.DataFrame(dict(separation=dd, binary_pms=S * np.exp(-S) / (1 - np.exp(-S)), image=[4 * fi_image(d) for d in dd],
                      j20=[4 * fi_ratio(d, h2, g0) for d in dd], j10=[4 * fi_ratio(d, h1, g0) for d in dd], pixel=[4 * fi_pixel(d) for d in dd]))
save(F, 'fisher_information.csv', index=False)
f3 = F[F.separation <= 3.001]
for k in ('j20', 'j10', 'pixel'):
    r = f3[k] / f3.image
    print(f'{k}: {100 * r.min():.2g} to {100 * r.max():.2g}% of the Fisher information of the image up to 3 sigma, bound larger by {1 / np.sqrt(r.max()):.2g} to {1 / np.sqrt(r.min()):.2g}')

# ---------------------------------------------------------------- run time of the two readouts on the same computer
t_ratio, t_fit = [], []
for (g, i), (p, _) in images.items():
    if SEPARATION[g] < RELIABLE:
        continue
    t = time.perf_counter()
    separation_j20(p, center(p), s0)
    t_ratio.append(time.perf_counter() - t)
    c = center(p)
    t = time.perf_counter()
    least_squares(lambda q: (model(q) - p).ravel(), [0, 0, 0, p.max(), p.max(), *c, 0., SEPARATION[g] / PX, 18.], x_scale='jac', max_nfev=200)
    t_fit.append(time.perf_counter() - t)
print(f'run time, median over {len(t_fit)} images: the ratio is {np.median(t_fit) / np.median(t_ratio):.0f} times faster than the fit')
