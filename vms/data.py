"""Paths, length scales and loaders. All lengths are in micrometers on the sample (optics) or millimeters (ultrasound)."""
import json
import pathlib
import re

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, TABLES, FIGURES = ROOT / 'data', ROOT / 'results' / 'tables', ROOT / 'results' / 'figures'
Image.MAX_IMAGE_PIXELS = None

# ---- optical length scale
CAMERA_PIXEL = 1.335            # um, pixel pitch of the camera
MAGNIFICATION = 10 * 0.5        # 10x objective lens and 0.5x camera adapter
RESAMPLING = 0.92646            # camera pixels per pixel of the stored images
UM = CAMERA_PIXEL / MAGNIFICATION * RESAMPLING       # um on the sample per pixel of the stored images
LAYOUT = 916.2 * UM / 1000      # sample length / layout length (0.227)
LABELS = [round(.05 + .01 * k, 2) for k in range(20)]         # separations of the pattern layout (mm)
SEPARATION = {g: g * 1000 * LAYOUT for g in LABELS}           # separations on the sample (um), 11 to 54
RELIABLE = 22                   # um, separations above this value are used for the readouts (Fig. S2)

# ---- measured response of the defocused microscope: a disc with a soft edge (um)
DISC_RADIUS, DISC_EDGE = 107.3 * LAYOUT, 27.8 * LAYOUT

_camera = json.load(open(DATA / 'optical_pairs' / 'camera_images.json'))


def _part(k):
    r, c = divmod(k, 5)
    return (0 if r < 2 else 2) + (0 if c < 2 else 1)


def is_first(k, i):
    """True if file i is the first one that contains this camera image of separation number k (0-19)."""
    return any(i == min(g) for g in list(_camera['parts'].values())[_part(k)])


def optical_file(i):
    return np.array(Image.open(DATA / 'optical_pairs' / f'{i}.png').convert('L'), float)


def optical_tiles(registered=False, binning=1):
    """Yield (label in mm, file number, image) for every separation and independent camera image."""
    for i in range(1, 11):
        a = optical_file(i)
        if registered:
            a = np.roll(a, tuple(_camera['registration_shift_pixels'][str(i)]), axis=(0, 1))
        for k, g in enumerate(LABELS):
            if not is_first(k, i):
                continue
            r, c = divmod(k, 5)
            t = a[900 * r:900 * (r + 1), 900 * c:900 * (c + 1)]
            if binning > 1:
                n = 900 // binning
                t = t.reshape(n, binning, n, binning).mean((1, 3))
            yield g, i, t


def ultrasound_maps():
    """{(separation in mm, scan number): C-scan map}, 0.05 mm scan step, first 81 x 81 points."""
    out = {}
    for f in sorted((DATA / 'ultrasound_cscan').glob('*.xlsx')):
        g, k = re.match(r'([\d.]+)_(\d+)', f.name).groups()
        out[float(g), int(k)] = pd.read_excel(f, header=None).values.astype(float)[:81, :81]
    return out


# ---- objects of the simulations
def _grey(name, channel=None):
    im = Image.open(DATA / 'objects' / name)
    a = np.array(im.convert('L'), float) if channel is None else np.array(im.convert('RGB'), float)[:, :, channel]
    return (a - a.min()) / (a.max() - a.min())


def letters():
    return (_grey('CU_letters_300.png') > .5).astype(float)


def seal():
    return (_grey('CU_seal_200.jpg', 0) > .667).astype(float)


def cell(i):
    return _grey(f'cell_{i}.png')


def cu_pattern():
    """Measured in-focus and defocused images of the CU pattern (60 x 60)."""
    return [pd.read_excel(DATA / 'CU_pattern' / f, header=None).values.astype(float) for f in ('in_focus.xlsx', 'defocused.xlsx')]


def noisy(image, photons, seed):
    """Poisson noise at the given peak photon number per pixel, same scale as the input.

    The expected numbers are rounded to 1e-12 of the peak, so that the realizations do not depend on the computer.
    """
    pk = image.max()
    mean = np.round(image / pk, 12) * photons
    return np.random.default_rng(seed).poisson(np.clip(mean, 0, None)) / photons * pk


def save(table, name, **kw):
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / name, **kw)
