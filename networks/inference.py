"""Inference with the trained denoising networks of Fig. 4 (NumPy only, PyTorch is not needed).

vms_network_1 maps the defocused image to the mode reconstruction with 20x20 modes, vms_network_2 refines this result.
direct_network maps the defocused image directly to the object.
"""
import io
import pathlib
import zipfile

import numpy as np
from scipy.ndimage import correlate
from skimage.transform import resize

WEIGHTS = pathlib.Path(__file__).with_name('weights')
CHANNELS = [(1, 32), (32, 64), (64, 128), (128, 64), (64, 32), (32, 1)]        # six 3x3 convolutions


def load(name):
    """Read the raw float32 tensors of a PyTorch state dictionary by position."""
    z = zipfile.ZipFile(io.BytesIO((WEIGHTS / name).read_bytes()))
    raw = {int(n.split('/')[-1]): z.read(n) for n in z.namelist() if '/data/' in n and n.split('/')[-1].isdigit()}
    layers = []
    for i, (a, b) in enumerate(CHANNELS):
        w, c = np.frombuffer(raw[2 * i], '<f4').astype(float), np.frombuffer(raw[2 * i + 1], '<f4').astype(float)
        layers.append((w.reshape(b, a, 3, 3), c))
    return layers


def forward(layers, image):
    x = image[None]
    for i, (w, b) in enumerate(layers):
        x = np.array([sum(correlate(x[k], w[o, k], mode='constant') for k in range(w.shape[1])) + b[o] for o in range(len(b))])
        x = np.maximum(x, 0) if i < len(layers) - 1 else 1 / (1 + np.exp(-x))
    return x[0]


def _input(image):
    unit = lambda a: (a - a.min()) / (a.max() - a.min())
    return unit(resize(unit(resize(unit(image), (100, 100), anti_aliasing=True)), (60, 60), anti_aliasing=True))


def vms_networks(image):
    return forward(load('vms_network_2.pth'), forward(load('vms_network_1.pth'), _input(image)))


def direct_network(image):
    return forward(load('direct_network.pth'), _input(image))
