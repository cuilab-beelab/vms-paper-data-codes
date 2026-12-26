"""Deconvolution baselines: Wiener filter, Richardson-Lucy (RL), ISTA, FISTA and total variation (TV).

A forward model provides A(f), At(r) and grad(z, y) = At(A(z) - y).
"""
import ctypes
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
from numpy.fft import fft2, ifft2, ifftshift

from .modes import blur_matrix


class GaussianBlur:
    """Separable Gaussian blur of an n x n object. The camera field extends beyond the object by a margin (pixels).

    Without a margin, the light that leaves the field is lost, as at the true border of an image.
    """

    def __init__(self, s, n, margin=0):
        self.margin = margin
        self.G = blur_matrix(s, np.arange(-margin, n + margin), np.arange(n))
        self.U, self.S, self.Vt = np.linalg.svd(self.G, full_matrices=False)
        r = int((self.S > 1e-15 * self.S[0]).sum())
        self._u, self._s, self._v = self.U[:, :r], self.S[:r], self.Vt[:r]
        self._s2 = np.outer(self._s**2, self._s**2)

    def A(self, f):
        return (self._u * self._s) @ (self._v @ f @ self._v.T) @ (self._u * self._s).T

    def At(self, r):
        return (self._v.T * self._s) @ (self._u.T @ r @ self._u) @ (self._v.T * self._s).T

    def grad(self, z, y):
        if getattr(self, '_y', None) is not y:
            self._y, self._b = y, (self._u.T @ y @ self._u) * np.outer(self._s, self._s)
        return self._v.T @ ((self._v @ z @ self._v.T) * self._s2 - self._b) @ self._v

    def crop(self, y):
        """Part of the camera image that covers the object."""
        m = self.margin
        return y[m:-m, m:-m] if m else y

    def wiener(self, y, lam):
        SS = np.outer(self.S, self.S)
        return self.Vt.T @ ((self.U.T @ y @ self.U) * SS / (SS**2 + lam)) @ self.Vt


class KernelBlur:
    """Blur with a radial kernel on an n x n field, zero outside the field."""

    def __init__(self, kernel, n):
        self.n = n
        g = np.arange(-n, n)
        K = kernel(np.hypot(*np.meshgrid(g, g)))
        self.H = fft2(ifftshift(K / K.sum()))
        self.a, self.b = n // 2, n // 2 + n

    def _embed(self, f):
        p = np.zeros((2 * self.n, 2 * self.n))
        p[self.a:self.b, self.a:self.b] = f
        return fft2(p)

    def A(self, f):
        return np.real(ifft2(self._embed(f) * self.H))[self.a:self.b, self.a:self.b]

    At = A

    def crop(self, y):
        return y

    def grad(self, z, y):
        return self.At(self.A(z) - y)

    def wiener(self, y, lam):
        return np.real(ifft2(self._embed(y) * np.conj(self.H) / (np.abs(self.H)**2 + lam)))[self.a:self.b, self.a:self.b]


def _gradient(f):
    return np.diff(f, axis=0, append=f[-1:]), np.diff(f, axis=1, append=f[:, -1:])


def _divergence(p, q):
    d = np.zeros_like(p)
    d[0], d[1:-1], d[-1] = p[0], p[1:-1] - p[:-2], -p[-2]
    e = np.zeros_like(q)
    e[:, 0], e[:, 1:-1], e[:, -1] = q[:, 0], q[:, 1:-1] - q[:, :-2], -q[:, -2]
    return d + e


def _load_compiled():
    """Compile tv_prox.c if a C compiler is available. Otherwise the slower NumPy version is used."""
    cc = shutil.which('gcc') or shutil.which('cc') or shutil.which('clang')
    if cc is None:
        return None
    out = pathlib.Path(tempfile.mkdtemp()) / 'tv_prox.so'
    src = pathlib.Path(__file__).with_name('tv_prox.c')
    try:
        subprocess.run([cc, '-O3', '-shared', '-fPIC', str(src), '-o', str(out), '-lm'], check=True, capture_output=True)
        lib = ctypes.CDLL(str(out))
    except (OSError, subprocess.CalledProcessError):
        return None
    ptr = np.ctypeslib.ndpointer(np.float64, flags='C')
    lib.prox.argtypes = [ctypes.c_int, ptr, ptr, ptr, ctypes.c_double, ctypes.c_int, ptr]
    return lib


_lib = _load_compiled()


def _tv_prox(v, p, q, lam, steps=8):
    v = np.ascontiguousarray(v)
    if _lib is not None:
        u = np.empty_like(v)
        _lib.prox(v.shape[0], v, p, q, lam, steps, u)
        return u
    for _ in range(steps):
        a, b = _gradient(np.clip(v + lam * _divergence(p, q), 0, None))
        p += a / (8 * lam)
        q += b / (8 * lam)
        m = np.maximum(1, np.sqrt(p * p + q * q))
        p /= m
        q /= m
    return np.clip(v + lam * _divergence(p, q), 0, None)


def richardson_lucy(F, y, lam, checkpoints):
    """RL with a total-variation weight lam. Returns {iteration: image}."""
    y = np.clip(y, 0, None)
    f, one, out = np.full_like(F.crop(y), y.mean()), F.At(np.ones_like(y)), {}
    for i in range(1, max(checkpoints) + 1):
        g = F.At(y / (np.clip(F.A(f), 0, None) + 1e-12))
        if lam:
            a, b = _gradient(f)
            m = np.sqrt(a * a + b * b + 1e-8)
            g = g / np.clip(one - lam * _divergence(a / m, b / m), .2, None)
        else:
            g = g / one
        f = np.clip(f * g, 0, None)
        if i in checkpoints:
            out[i] = f.copy()
    return out


def proximal_gradient(F, y, lam, checkpoints, prior='l1', accelerated=True):
    """ISTA (prior l1, not accelerated), FISTA (prior l1) and TV (prior tv), all with f >= 0."""
    f = np.clip(F.crop(y), 0, None).copy(order='C')
    z, t, out = f.copy(), 1., {}
    p, q = np.zeros_like(f), np.zeros_like(f)
    for i in range(1, max(checkpoints) + 1):
        v = z - F.grad(z, y)
        new = _tv_prox(v, p, q, lam) if prior == 'tv' else np.clip(v - lam, 0, None)
        if accelerated:
            t1 = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z, t = new + (t - 1) / t1 * (new - f), t1
        else:
            z = new
        f = new
        if i in checkpoints:
            out[i] = f.copy()
    return out


def run(method, F, y, lam, checkpoints):
    """Images of RL, ISTA, FISTA or TV at the given numbers of iterations."""
    if method == 'RL':
        return richardson_lucy(F, y, lam, checkpoints)
    return proximal_gradient(F, y, lam, checkpoints, prior='tv' if method == 'TV' else 'l1', accelerated=method != 'ISTA')
