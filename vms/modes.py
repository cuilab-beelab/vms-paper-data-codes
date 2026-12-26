"""Hermite-Gaussian mode analysis of recorded images.

Notation of the paper: a Gaussian point spread function (PSF) of width s, image modes Phi_mn of width s,
and a reconstruction on Gauss-Hermite functions of width sqrt(2) s.
"""
import functools

import mpmath as mp
import numpy as np
from numpy.fft import fft2, ifft2, ifftshift
from scipy.special import erfc

mp.mp.dps = 60


@functools.lru_cache(None)
def algebra(M):
    """Matrix from image coefficients (width s) to object coefficients (width sqrt(2) s), Eq. (10)."""
    A = mp.matrix(M, M)
    r2 = mp.sqrt(2)
    norm = lambda k, b: 1 / mp.sqrt(mp.mpf(2)**k * mp.sqrt(mp.pi) * mp.factorial(k) * b)
    for m in range(M):
        for j in range(m // 2 + 1):
            k = m - 2 * j
            c = (-1)**j * mp.factorial(m) * mp.mpf(2)**k / (mp.factorial(j) * mp.factorial(k))
            A[m, k] = norm(m, r2) * c / (r2**k) / (norm(k, 1) / r2)
    return np.array(A.tolist(), float)


def basis(y, b, M):
    """First M orthonormal Gauss-Hermite functions of width b at the points y (stable recurrence)."""
    z = np.asarray(y, float) / b
    H = np.zeros((M, z.size))
    H[0] = np.exp(-z * z / 2) / np.sqrt(np.sqrt(np.pi) * b)
    if M > 1:
        H[1] = np.sqrt(2) * z * H[0]
    for k in range(2, M):
        H[k] = np.sqrt(2 / k) * z * H[k - 1] - np.sqrt((k - 1) / k) * H[k - 2]
    return H


def vms_matrix(M, s, x, u):
    """1D virtual mode sorting matrix T: the reconstruction is T @ image @ T.T.

    M: modes per axis, s: PSF width in pixels, x: camera pixels, u: points of the reconstruction.
    """
    return (basis(np.asarray(u) / s, np.sqrt(2), M).T @ algebra(M) @ basis(np.asarray(x) / s, 1., M)) / s


def pms_matrix(M, s, u):
    """1D matrix of a noiseless physical mode sorter: object -> coefficients -> object."""
    b = basis(np.asarray(u) / s, np.sqrt(2), M)
    return b.T @ b / s


def blur_matrix(s, x, u):
    """1D Gaussian blur from object points u to camera pixels x."""
    return np.exp(-(np.asarray(x)[:, None] - np.asarray(u)[None])**2 / (2 * s * s)) / (np.sqrt(2 * np.pi) * s)


def windowed_matrix(M, s, w, x, u, step):
    """1D matrix for overlapping Gaussian-tapered windows of width w (Methods, large images)."""
    c = w * w / (s * s + w * w)
    s1 = s * np.sqrt(c)
    num, den = np.zeros((len(u), len(x))), np.zeros(len(u))
    for c0 in np.arange(u[0] - 2 * w, u[-1] + 2 * w + step, step):
        g = np.exp(-(u - c0)**2 / 2 / (s * s + w * w))
        T = np.sqrt(c) * vms_matrix(M, s1, x - c0, c * (u - c0)) * np.exp(-(x - c0)**2 / 2 / w / w)[None]
        num += g[:, None] * T
        den += g * g
    return num / den[:, None]


def soft_disc(R, e):
    """Radial profile of a disc of radius R with a soft edge e."""
    return lambda r: .5 * erfc((r - R) / np.sqrt(2) / e)


class MeasuredResponse:
    """Reconstruction with a measured radial response instead of a Gaussian PSF, Eq. (13)."""

    def __init__(self, M, s, kernel, half, pitch):
        """kernel: radial profile, half: half size of the calculation grid in pixels, pitch: pixel size."""
        self.M, self.s, self.h = M, s, pitch
        g = np.arange(-half, half) * pitch
        X, Y = np.meshgrid(g, g)
        K = kernel(np.hypot(X, Y))
        FK = fft2(ifftshift(K / K.sum()))
        o, im = basis(g / s, np.sqrt(2), M) / np.sqrt(s), basis(g / s, 1., M) / np.sqrt(s)
        P = np.zeros((M * M, M * M))
        for a in range(M):
            for b in range(M):
                P[:, a * M + b] = (im @ np.real(ifft2(fft2(np.outer(o[a], o[b])) * FK)) @ im.T).ravel() * pitch**2
        self.U, self.S, self.V = np.linalg.svd(P)

    def coefficients(self, image, cx, cy):
        """Virtual mode coefficients of an image with its center at pixel (cx, cy)."""
        n = image.shape
        hx = basis((np.arange(n[1]) - cx) * self.h / self.s, 1., self.M) / np.sqrt(self.s)
        hy = basis((np.arange(n[0]) - cy) * self.h / self.s, 1., self.M) / np.sqrt(self.s)
        return (hy @ image @ hx.T).ravel() * self.h**2

    def reconstruct(self, J, cutoff, ux, uy):
        """Object at the points (ux, uy). Singular values below cutoff * largest are left out."""
        f = np.where(self.S > cutoff * self.S[0], 1 / self.S, 0)
        c = (self.V.T @ (f * (self.U.T @ J))).reshape(self.M, self.M)
        bx = basis(np.asarray(ux) / self.s, np.sqrt(2), self.M) / np.sqrt(self.s)
        by = basis(np.asarray(uy) / self.s, np.sqrt(2), self.M) / np.sqrt(self.s)
        return by.T @ c @ bx
