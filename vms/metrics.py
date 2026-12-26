"""Image metrics and the dip contrast used in the paper."""
import numpy as np
from scipy.ndimage import uniform_filter


def ssim(a, b, data_range=1., w=7):
    uf = lambda z: uniform_filter(z, w)
    n = w * w
    c = n / (n - 1.)
    ma, mb = uf(a), uf(b)
    va, vb, vab = c * (uf(a * a) - ma * ma), c * (uf(b * b) - mb * mb), c * (uf(a * b) - ma * mb)
    c1, c2 = (.01 * data_range)**2, (.03 * data_range)**2
    S = ((2 * ma * mb + c1) * (2 * vab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    p = (w - 1) // 2
    return S[p:-p, p:-p].mean()


def metrics(image, reference):
    """PSNR (dB), SSIM, relative squared error (RSE) and correlation coefficient (RSP)."""
    d = image - reference
    return dict(PSNR=-10 * np.log10((d**2).mean()), SSIM=ssim(reference, image),
                RSE=np.linalg.norm(d) / np.linalg.norm(reference),
                RSP=np.corrcoef(reference.ravel(), image.ravel())[0, 1])


def clip01(r):
    """Set negative values to zero and scale the maximum to one."""
    r = np.clip(r, 0, None)
    return r / r.max()


def dip_contrast(p, x):
    """Dip contrast (mean peak - valley) / mean peak of a profile p(x) and the distance of its two peaks."""
    i0 = np.argmin(abs(x))
    L, R = np.argmax(p[:i0 + 1]), i0 + np.argmax(p[i0:])
    P = (p[L] + p[R]) / 2
    return (P - p[L:R + 1].min()) / P, abs(x[R] - x[L])


DIP = .264     # Rayleigh dip
