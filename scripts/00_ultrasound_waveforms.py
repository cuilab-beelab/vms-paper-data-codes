"""From the recorded ultrasound waveforms to a C-scan map, for one scan (1.2 mm, scan 1, shown in Fig. 2f,g).

The oscilloscope averages 32 waveforms at each scan position. The averaged waveforms are stored as an array with the
scan positions along the first two axes and the time along the third axis. The value of the map at one position is the
maximum of the envelope of the waveform. All maps in data/ultrasound_cscan were obtained in this way.
"""
import _path  # noqa: F401
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert

from vms.data import DATA, ultrasound_maps

m = loadmat(DATA / 'ultrasound_waveforms' / '1.2_1.mat')
waveforms, t = m['waveforms'].astype(float), m['t'].ravel()       # (81, 81, 1000), time in seconds
print(f'{waveforms.shape[0]} x {waveforms.shape[1]} positions, {len(t)} samples, {1e-6 / np.diff(t).mean():.0f} MHz sampling')

envelope = np.abs(hilbert(waveforms, axis=-1))                    # magnitude of the analytic signal
c_scan = envelope.max(-1)
print(f'echo of the plate at {1e6 * t[int(np.median(envelope.argmax(-1)))]:.2f} us')

published = ultrasound_maps()[1.2, 1]
print(f'largest relative difference from data/ultrasound_cscan/1.2_1.xlsx: {np.abs(c_scan - published).max() / published.max():.1e}')
