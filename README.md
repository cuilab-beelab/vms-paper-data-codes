# Virtual mode sorting for resolution enhancement in optical and ultrasound imaging

Code and measured data for the figures of the main text.

## Quick start

```
pip install -r requirements.txt
python run_all.py
```

The scripts can be started from any folder. The results are written to `results/tables` and `results/figures`. Script 10 draws the figures and needs the results of scripts 01 to 09. A C compiler is optional. It speeds up the total-variation method in script 04, which otherwise runs in NumPy with the same result.

## Workflow

| Script | Input | Result | Paper |
|---|---|---|---|
| `00_ultrasound_waveforms.py` | `data/ultrasound_waveforms` | C-scan map from the recorded waveforms of one scan | input of Fig. 2f,g |
| `01_optical_pairs.py` | `data/optical_pairs` | reconstructed optical pairs, dip contrast, peak distance | Fig. 2c-e |
| `02_two_point_readouts.py` | `data/optical_pairs` | separation from two mode coefficients and from a maximum-likelihood fit, Cramér-Rao bound, Fisher information | Fig. S2 |
| `03_ultrasound_pairs.py` | `data/ultrasound_cscan` | reconstructed ultrasound pairs, dip contrast, test of the linear forward model | Fig. 2f-h |
| `04_simulated_letters.py` | `data/objects/CU_letters_300.png` | comparison of all methods, spectra, photon dependence (option `--tune` repeats the parameter search) | Fig. 3a-j and o-u, Table S3, Fig. S9a,b |
| `05_simulated_seal.py` | `data/objects/CU_seal_200.jpg` | reconstruction with overlapping windows | Fig. 3k-n |
| `06_measured_CU_pattern.py` | `data/CU_pattern`, `networks/weights` | measured blur, reconstructions, image-quality metrics | Fig. 4, Table S4 |
| `07_simulated_cells.py` | `data/objects/cell_*.png` | separate tiles and blended windows | Fig. 5 |
| `08_resolution_targets.py` | none | three-bar target, solid squares, width of a point source | Fig. S16, Fig. S9c |
| `09_relation_and_photon_rule.py` | `data/objects` | exact relation between physical ports and virtual coefficients, rule for the number of modes and its test | Eq. (S1), Fig. S9b |
| `10_figures.py` | `results/tables` | figures | `results/figures` |

`vms/` contains the functions for mode sorting, deconvolution, image metrics, data loading and plotting. `networks/` contains the trained networks of Fig. 4 and their evaluation in NumPy.

## Acquisition

`acquisition/run_piston_scan.ipynb` is the notebook that controls the translation stage (Thorlabs LTS300C) and the oscilloscope (Agilent DSO7012B) during a C-scan and stores the waveforms. It needs the instruments and the device drivers of the laboratory (`remotelab`), and the scan range is set in the notebook for each scan. The average over 32 waveforms is done by the oscilloscope.

## Data

**Optical pairs** (`data/optical_pairs/1.png` to `10.png`). Reflected-light images of pairs of metal dots, recorded with a halogen lamp, a 10× objective lens (NA 0.30), a 0.5× camera adapter and a defocus of 100 µm. Each file shows twenty separations in 4 rows and 5 columns of 900 × 900 pixels. One pixel corresponds to 0.247 µm on the sample. The separations are 11.3 to 54.4 µm in steps of 2.27 µm, row by row. Each file is composed of four camera images, one for each part of the sample. `camera_images.json` lists the files that contain the same camera image. The analysis uses each camera image once, which gives 5 to 7 images per separation.

**Ultrasound maps** (`data/ultrasound_cscan/<separation in mm>_<scan>.xlsx`). C-scan maps of pairs of holes with a diameter of 1 mm, scan step 0.05 mm, focused 3.5 MHz transducer. Each point is the maximum of the envelope of the waveform at that position, where the waveform is the average of 32 acquisitions.

**Ultrasound waveforms** (`data/ultrasound_waveforms/1.2_1.mat`). Recorded waveforms of one scan (separation 1.2 mm, scan 1). `waveforms` has 81 × 81 scan positions and 1000 time samples, `t` is the time in seconds. The file can be opened in MATLAB and with `scipy.io.loadmat`.

**CU pattern** (`data/CU_pattern`). Measured in-focus and defocused images (60 × 60 pixels).

**Objects** (`data/objects`). Binary letters and seal of the University of Colorado, and fluorescence images of SUM159 cells, which are used as objects in the simulations of Figs. 3 and 5. In these simulations the whole image is blurred at once, the true border of the image is used, and Poisson noise is added at the stated photon number.

Other data are available from the corresponding author upon request.
