"""Draws the figures from the results of scripts 01 to 09 (results/tables)."""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from vms.data import LABELS, LAYOUT, RELIABLE, SEPARATION, TABLES
from vms.metrics import DIP, clip01
from vms.plotting import BLUE, COLOR, MARKER, RED, image_axes, panel_letter, plt, save

table = lambda name, **k: pd.read_csv(TABLES / name, **k)
arrays = lambda name: np.load(TABLES / name)


# ================================================================ Fig. 2c-h
def pair_images(fig, grid, items, half, load, title, bar, bar_label):
    g, first = grid.subgridspec(2, 5, wspace=.05, hspace=.05), None
    for j, d in enumerate(items):
        for r, (im, extent) in enumerate(load(d)):
            a = fig.add_subplot(g[r, j])
            a.imshow(np.clip(im, 0, None) / im.max(), cmap='inferno', extent=extent, origin='lower', vmin=0, vmax=1)
            a.set(xlim=(-half, half), ylim=(-half, half))
            image_axes(a)
            if r == 0:
                a.set_title(title(d), fontsize=7, pad=2, loc='center')
            if j == 0:
                a.set_ylabel(('Direct', 'VMS')[r], fontsize=7.5, labelpad=2)
                first = first or a
            if j == 0 and r == 1:
                a.plot([-half * .9, -half * .9 + bar], [-half * .86] * 2, c='w', lw=1.6)
                a.text(-half * .9, -half * .8, bar_label, c='w', ha='left', va='bottom', fontsize=7)
    return first


def profile(fig, grid, x, direct, vms, separation, half, label, title):
    a = fig.add_subplot(grid)
    a.plot(x, direct / direct.max(), c=BLUE, lw=1.3, ls=(0, (4, 1.5)))
    a.plot(x, vms / vms.max(), c=RED, lw=1.3)
    a.axhline(0, c='.8', lw=.6, zorder=0)
    for s in (-1, 1):
        a.plot([s * separation / 2] * 2, [-.35, 1.08], c='.6', lw=.7, ls=':', zorder=0)
    a.set(xlim=(-half, half), ylim=(-.35, 1.15), yticks=[0, .5, 1], xlabel=label, title=title)
    a.set_ylabel('Normalized signal', labelpad=1)
    return a


def dips(fig, grid, T, key, label, title):
    a, g = fig.add_subplot(grid), T.groupby(key)
    for c, col, m, name in (('dip_direct', BLUE, 's', 'Direct'), ('dip_vms', RED, 'o', 'VMS')):
        a.errorbar(g[c].mean().index, g[c].mean(), g[c].std(), c=col, marker=m, ms=3.2, lw=1, capsize=1.5, label=name, mfc='w' if m == 's' else col)
    a.axhline(DIP, c='k', lw=.8, ls='--')
    a.set(ylim=(-.06, 1.12), yticks=[0, .25, .5, .75, 1], xlabel=label, title=title)
    a.set_ylabel('Dip contrast', labelpad=1)
    return a


O, U = arrays('optical_pairs_images.npz'), arrays('ultrasound_pairs_images.npz')


def load(A, x, step):
    def f(d):
        im, (cx, cy) = A[f'direct_{d}'], A[f'center_{d}']
        n = im.shape
        return ((im, [(-.5 - cx) * step, (n[1] - .5 - cx) * step, (-.5 - cy) * step, (n[0] - .5 - cy) * step]),
                (A[f'vms_{d}'], [x[0], x[-1], x[0], x[-1]]))
    return f


xo, xu = O['x_um'], U['x_mm']
fig = plt.figure(figsize=(6.4, 4.1))
G = fig.add_gridspec(2, 3, width_ratios=[3.5, 1.25, 1.4], left=.055, right=.985, top=.93, bottom=.105, wspace=.34, hspace=.5)
c = pair_images(fig, G[0, 0], (.06, .10, .14, .18, .22), 240 * LAYOUT, load(O, xo, float(O['pixel_um'])), lambda d: f'{SEPARATION[d]:.0f} µm', 20, '20 µm')
f = pair_images(fig, G[1, 0], (.25, .5, .9, 1.2, 1.4), 1.6, load(U, xu, float(U['step_mm'])), lambda d: f'{d:.2f} mm', 1, '1 mm')
mo, mu = len(xo) // 2, len(xu) // 2
d = profile(fig, G[0, 1], xo, O['profile_0.14'], O['vms_0.14'][mo - 3:mo + 4].mean(0), SEPARATION[.14], 52, 'Position (µm)', '32 µm')
g = profile(fig, G[1, 1], xu, U['profile_1.2'], U['vms_1.2'][mu - 6:mu + 7].mean(0), 1.2, 1.6, 'Position (mm)', '1.20 mm')
e = dips(fig, G[0, 2], table('optical_pairs.csv'), 'separation_um', 'Separation (µm)', 'Optics')
e.set(xlim=(9, 57), xticks=[10, 20, 30, 40, 50])
e.text(31, .29, '26.4%', fontsize=7, va='bottom')
e.legend(loc='center right', bbox_to_anchor=(1.04, .62), handlelength=1.1, handletextpad=.4)
h = dips(fig, G[1, 2], table('ultrasound_pairs.csv'), 'separation_mm', 'Separation (mm)', 'Ultrasound')
h.axvspan(0, 1, color='.9', zorder=0, lw=0)
h.text(.5, 1., 'holes overlap', ha='center', fontsize=7, color='.35')
h.set(xlim=(0, 1.5), xticks=[0, .5, 1, 1.5])
for a, l, dx, dy in ((c, 'c', -.3, 1.12), (d, 'd', -.36, 1.06), (e, 'e', -.34, 1.06), (f, 'f', -.3, 1.12), (g, 'g', -.36, 1.06), (h, 'h', -.34, 1.06)):
    panel_letter(a, l, dx, dy)
save(fig, 'Fig2_c-h.png')

# ================================================================ Fig. S2
F, R, Q = table('fisher_information.csv'), table('readouts.csv'), table('readouts_summary.csv')
ORANGE, LIGHT = '#E0803A', '#7FA8D1'
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.45))
a = ax[0]
a.axhline(1, c='k', lw=.9, ls='--')
a.text(4.95, 1.02, 'quantum limit', ha='right', va='bottom', fontsize=7)
for k, col, w in (('binary_pms', '#4D4D4D', 1.3), ('image', BLUE, 1.6), ('j20', RED, 1.6), ('j10', ORANGE, 1.3), ('pixel', LIGHT, 1.3)):
    a.plot(F.separation, F[k], c=col, lw=w)
for x, y, t, col in ((3.5, .72, 'Binary PMS', '#4D4D4D'), (.12, .7, 'Direct,\nfull image', BLUE), (1.95, .47, 'VMS, $J_{20}/J_{00}$', RED),
                     (1.75, .155, 'VMS, $J_{10}/J_{00}$', '#A85A1F'), (2.2, .045, 'Central pixel', '#3D6C9C')):
    a.text(x, y, t, color=col, fontsize=7)
a.set(xlim=(0, 5), ylim=(0, 1.13), xlabel='Separation / σ', ylabel='Normalized Fisher info.')
a = ax[1]
for k, col, m, l in (('j20_um', RED, 'o', '$J_{20}/J_{00}$'), ('ml_um', 'k', '^', 'ML fit'), ('hg10_um', ORANGE, 'D', '$J_{10}/J_{00}$')):
    q = R.dropna(subset=[k]).groupby('separation_um')[k]
    a.errorbar(q.mean().index, q.mean(), q.std(), c=col, marker=m, ms=3, lw=0, elinewidth=.8, label=l, mfc='w' if m == 'D' else col, zorder=2 if m == 'D' else 3)
a.plot([9, 57], [9, 57], c='.6', lw=.8, zorder=0)
a.set(xlim=(9, 57), ylim=(9, 68), xticks=[10, 20, 30, 40, 50], yticks=[10, 20, 30, 40, 50, 60], xlabel='Fabricated separation (µm)', ylabel='Estimated separation (µm)')
a.legend(loc='upper left', handletextpad=.2, borderaxespad=.1)
a = ax[2]
for k, col, m, l in (('pixel_um', LIGHT, 's', 'Central pixel'), ('j10_um', ORANGE, 'D', '$J_{10}/J_{00}$'), ('j20_um', RED, 'o', '$J_{20}/J_{00}$'), ('ml_um', 'k', '^', 'ML fit')):
    a.plot(Q.separation_um, Q[k], c=col, marker=m, ms=3, lw=.9, label=l)
a.plot(Q.separation_um, Q.crb_um, c='k', ls='--', lw=1, label='CRB')
a.set(yscale='log', ylim=(.025, 3e4), xlim=(20, 57), xticks=[20, 30, 40, 50], xlabel='Fabricated separation (µm)', ylabel='Scatter between images (µm)')
a.set_yticks([.1, 1, 10, 100], ['0.1', '1', '10', '100'])
a.set_yticks([], minor=True)
a.legend(loc='upper right', ncols=2, handlelength=1.3, columnspacing=.7, handletextpad=.3, borderaxespad=.1)
fig.subplots_adjust(left=.075, right=.985, top=.9, bottom=.19, wspace=.42)
for a, l in zip(ax, 'abc'):
    panel_letter(a, l, -.25)
save(fig, 'FigS2.png')

# ================================================================ Fig. 3
I, Z, runs = arrays('letters_images.npz'), arrays('seal_images.npz'), table('letters_all_runs.csv')
fig = plt.figure(figsize=(6.4, 6.9))
G = fig.add_gridspec(4, 1, height_ratios=[1.32, 1.32, 1.62, 1.9], left=.02, right=.985, top=.965, bottom=.06, hspace=.2)
top = [G[0].subgridspec(1, 5, wspace=.07), G[1].subgridspec(1, 5, wspace=.07)]
for i, (t, k) in enumerate((('Object', 'object'), ('Direct', 'Direct'), ('VMS 20×20', 'VMS_20x20'), ('PMS 20×20', 'PMS_20x20'), ('VMS, unclipped', None),
                            ('Wiener', 'Wiener'), ('RL', 'RL'), ('ISTA', 'ISTA'), ('FISTA', 'FISTA'), ('TV', 'TV'))):
    a = fig.add_subplot(top[i // 5][i % 5])
    if k is None:
        a.imshow(I['VMS_20x20'] / I['VMS_20x20'].max(), cmap='RdBu_r', vmin=-1, vmax=1)
    else:
        a.imshow(clip01(I[k]), cmap='viridis', vmin=0, vmax=1)
    image_axes(a)
    a.set_title(f'{"abcdefghij"[i]}  {t}', fontsize=7.5, pad=2)
g = G[2].subgridspec(1, 4, wspace=.05)
for i, (t, k) in enumerate((('Seal, object', 'object'), ('Direct', 'Direct'), ('VMS 25×25, blended', 'VMS_25x25'), ('Wiener', 'Wiener'))):
    a = fig.add_subplot(g[i])
    a.imshow(clip01(Z[k]), cmap='viridis', vmin=0, vmax=1, origin='lower')
    image_axes(a)
    a.set_title(f'{"klmn"[i]}  {t}', fontsize=7.5, pad=2)
order = ['TV', 'FISTA', 'ISTA', 'RL', 'Wiener', 'VMS 20x20, unclipped', 'VMS 20x20', 'PMS 35x35', 'PMS 20x20', 'Direct']
g = G[3].subgridspec(1, 5, width_ratios=[.62, 1, 1, 1, 1], wspace=.16)
for j, (m, arrow) in enumerate((('PSNR', '→'), ('SSIM', '→'), ('RSE', '←'), ('RSP', '→'))):
    a = fig.add_subplot(g[j + 1])
    for i, k in enumerate(order):
        v = runs[runs.method == k][m].values
        a.scatter(v, i + (np.linspace(-.22, .22, len(v)) if len(v) > 1 else np.zeros(1)), s=9, marker=MARKER[k], color=COLOR[k], lw=0, zorder=3)
    a.set(ylim=(-.6, len(order) - .4), xlabel=m + (' (dB)' if m == 'PSNR' else ''))
    a.set_yticks(range(len(order)), [k.replace('x', '×').replace('VMS 20×20, unclipped', 'VMS, unclipped') for k in order] if j == 0 else [])
    a.grid(axis='x', color='.9', lw=.6)
    a.set_title(f'{"opqr"[j]}  better {arrow}', fontsize=7.5)
    a.tick_params(axis='y', length=0)
    a.margins(x=.08)
save(fig, 'Fig3_a-r.png')

P = table('letters_spectra.csv')
style = {'Direct': (0, (1, 1)), 'PMS 20x20': (0, (5, 2)), 'Wiener': (0, (3, 1, 1, 1))}
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.5))
ref = P[P.method == 'object']
for a, c, t, l in zip(ax, ('power', 'amplitude_ratio', 'error'), ('Radial power (norm.)', 'Amplitude ratio', 'Relative spectral error'), 'stu'):
    s = ref.power.iloc[0] if c == 'power' else 1
    a.plot(ref.frequency, ref[c] / s, c='#009E73', lw=2.2, label='Object', zorder=1)
    for k in ('Direct', 'VMS 20x20', 'PMS 20x20', 'Wiener', 'RL', 'ISTA', 'FISTA', 'TV'):
        q = P[P.method == k]
        a.plot(q.frequency, q[c] / s, c=COLOR[k], lw=1.8 if k == 'VMS 20x20' else 1, ls=style.get(k, '-'), marker=MARKER[k] if k in ('RL', 'ISTA', 'FISTA', 'TV') else None,
               ms=2.6, markevery=2, label=k.replace('x', '×'), zorder=5 if k == 'VMS 20x20' else 3)
    a.set(xlim=(.05, 1.1), ylim=(-.05, 1.6), xlabel='Spatial frequency × σ', ylabel=t)
    panel_letter(a, l, -.24)
ax[0].set(yscale='log', ylim=(1e-7, 3))
fig.subplots_adjust(left=.085, right=.985, top=.9, bottom=.36, wspace=.36)
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncols=5, handlelength=2.2, columnspacing=1.2)
save(fig, 'Fig3_s-u.png')

# ================================================================ Fig. 4
C, S4 = arrays('cu_pattern_images.npz'), table('table_S4.csv', index_col='method')
fig = plt.figure(figsize=(6.4, 2.85))
g = fig.add_gridspec(2, 10, left=.01, right=.99, top=.93, bottom=.01, wspace=.12, hspace=.16)
for i, (t, k) in enumerate((('In focus', None), ('Direct', 'Direct image'), ('VMS', 'VMS'), ('Network alone', 'Network alone'), ('Wiener', 'Wiener'),
                            ('RL', 'RL'), ('ISTA', 'ISTA'), ('FISTA', 'FISTA'), ('TV', 'TV'))):
    a = fig.add_subplot(g[0, 1 + 2 * i:3 + 2 * i] if i < 4 else g[1, 2 * (i - 4):2 * (i - 4) + 2])
    a.imshow(C['in_focus'] if k is None else clip01(C[k.replace(' ', '_')]), cmap='viridis', vmin=0, vmax=1)
    image_axes(a)
    a.set_title(f'{"abcdefghi"[i]}  {t}', fontsize=7.5, pad=2)
    if k:
        a.text(1.5, 57.5, f'{S4.PSNR[k]:.1f} dB', color='w', fontsize=7, va='bottom')
save(fig, 'Fig4.png')

# ================================================================ Fig. 5
C, T = arrays('cells_images.npz'), table('cells.csv')
o, box = C['object_1'], 80
q = gaussian_filter(np.hypot(*np.gradient(o)), 25)                       # box around the region with the most structure
iy, ix = [int(np.clip(v - box // 2, 0, 400 - box)) for v in np.unravel_index(q.argmax(), q.shape)]
fig, ax = plt.subplots(3, 4, figsize=(6.4, 5.))
for j, (t, k) in enumerate((('Object', 'object'), ('Direct', 'Direct'), ('VMS, separate tiles', 'VMS, separate tiles'), ('VMS, blended', 'VMS, blended windows'))):
    for r, (i, zoom) in enumerate(((1, False), (1, True), (2, False))):
        a, v = ax[r, j], np.clip(C[f'{k}_{i}'], 0, None)
        a.imshow(v[iy:iy + box, ix:ix + box] if zoom else v, cmap='viridis', vmin=0, vmax=np.percentile(C[f'object_{i}'], 99.7))
        image_axes(a)
        if r == 0:
            a.set_title(f'{"abcd"[j]}  {t}', fontsize=7.5, pad=2)
            a.add_patch(plt.Rectangle((ix, iy), box, box, fill=False, ec='w', lw=.8))
        if j == 0:
            a.set_ylabel(('Cell 1', 'Cell 1, box', 'Cell 2')[r], fontsize=7.5)
        elif not zoom:
            a.text(8, 388, f'{T[(T.cell == i) & (T.method == k)].PSNR.mean():.1f} dB', color='w', fontsize=7, va='bottom')
fig.subplots_adjust(left=.035, right=.99, top=.96, bottom=.01, wspace=.04, hspace=.04)
save(fig, 'Fig5.png')

# ================================================================ Fig. S9
P, L, W = table('letters_photons.csv'), table('three_bar_limits.csv', index_col='method'), table('resolution_gain.csv')
fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.45))
a = ax[0]
for k, ls, col, m in (('Direct', '-', BLUE, 's'), ('VMS 20x20', '--', RED, 'o'), ('VMS, best M', '-', RED, 'o')):
    q = P[P.method == k].groupby('photons_per_sigma2').PSNR
    a.errorbar(q.mean().index, q.mean(), q.std(), c=col, marker=m, ms=3, lw=1.2, ls=ls, mfc='w' if ls == '--' else None)
for x, y, t, col in ((6e5, 13., 'VMS, best M', RED), (4e5, 8.95, 'Direct', BLUE), (1e6, 6.2, 'VMS 20×20', RED)):
    a.text(x, y, t, color=col, fontsize=7)
a.set(xscale='log', xlabel='Peak photons per σ²', ylabel='PSNR (dB)', ylim=(5, 15))
a = ax[1]
q = P.groupby('photons_per_sigma2').best_M.first()
a.plot(q.index, q, c=RED, marker='o', ms=3.5, lw=1.2, label='best M, letters')
M = np.arange(4, 23)
a.plot(10**(.885 * M - .582), M, c='.35', ls=':', lw=1.2, label='10% image error')
a.set(xscale='log', xlabel='Peak photons per σ²', ylabel='Modes per axis, M', ylim=(0, 27))
a.legend(loc='upper left', borderaxespad=.1)
a = ax[2]
a.plot(W.M, W.gain, c=RED, lw=1.4, label='point width')
a.plot(W.M, W.rule, c='.35', ls=':', lw=1.2, label='0.62√M')
a.plot([6, 8, 12, 20], [L.gain[f'VMS {k}x{k}'] for k in (6, 8, 12, 20)], 's', c='k', ms=4, mfc='w', label='three-bar target')
a.set(xlabel='Modes per axis, M', ylabel='Resolution gain', ylim=(.6, 3.8))
a.legend(loc='lower right', borderaxespad=.1)
fig.subplots_adjust(left=.075, right=.985, top=.9, bottom=.19, wspace=.36)
for a, l in zip(ax, 'abc'):
    panel_letter(a, l, -.22)
save(fig, 'FigS9.png')

# ================================================================ Fig. S16
A, B, Q = arrays('targets_images.npz'), table('three_bar_target.csv'), table('solid_squares.csv')
DARK, PINK = '#7A0C1F', '#E06C7D'
fig = plt.figure(figsize=(6.4, 4.3))
G = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], left=.05, right=.985, top=.945, bottom=.1, wspace=.28)
g, first = G[0].subgridspec(4, 4, wspace=.05, hspace=.05), None
for j, w in enumerate((.6, .8, 1., 1.6)):
    for i, (t, k) in enumerate((('Object', 'object'), ('Direct', 'direct'), ('VMS 8×8', 'vms8'), ('VMS 20×20', 'vms20'))):
        a = fig.add_subplot(g[i, j])
        a.imshow(clip01(A[f'{k}_{w}']), cmap='viridis', vmin=0, vmax=1)
        image_axes(a)
        if i == 0:
            a.set_title(f'{w:.1f}σ', fontsize=7.5, pad=2, loc='center')
        if j == 0:
            a.set_ylabel(t, fontsize=7.5)
            first = first or a
g = G[1].subgridspec(2, 1, hspace=.42)
b = fig.add_subplot(g[0])
for k, col, m in (('Direct', BLUE, 's'), ('VMS 8x8', RED, 'o'), ('VMS 12x12', PINK, 'o'), ('VMS 20x20', DARK, 'o')):
    v = B[B.method == k].groupby('width').dip.mean()
    b.plot(v.index, np.clip(v, 0, 1), c=col, marker=m, ms=2.8, lw=1.1, label=k.replace('x', '×'))
b.axhline(DIP, c='k', ls='--', lw=.8)
b.set(xlabel='Bar width / σ', ylabel='Dip contrast', xlim=(.2, 2.13), ylim=(-.03, 1.04))
b.legend(loc='upper left', bbox_to_anchor=(.62, .965), handlelength=1.1, labelspacing=.1, borderaxespad=0, fontsize=7)
c = fig.add_subplot(g[1])
q = Q[Q.method == 'Direct']
c.plot(q.side, q.rse, c=BLUE, marker='s', ms=2.8, lw=1.1, label='Direct')
for k, col in (('VMS 8x8', RED), ('VMS 20x20', DARK)):
    q = Q[Q.method == k]
    c.plot(q.side, q.rse_unclipped, c=col, marker='o', ms=3, mfc='w', lw=1, ls='--', label=k.replace('x', '×') + ', unclipped')
    c.plot(q.side, q.rse, c=col, marker='o', ms=3, lw=1.1, label=k.replace('x', '×') + ', clipped')
c.set(xlabel='Side of solid square / σ', ylabel='RSE', ylim=(0, 1.06), xlim=(0, 10.3))
c.legend(loc='upper right', borderaxespad=0, handlelength=1.8, labelspacing=.2)
panel_letter(first, 'a', -.3, 1.05)
panel_letter(b, 'b', -.2)
panel_letter(c, 'c', -.2)
save(fig, 'FigS16.png')
