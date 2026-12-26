"""Common figure style."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .data import FIGURES

BLUE, RED = '#2166AC', '#C8102E'
COLOR = {'Direct': BLUE, 'PMS 20x20': '#4D4D4D', 'PMS 35x35': '#8C8C8C', 'VMS 20x20': RED, 'VMS 20x20, unclipped': '#E88B9A',
         'Wiener': '#D9730D', 'RL': '#1B7F5C', 'ISTA': '#6A51A3', 'FISTA': '#8C6D1F', 'TV': '#111111'}
MARKER = {'Direct': 's', 'PMS 20x20': 'D', 'PMS 35x35': 'D', 'VMS 20x20': 'o', 'VMS 20x20, unclipped': 'o',
          'Wiener': '^', 'RL': 'v', 'ISTA': '<', 'FISTA': '>', 'TV': 'P'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left', 'axes.linewidth': .8,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False, 'image.interpolation': 'nearest',
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': .03})


def panel_letter(ax, letter, dx=-.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='left', va='bottom')


def image_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print('saved', name)
