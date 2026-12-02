#%%
"""Raw detector composite in the style of plot_straightned_fullimg.py.

Same per-window normalization as plot_raw_with_windows.py, but every window
is mirrored horizontally in place (np.fliplr on its own column block) so
wavelength increases left-to-right within each window, matching the
straightened images. Because each window keeps its original detector
columns, the left-to-right window order is identical to
plot_straightned_fullimg.py: top = 6563, 4861; bottom = 7774, 6300, 5577,
4278.

Window column extents in the 3008x3008 frame (from plot_raw_with_windows.py):
    top panel (rows 0:1314):       6563 [0, 1573) | 4861 [1573, 3008)
    bottom panel (rows 1686:3008): 7774 [0, 1593) | 6300 [1593, 2077)
                                   | 5577 [2077, 2593) | 4278 [2593, 3008)

Orientation check: the OI triplet (7774.07, 7775.39, 7776.31 A; wide
spacing first in increasing wavelength) appears at columns 1205/1216/1236
of the raw 7774 window -- narrow spacing first -- so raw wavelength
decreases left-to-right. After the per-window flip the triplet sits ~23%
from the window's left edge, the same fractional position it has in the
straightened 7774 image, so the raw and straightened composites are
directly comparable.
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from astropy.io import fits

#%%
# Window column bounds in the raw 3008x3008 detector image: [col_start, col_stop)
BOUNDS_PANEL_BOTTOM = {'7774': [None, 1593],
                       '6300': [1593, 2077],
                       '5577': [2077, 2593],
                       '4278': [2593, None]}
BOUNDS_PANEL_TOP = {'6563': [None, 1573],
                    '4861': [1573, None]}

IMG_SIZE = 3008
TOP_ROWS = (0, 1500 - 186)        # top panel: rows 0..1313
BOTTOM_ROWS = (1686, IMG_SIZE)    # bottom panel: rows 1686..3007

#%%
date = '20251116'
time = "141013"
title_str = f"{date[:4]}-{date[4:6]}-{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]} UTC"
fpath = Path(f"~/locsststor/raw/hmsao-v2/{date}").expanduser()
fn = list(fpath.glob(f"*{time}*.fits"))[0]
fn
#%%
with fits.open(fn) as hdul:
    hdu = hdul["IMAGE"]
    data = np.asarray(hdu.data, dtype=float)

#%%
def normalize_windows(data, rows, bounds, pct):
    """Percentile-clip each window column block of a panel and rescale to [0, 1]."""
    panel = data[rows[0]:rows[1], :].copy()
    for start, stop in bounds.values():
        d = panel[:, start:stop]
        vmin = np.nanpercentile(d, pct[0])
        vmax = np.nanpercentile(d, pct[1])
        d = np.clip(d, vmin, vmax)
        panel[:, start:stop] = (d - vmin) / (vmax - vmin)
    return panel

top = normalize_windows(data, TOP_ROWS, BOUNDS_PANEL_TOP, pct=(5, 99))
bottom = normalize_windows(data, BOTTOM_ROWS, BOUNDS_PANEL_BOTTOM, pct=(1, 99))

def flip_windows(panel, bounds):
    """Mirror each window's column block horizontally, in place.

    Wavelength decreases left-to-right on the raw detector, so mirroring
    every window makes it increase left-to-right like the straightened
    images, while each window keeps its original detector columns (and
    hence the original left-to-right window order).
    """
    for start, stop in bounds.values():
        panel[:, start:stop] = np.fliplr(panel[:, start:stop])
    return panel

top = flip_windows(top, BOUNDS_PANEL_TOP)
bottom = flip_windows(bottom, BOUNDS_PANEL_BOTTOM)

def resolved_bounds(bounds):
    """Resolve None panel-edge bounds to concrete (start, stop) columns."""
    return {win: (0 if start is None else start,
                  IMG_SIZE if stop is None else stop)
            for win, (start, stop) in bounds.items()}

ext_top = resolved_bounds(BOUNDS_PANEL_TOP)
ext_bottom = resolved_bounds(BOUNDS_PANEL_BOTTOM)

# Left-to-right window order, matching plot_straightned_fullimg.py.
# The windows already sit in this order on the detector, so these extents
# double as the display positions.
top_windows = ('6563', '4861')
bottom_windows = ('7774', '6300', '5577', '4278')

#%%
def plot_raw_composite(
    top,
    bottom,
    ext_top,
    ext_bottom,
    top_windows,
    bottom_windows,
    cmap: str = 'bone',
    title: str | None = None,
    savepath: Path | None = None,
):
    """Recreate the plot_windows_composite style from the per-window-flipped raw panels."""
    top_height = top.shape[0]
    bottom_height = bottom.shape[0]
    top_widths = [ext_top[w][1] - ext_top[w][0] for w in top_windows]
    bottom_widths = [ext_bottom[w][1] - ext_bottom[w][0] for w in bottom_windows]

    label_h = 0.12 * (top_height + bottom_height) / 2  # black caption bar thickness
    fig = plt.figure(figsize=(10, 10), dpi=150, facecolor='k')
    gs = fig.add_gridspec(
        nrows=4, ncols=1,
        height_ratios=[top_height, label_h, label_h, bottom_height],
        hspace=0.0, top=0.9, bottom=0.05, left=0.01, right=0.99,
    )

    if title is not None:
        fig.suptitle(title, color='white', fontsize=18, fontweight='bold', y=0.99)

    linecolor = 'lightgray'
    lw = 1
    font = {'family': 'serif', 'color': 'white', 'weight': 'bold', 'size': 16}
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad('black')  # render NaN pixels as black to blend with the figure background

    def _plot_row(gs_slot, panel, ext, windows, widths):
        gs_row = gs_slot.subgridspec(1, len(windows), width_ratios=widths, wspace=0.0)
        for idx, w in enumerate(windows):
            ax = fig.add_subplot(gs_row[0, idx])
            c0, c1 = ext[w]
            ax.imshow(panel[:, c0:c1], cmap=cmap_obj, vmin=0, vmax=1, aspect='auto', origin='upper')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    def _plot_labels(gs_slot, windows, widths):
        ax = fig.add_subplot(gs_slot)
        ax.set_facecolor('k')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        cum = np.cumsum([0, *widths])
        total = cum[-1]
        for i, w in enumerate(windows):
            xcenter = (cum[i] + cum[i + 1]) / 2 / total
            label = r'7774 + OH + $N_2^+$' if w == '7774' else w
            ax.text(xcenter, 0.5, label, ha='center', va='center', color='white', fontdict=font)

    _plot_row(gs[0], top, ext_top, top_windows, top_widths)
    _plot_labels(gs[1], top_windows, top_widths)
    _plot_labels(gs[2], bottom_windows, bottom_widths)
    _plot_row(gs[3], bottom, ext_bottom, bottom_windows, bottom_widths)

    # Boundary/separator lines are drawn last, in a full-figure overlay, so nothing else can sit above them.
    pos_top_img = gs[0].get_position(fig)
    pos_top_lab = gs[1].get_position(fig)
    pos_bot_lab = gs[2].get_position(fig)
    pos_bot_img = gs[3].get_position(fig)

    ax_overlay = fig.add_axes((0, 0, 1, 1))
    ax_overlay.set_xlim(0, 1)
    ax_overlay.set_ylim(0, 1)
    ax_overlay.axis('off')
    ax_overlay.patch.set_visible(False)

    top_cum = np.cumsum([0, *top_widths])
    top_total = top_cum[-1]
    for boundary in top_cum[1:-1]:
        x = pos_top_img.x0 + (boundary / top_total) * pos_top_img.width
        ax_overlay.plot([x, x], [pos_top_lab.y0, pos_top_img.y1], color=linecolor, ls='--', lw=lw)

    bottom_cum = np.cumsum([0, *bottom_widths])
    bottom_total = bottom_cum[-1]
    for boundary in bottom_cum[1:-1]:
        x = pos_bot_img.x0 + (boundary / bottom_total) * pos_bot_img.width
        ax_overlay.plot([x, x], [pos_bot_img.y0, pos_bot_lab.y1], color=linecolor, ls='--', lw=lw)

    ax_overlay.plot(
        [pos_top_lab.x0, pos_top_lab.x1], [pos_top_lab.y0, pos_top_lab.y0],
        color=linecolor, ls='--', lw=lw,
    )  # separator between the two label bars

    if savepath is not None:
        savepath = Path(savepath).expanduser()
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, facecolor='k', bbox_inches='tight', pad_inches=0.05)
    return fig

#%%
plot_raw_composite(
    top,
    bottom,
    ext_top,
    ext_bottom,
    top_windows,
    bottom_windows,
    title=title_str,
    savepath=Path(f'plots/raw_with_windows_flipped_{date}_{time}UTC.png'),
)
plt.show()

# %%
