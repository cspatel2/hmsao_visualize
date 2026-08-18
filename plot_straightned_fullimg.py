#%%
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from prism_imageproc import ImageStraightener
from astropy.io import fits

#%%
fmodel = Path("../config_requirements/HMSAO-V2_curve_maps.bin")
straightener = ImageStraightener.load(fmodel)
# %%
date = '20251116'
time = "141013"
# time = '225740'
title_str = f"{date[:4]}-{date[4:6]}-{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]} UTC"
fpath = Path(f"~/locsststor/raw/hmsao-v2/{date}").expanduser()
# fn = list(fpath.glob("*141013*.fits"))[0]
fn = list(fpath.glob(f"*{time}*.fits"))[0]
fn
# %%

with fits.open(fn) as hdul:
    hdu = hdul["IMAGE"]
    header = hdu.header  # type: ignore
    time = header['DATE-OBS']

    data_ = np.asarray(hdu.data, dtype=float)  # type: ignore
    data = data_.copy()




    data = data # counts/s
    mapped_image = straightener.load_image(data)
    straightened_images = mapped_image.straighten_image()
# %%

# %%
# for win, img in straightened_images.items():
#     dpi = 100
#     fig, ax = plt.subplots(figsize=(1080/dpi, 1080/dpi), dpi=dpi)
#     img.plot(ax=ax, cmap='gray') # type: ignore
#     ax.set_title(f'{win} straightened')
#     plt.show()
#     plt.close(fig)
# %%
def _trim_nan_border(da):
    """Drop rows/columns that are entirely NaN so the panel bounds the real data."""
    arr = da.values
    valid_rows = ~np.all(np.isnan(arr), axis=1)
    valid_cols = ~np.all(np.isnan(arr), axis=0)
    return da.isel(y=valid_rows, wavelength=valid_cols)


def plot_windows_composite(
    straightened_images: dict,
    top_windows= ('6563', '4861'),#('4861', '6563'),
    bottom_windows=('7774', '6300', '5577', '4278'),
    cmap: str = 'bone',
    title: str | None = None,
    savepath: Path | None = None,
):
    """Recreate the raw_with_windows.png style composite from per-window straightened images."""
    top_windows = [w for w in top_windows if w in straightened_images]
    bottom_windows = [w for w in bottom_windows if w in straightened_images]
    missing = [w for w in (*top_windows, *bottom_windows) if w not in straightened_images]
    if missing:
        print(f"Warning: windows not found in straightened_images: {missing}")

    trimmed = {
        w: _trim_nan_border(straightened_images[w])
        for w in (*top_windows, *bottom_windows)
    }

    top_widths = [trimmed[w].sizes['wavelength'] for w in top_windows]
    bottom_widths = [trimmed[w].sizes['wavelength'] for w in bottom_windows]
    top_height = max(trimmed[w].sizes['y'] for w in top_windows)
    bottom_height = max(trimmed[w].sizes['y'] for w in bottom_windows)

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
    wl_ranges: dict = {}  # window name -> (wl_min, wl_max), filled in while plotting the image rows

    def _plot_row(gs_slot, windows, widths, pct):
        gs_row = gs_slot.subgridspec(1, len(windows), width_ratios=widths, wspace=0.0)
        for idx, w in enumerate(windows):
            ax = fig.add_subplot(gs_row[0, idx])
            img = trimmed[w].values
            vmin, vmax = np.nanpercentile(img, pct)
            ax.imshow(img, cmap=cmap_obj, vmin=vmin, vmax=vmax, aspect='auto', origin='upper')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            wl = trimmed[w].wavelength.values
            wl_ranges[w] = (float(np.nanmin(wl)), float(np.nanmax(wl)))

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

    _plot_row(gs[0], top_windows, top_widths, pct=(5, 99))
    _plot_labels(gs[1], top_windows, top_widths)
    _plot_labels(gs[2], bottom_windows, bottom_widths)
    _plot_row(gs[3], bottom_windows, bottom_widths, pct=(1, 99))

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

    # Wavelength tick marks + labels sit in the figure margin, outside every image panel.
    tick_len = 0.012
    label_pad = 0.006  # keeps shared window-boundary labels from overlapping

    def _draw_wavelength_ticks(windows, cum, total, pos_img, side):
        n = len(windows)
        for i, w in enumerate(windows):
            wl_min, wl_max = wl_ranges[w]
            # keep each label anchored inside its own window's span, not the neighbor's
            edges = (
                (cum[i] / total, wl_min, 'center' if i == 0 else 'left'),
                (cum[i + 1] / total, wl_max, 'center' if i == n - 1 else 'right'),
            )
            for frac, value_nm, ha in edges:
                x = pos_img.x0 + frac * pos_img.width
                x_text = x if ha == 'center' else (x - label_pad if ha == 'right' else x + label_pad)
                if side == 'top':
                    y_tick0, y_tick1 = pos_img.y1, pos_img.y1 + tick_len
                    text_y, va = y_tick1 + 0.004, 'bottom'
                else:
                    y_tick0, y_tick1 = pos_img.y0 - tick_len, pos_img.y0
                    text_y, va = y_tick0 - 0.004, 'top'
                ax_overlay.plot([x, x], [y_tick0, y_tick1], color=linecolor, lw=lw, clip_on=False)
                value_angstrom = int(round(value_nm * 10))  # nm -> Å, e.g. 775.9 -> 7759
                ax_overlay.text(x_text, text_y, f'{value_angstrom} Å', color='white', fontsize=11,
                                 ha=ha, va=va, clip_on=False)

    _draw_wavelength_ticks(top_windows, top_cum, top_total, pos_top_img, side='top')
    _draw_wavelength_ticks(bottom_windows, bottom_cum, bottom_total, pos_bot_img, side='bottom')

    if savepath is not None:
        savepath = Path(savepath).expanduser()
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, dpi=300, facecolor='k', bbox_inches='tight', pad_inches=0.05)
    return fig

# %%
plot_windows_composite(
    straightened_images,
    title=title_str,
    savepath=Path(f'plots/raw_with_windows_straightened_{date}_{time}UTC.png'),
)
plt.show()

# %%