#%%
import annoray as ar
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from datetime import datetime, timedelta, timezone
from astropy.io import fits

import matplotlib as mpl
mpl.rcParams.update({'mathtext.fontset': 'cm'})
mpl.rc(
    'font',
    **{
        'family': 'serif',
        'serif': ['Times New Roman',]
    }
)
mpl.rc('text', usetex=False)
# %%

#%%
def get_path(dir: Path | str, date: str, time: str) -> tuple[Path, str]:
    dt_title_str = f"{date[:4]}-{date[4:6]}-{date[6:]} {time[:2]}:{time[2:4]}:{time[4:]} UTC"
    p = Path(dir).expanduser()
    fpath = p / date
    fn = list(fpath.glob(f"*{time}*.fits"))[0]
    return fn, dt_title_str
# %%
def load_data(fn: Path | str) -> np.ndarray:
    with fits.open(fn) as hdul:
        hdu = hdul["IMAGE"]
        data_ = np.asarray(hdu.data, dtype=float)  # type: ignore
        data = data_.copy()
        vmin = np.nanpercentile(data, 1)
        # vmin = None
        vmax = np.nanpercentile(data, 99)
        # vmax = None
        data = np.clip(data, vmin, vmax)
    return data

def plot_raw_red_green(data: np.ndarray, title_str: str, savefig: Path | str) -> None:
    fig, ax = plt.subplots(dpi=300, tight_layout=True)
    plotdata = data[1500:2850, 1600:2500]
    # ax.imshow(plotdata, cmap='bone')
    ax.imshow(np.log10(plotdata), cmap='bone',norm='log')
    ax.axvline(x=(2500-1600)/2, color='white', linestyle='--', linewidth=1)
    ax.text(0.25, 0.98, '630.0 nm\n(Red line)', color='white', fontsize=14, fontweight='bold', verticalalignment='top', horizontalalignment='center', transform=ax.transAxes)
    ax.text(0.75, 0.98, '557.7 nm\n(Green line)', color='white', fontsize=14, fontweight='bold', verticalalignment='top', horizontalalignment='center', transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title_str, fontsize=12)
    fig.savefig(savefig, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {savefig}")
# %%
def main(fn: Path, title_str: str, saveplot_name: Path) -> None:
    data = load_data(fn)
    plot_raw_red_green(data, title_str, saveplot_name)


#%%
if __name__ == "__main__":
    # date = '20251116'
    # times = ['120507','141013', '225740']  # day,twilight, night 

    # quite night, no clouds, bright moon
    date = '20260104'
    times = ['074538','005120','000451.765']
    rawdir = Path('~/locsststor/raw/hmsao-v2').expanduser()
    plotdir = Path('plots/red_green_raw')
    plotdir.mkdir(parents=True, exist_ok=True)

    for t in times:
        fn, title_str = get_path(rawdir, date, t)
        saveplot_name = plotdir / f'RG_raw_{date}_{t}.png'
        main(fn, title_str, saveplot_name)

# %%
#to find the right timestamps
date = '20260104'
sorted(list(rawdir.glob(f'{date}/*_00**.fit*')))
# %%
