#%%
from matplotlib import colors
from datetime import datetime, timezone, timedelta
import matplotlib.pyplot as plt
import numpy as np
import annoray as ar
from pathlib import Path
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

plt.rcParams.update({
    'font.size': 12,          # Global default
    'axes.titlesize': 16,     # Subplot title
    'axes.labelsize': 14,     # X and Y axis labels
    'xtick.labelsize': 10,    # X-axis tick labels
    'ytick.labelsize': 10,    # Y-axis tick labels
    'legend.fontsize': 11,    # Legend text
    'figure.titlesize': 18    # Main figure title (suptitle)
})

# %%
date = '20251117'
pdir = Path('~/local_data_final/hmsao-v2/l2').expanduser()
fns = sorted(list(pdir.glob(f'*/*{date}*.nc')))
ds = ar.open_mfdataset(fns)
# %%
ds = ds.assign_coords(time = ('tstamp', [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in ds['tstamp'].values]))
to_R = (4*np.pi/1e6)

ds = ds * to_R
for var in list(ds.data_vars):
    ds[var].attrs['units'] = 'R'

# ds = ds.drop_dims('param')
#%%
dt_start = datetime(2025,11,17,17,20, tzinfo = timezone.utc)
dt_end = dt_start + timedelta(hours=1)
# %%
rds = ds['6300'].drop_vars('param')
rds = rds.where(rds > 0, np.nan)
rds_err = ds['6300_err'].drop_vars('param')
rds_err = rds_err.where(rds_err > 0, np.nan)
gds = ds['5577'].drop_vars('param')
gds = gds.where(gds > 0, np.nan)
gds_err = ds['5577_err'].drop_vars('param')
gds_err = gds_err.where(gds_err > 0, np.nan)

#%%
# gda = gds.sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
# rda = rds.sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
gda = gds
rda = rds
fig, ax = plt.subplots(2,1,figsize=(10, 6), dpi=300, sharex=True, tight_layout=True, )
fig.subplots_adjust(hspace=0)
rda.plot(x = 'time', y = 'za', ax = ax[0], cmap='Reds')
gda.plot(x = 'time', y = 'za', ax = ax[1], cmap='Greens')
ax[0].set_title('')
ax[0].set_ylabel('Zenith Angle [°]')
ax[0].set_xlabel('')
ax[1].set_title('')
ax[1].set_ylabel('Zenith Angle [°]')
ax[1].set_xlabel('Time (UTC)')
plt.savefig('red_green_intensities_keo.png')

#%%
rda = rds.sel(za = 0, method='nearest').sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
rda_err = rds_err.sel(za = 0, method='nearest').sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
gda = gds.sel(za = 0, method='nearest').sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
gda_err = gds_err.sel(za = 0, method='nearest').sel(tstamp = slice((dt_start-timedelta(hours = 1)).timestamp(), dt_end.timestamp()))
mdt = datetime(2025,11,17,17,46, tzinfo = timezone.utc)
m_red = rda.sel(tstamp = mdt.timestamp(), method='nearest').values
m_rederr = rda_err.sel(tstamp = mdt.timestamp(), method='nearest').values**.25
m_green = gda.sel(tstamp = mdt.timestamp(), method='nearest').values
m_greenerr = gda_err.sel(tstamp = mdt.timestamp(), method='nearest').values**.25
#%%

#%%
plt.figure(figsize=(10, 4), dpi=300)
plt.plot(rda.time, rda, label='Red 6300', color='red')
plt.plot(gda.time, gda, label='Green 5577', color='green')
plt.ylim(0, max(rda.max().values, gda.max().values)*1.2)
plt.axvline(mdt, color='black', linestyle='--')
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.98, f'{mdt:%H:%M} UT', color='black', verticalalignment='top', fontsize=15)
label = f"{m_green:.2f} R ± {m_greenerr:.2f} R"
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.9, label, color='green', verticalalignment='top', fontsize=15)
label = f"{m_red:.2f} R ± {m_rederr:.2f} R"
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.1, label, color='red', verticalalignment='top', fontsize=15)
plt.ylabel('Brightness (R)')
plt.legend()
plt.savefig('red_green_intensities.png')
#%%

ds['6300'].plot(color = 'red', x = 'time', label='Red 6300')
ds['5577'].plot(color = 'green', x = 'time', label='Green 5577')

plt.ylim(0, max(ds['6300'].max().values, ds['5577'].max().values)*1.2)
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.98, f'{mdt:%H:%M} UT', color='black', verticalalignment='top', fontsize=15)
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.9, f'{m_green:.2f} R ± {m_greenerr:.2f} R', color='green', verticalalignment='top', fontsize=15)
plt.text(mdt+timedelta(minutes=1), plt.ylim()[1]*0.14, f'{m_red:.2f} R ± {m_rederr:.2f} R', color='red', verticalalignment='top', fontsize=15)
plt.xlabel('Time')
plt.ylabel('Intensity (R)')
plt.title(f"HiT&MIS Measuments ; za = 0°")
plt.legend()
plt.tight_layout()
# %%
