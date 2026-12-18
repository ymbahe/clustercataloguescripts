"""Plot a map of all X-ray sources, overplotted on base clusters.

This will be used to (visually) identify unmatched X-ray sources,
as the X-ray footprint is not matched to the SDSS.
"""

import numpy as np
from astropy.table import Table
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import h5py as h5

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/Xray'
sdss_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

xray_file = f'{data_dir}/XrayClustersCombined_z0p000-0p025.dat'
galaxy_file = f'{sdss_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'
base_cluster_file = f'{sdss_dir}/WBJ0-BaseClusterCatalogue.hdf5'
seed_file = f'{sdss_dir}/WBJ0-10p0-Seeds.dat'

plot_file = f'{data_dir}/SDSS-0_XraySources_Map.pdf'

xray = Table.read(xray_file, format='ascii')
galaxy = Table.read(galaxy_file, format='ascii')
seeds = Table.read(seed_file, format='ascii')

bcat = {}
with h5.File(base_cluster_file, 'r') as f:
	for key in f:
		bcat[key] = f[key][...]

fig = plt.figure(figsize=(8.0, 3.0))
ax = plt.gca()
ax.set_xlim(0, 360)
ax.set_ylim(-15, 75)

ax.scatter(galaxy['RA'], galaxy['DEC'], s=1, edgecolor='none', alpha=0.3, color='grey', marker='o')
ax.scatter(seeds['RA'], seeds['DEC'], s=0.5, facecolor='magenta', edgecolor='none', marker='D')
ax.scatter(bcat['RA'], bcat['DEC'], s=30, edgecolor='black', linewidth=0.4,
           alpha=1, c='orange', marker='*')
ax.scatter(xray['RA'], xray['DEC'], s=20, edgecolor='cornflowerblue', linewidth=0.7, alpha=1.0,
           facecolor='none', marker='o', zorder=10)

for ii in range(len(xray)):
    ax.annotate(ii,
                (xray['RA'][ii], xray['DEC'][ii]),
                textcoords='offset points',
                xytext=(2, 2),
                fontsize=2, zorder=20)

ax.xaxis.set_minor_locator(MultipleLocator(10))
ax.yaxis.set_minor_locator(MultipleLocator(5))

plt.tight_layout()
plt.savefig(plot_file)
