"""Compile the base catalogue of SDSS clusters, March26 version."""

import numpy as np
import h5py as h5
from astropy.table import Table
from astropy import units as u
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
import os

from pdb import set_trace

bit = 'S1-10p2'

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

seed_file = f'{data_dir}/{bit}-Seeds.dat'

seedvalue_file = f'{data_dir}/{bit}-SeedValues-Corrected.hdf5'
vclass_file = f'{data_dir}/{bit}-Visual-Classification-O26-all.dat'
name_file = f'{data_dir}/{bit}-ClusterNames.dat'

galaxy_file = f'{data_dir}/SpecGalSelect.fits'

output_file = f'{data_dir}/{bit}-ClusterCatalogue.hdf5'
output_file_table = f'{data_dir}/{bit}-ClusterCatalogue.dat'

plot_file = f'{data_dir}/{bit}-ClusterMap.png'

logm200_min = 13.5
z_min = 0.025
z_max = 0.055
cenflag_min = 2

# ==========================================================================

print("Loading input data...")
seeds = Table.read(seed_file, format='ascii')
with h5.File(seedvalue_file, 'r') as f:
	for key in f:
		if key == 'WeightEdges':
			weight_edges = f[key][...]
		else:
			seeds[key] = f[key][...]
if 'GalaxyIndex' not in seeds.columns:
	seeds['GalaxyIndex'] = seeds['WGIndex']
vclass = Table.read(vclass_file, format='ascii')

cnames = Table.read(name_file, format='csv')

ind_bonafide = np.nonzero(
    (vclass['CenFlag'] >= cenflag_min)
    & (seeds['LogMass50'] > logm200_min)
    & (seeds['Redshift'] > z_min) & (seeds['Redshift'] < z_max)
)[0]
print(f"Identified {len(ind_bonafide)} bona fide clusters from seeds.")

wjgal = Table.read(galaxy_file, format='fits')

nb = len(ind_bonafide)
nu = 0
ntot = nb + nu
nw = len(weight_edges) - 1

# Set up full cluster list
clusters = {
    'IndividualMasses': np.zeros((ntot, 100)),
    'KCentral': np.zeros(ntot, dtype=int) - 1,
    'NCentral': np.zeros(ntot, dtype=int) - 1,
    'PCentral': np.zeros(ntot) - 1,
    'WeightEdges': weight_edges,
    'Weights': np.zeros((ntot, nw)),
    'LogMass16': np.zeros(ntot),
    'LogMass50': np.zeros(ntot),
    'LogMass84': np.zeros(ntot),
    'SeedIndex': np.zeros(ntot, dtype=int),
    'RA': np.zeros(ntot),
    'DEC': np.zeros(ntot),
    'Redshift': np.zeros(ntot),
    'LogMstar': np.zeros(ntot),
    'SpecSource': np.zeros(ntot, dtype=int),
    'objid': np.zeros(ntot, dtype=int),
    'GalaxyIndex': np.zeros(ntot, dtype=int),
    'CenFlag': np.zeros(ntot, dtype=int) - 1,
    'Name': np.zeros(ntot, dtype='S20'),
    'Structure': np.zeros(ntot, dtype='S30'),
}

for ii in range(ntot):
        clusters['Name'][ii] = clusters['Structure'][ii] = '-'

# Concatenate the different data sets. There are slight differences in how
# these look like in the input catalogues, so can't do all in one.

# Multi-dimensional arrays
clusters['IndividualMasses'][:nb, ...] = seeds['IndividualMasses'][ind_bonafide, ...]
clusters['Weights'][:nb, ...] = seeds['Weights'][ind_bonafide, ...]

ri_si = np.zeros(len(vclass), dtype=int) - 1
ri_si[ind_bonafide] = np.arange(nb)
        
ind_names = ri_si[cnames['SeedIndex']]

for iin in range(len(cnames)):
        curr_ind = ri_si[cnames['SeedIndex'][iin]]
        if curr_ind < 0: continue
        if not np.ma.getmask(cnames['ClusterName'][iin]):
                clusters['Name'][curr_ind] = cnames['ClusterName'][iin]
        if not np.ma.getmask(cnames['Structure'][iin]):
                clusters['Structure'][curr_ind] = cnames['Structure'][iin]

#if unseeds is not None:
#        clusters['IndividualMasses'][nb:, ...] = unseeds['IndividualMasses'][ind_bf_unseeds, ...]
#        clusters['Weights'][nb:, ...] = unseeds['Weights'][ind_bf_unseeds, ...]

# Single-dimension arrays that exist for both parts
for key in ['LogMass16', 'LogMass50', 'LogMass84', 'RA', 'DEC', 'Redshift']:
    clusters[key][:nb] = seeds[key][ind_bonafide]
    #if unseeds is not None:
    #        clusters[key][nb:] = unseeds[key][ind_bf_unseeds]

# Arrays that only exist for seeds
for key in ['KCentral', 'NCentral', 'PCentral', 'objid', 'GalaxyIndex',
            'LogMstar', 'SpecSource']:
    clusters[key][:nb] = seeds[key][ind_bonafide]

# SeedIndex only really exists for seeds, but we add a value for unseeds too.
clusters['SeedIndex'][:nb] = ind_bonafide
#if unseeds is not None:
#        clusters['SeedIndex'][nb:] = -100 - ind_bf_unseeds

# Central/satellite flag comes from a different catalogue, and only for seeds.
clusters['CenFlag'][:nb] = vclass['CenFlag'][ind_bonafide]

print(f"Finished compiling cluster catalogue, saving output...")
with h5.File(output_file, 'w') as o:
        for key in clusters:
                o[key] = clusters[key]
cl_tab = Table()
for key in ['SeedIndex', 'RA', 'DEC', 'Redshift', 'Name', 'Structure', 'CenFlag', 'LogMass16',
            'LogMass50', 'LogMass84', 'PCentral']:
    cl_tab[key] = clusters[key]
cl_tab.write(output_file_table, format='ascii', overwrite=True)

print(f"Write LegacySurvey catalogue...")

with open(output_file_table + '.ls', 'w') as o:
    o.write('RA, DEC, NAME\n')
    for ii, i in enumerate(cl_tab['SeedIndex']):
        text = f"{cl_tab['RA'][ii]}, {cl_tab['DEC'][ii]}, {i} / {cl_tab['LogMass50'][ii]:.2f} / {cl_tab['Redshift'][ii]:.3f}\n"
        o.write(text) 



# Overview figure of the clusters, against the backdrop of the galaxies
c_cl = SkyCoord(ra=clusters['RA'] * u.deg, dec=clusters['DEC'] * u.deg)
ra_rad = (c_cl.ra).wrap_at(180 * u.deg).radian
dec_rad = c_cl.dec.radian

c_gal = SkyCoord(ra=wjgal['RA'] * u.deg, dec=wjgal['DEC'] * u.deg)
gal_ra_rad = (c_gal.ra).wrap_at(180 * u.deg).radian
gal_dec_rad = c_gal.dec.radian

plt.figure(figsize=(8,4.2))
plt.subplot(111, projection="aitoff")
plt.grid(True)
plt.scatter(gal_ra_rad, gal_dec_rad, s=1, edgecolor='none',
	alpha=0.3, color='grey', marker='o')
plt.scatter(ra_rad, dec_rad, s=30, edgecolor='none',
	alpha=1, color='red', marker='*')

plt.tight_layout()
plt.savefig(plot_file, dpi=300)

