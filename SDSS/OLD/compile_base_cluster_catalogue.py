"""Compile the base catalogue of SDSS clusters, based on (un-)seeds alone."""

import numpy as np
import h5py as h5
from astropy.table import Table
from astropy import units as u
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
import os

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

seed_file = f'{data_dir}/S2-10p55-Seeds.dat'
seedvalue_file = (
	f'{data_dir}/'
	'SeedValues_S2-10p55.hdf5'
)
vclass_file = f'{data_dir}/Visual_Classification_S2-10p55-all.dat'

unseed_file = f'{data_dir}/S2-10p55-UnSeeds.dat'
unseedvalue_file = (
	f'{data_dir}/'
	'SeedValues_S2-10p55_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM_UnSeeds-NoM.hdf5'
)

galaxy_file = f'{data_dir}/SpecGalSelect.fits' #WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat' #WiscLowzGalaxies_Jan26_zmax0p045-0p060-M10p0.dat'

output_file = f'{data_dir}/S2-ClusterCatalogue.hdf5'
plot_file = f'{data_dir}/Clusters-S2_Map.png'

logm200_min = 14.0
z_min = 0.055
z_max = 0.075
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

if os.path.isfile(unseed_file):
    unseeds = Table.read(unseed_file, format='ascii')
    with h5.File(unseedvalue_file, 'r') as f:
	    for key in f:
		    if key == 'WeightEdges':
			    continue
		    unseeds[key] = f[key][...]

else:
        unseeds = None

ind_bonafide = np.nonzero(
    (vclass['CenFlag'] >= cenflag_min)
    & (seeds['LogMass50'] > logm200_min)
    & (seeds['Redshift'] > z_min) & (seeds['Redshift'] < z_max)
)[0]
print(f"Identified {len(ind_bonafide)} bona fide clusters from seeds.")

if unseeds is not None:
        ind_bf_unseeds = np.nonzero(
	        (unseeds['LogMass50'] > logm200_min)
	        & (unseeds['Redshift'] > z_min) & (unseeds['Redshift'] < z_max)
        )[0]
        print(f"Identified {len(ind_bf_unseeds)} bona fide clusters from unseeds.")


wjgal = Table.read(galaxy_file, format='fits')

nb = len(ind_bonafide)
nu = len(ind_bf_unseeds) if unseeds is not None else 0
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
    'CenFlag': np.zeros(ntot, dtype=int) - 1
}

# Concatenate the different data sets. There are slight differences in how
# these look like in the input catalogues, so can't do all in one.

# Multi-dimensional arrays
clusters['IndividualMasses'][:nb, ...] = seeds['IndividualMasses'][ind_bonafide, ...]
clusters['Weights'][:nb, ...] = seeds['Weights'][ind_bonafide, ...]

if unseeds is not None:
        clusters['IndividualMasses'][nb:, ...] = unseeds['IndividualMasses'][ind_bf_unseeds, ...]
        clusters['Weights'][nb:, ...] = unseeds['Weights'][ind_bf_unseeds, ...]

# Single-dimension arrays that exist for both parts
for key in ['LogMass16', 'LogMass50', 'LogMass84', 'RA', 'DEC', 'Redshift']:
    clusters[key][:nb] = seeds[key][ind_bonafide]
    if unseeds is not None:
            clusters[key][nb:] = unseeds[key][ind_bf_unseeds]

# Arrays that only exist for seeds
for key in ['KCentral', 'NCentral', 'PCentral', 'objid', 'GalaxyIndex',
            'LogMstar', 'SpecSource']:
    clusters[key][:nb] = seeds[key][ind_bonafide]

# SeedIndex only really exists for seeds, but we add a value for unseeds too.
clusters['SeedIndex'][:nb] = ind_bonafide
if unseeds is not None:
        clusters['SeedIndex'][nb:] = -100 - ind_bf_unseeds

# Central/satellite flag comes from a different catalogue, and only for seeds.
clusters['CenFlag'][:nb] = vclass['CenFlag'][ind_bonafide]

print(f"Finished compiling cluster catalogue, saving output...")
with h5.File(output_file, 'w') as o:
	for key in clusters:
		o[key] = clusters[key]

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

