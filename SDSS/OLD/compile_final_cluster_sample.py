"""Combine base and xseed sample for final clusters."""

import numpy as np
from astropy.table import Table
import h5py as h5

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

base_cluster_file = f'{data_dir}/WBJ0-BaseClusterCatalogue.hdf5' 

xseedval_file = (
	f'{data_dir}/'
	'SeedValuesNoM_WBJ_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM_XSeeds-0.hdf5'
)
xseed_file = f'{data_dir}/XSeedsNoM-0.dat'

output_file = f'{data_dir}/CombinedClusterSample-0.hdf5'
output_file_table = f'{data_dir}/CombinedClusterSample-0.dat'


# ====================================================================

def load(file):
    data = {}
    with h5.File(file, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data

xseeds = Table.read(xseed_file, format='ascii')
xseedval = load(xseedval_file)
nx = len(xseeds)

basecl = load(base_cluster_file)

clusters = {}
ind_xshortlist = xseeds['ShortlistIndex']
for key in [
	'IndividualMasses', 'Weights', 'LogMass16', 'LogMass50', 'LogMass84']:
    clusters[key] = np.concatenate((basecl[key], xseedval[key][ind_xshortlist]))
for key in ['RA', 'DEC', 'Redshift', 'CenFlag']:
    clusters[key] = np.concatenate((basecl[key], xseeds[key]))
for key in [
	'KCentral', 'NCentral', 'PCentral', 'LogMstar', 'SpecObjID', 'GalaxyIndex']:
    clusters[key] = np.concatenate((basecl[key], np.zeros(nx, dtype=int) - 1))

# For SeedIndex, we assign negative values with pedestal 200 for xseeds.
# SourceCode for XSeeds is -10.
clusters['SeedIndex'] = np.concatenate(
	(basecl['SeedIndex'], -200 - np.arange(nx)))
clusters['SourceCode'] = np.concatenate(
	(basecl['SourceCode'], np.zeros(nx, dtype=int) - 10))

clusters['WeightEdges'] = basecl['WeightEdges']

with h5.File(output_file, 'w') as o:
    for key in clusters:
        o[key] = clusters[key]

cl_tab = Table()
for key in ['SeedIndex', 'RA', 'DEC', 'Redshift', 'CenFlag', 'LogMass16',
            'LogMass50', 'LogMass84', 'PCentral']:
    cl_tab[key] = clusters[key]
cl_tab.write(output_file_table, format='ascii', overwrite=True)
