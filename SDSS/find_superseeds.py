"""Find the superseeds for further analysis."""

import numpy as np
import h5py as h5
from astropy.table import Table

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

bit = 'S3-10p9'

seed_file = f'{data_dir}/{bit}-Seeds.dat'
#seedvalue_file = f'{data_dir}/{bit}-SeedValues-Corrected.hdf5'
seedvalue_file = f'{data_dir}/{bit}-SeedValues.hdf5'
superseed_file = f'{data_dir}/{bit}-SuperSeeds-Initial.dat'

logm200_min = 14.0
z_min = 0.075
z_max = 0.100

# ======================================================================

def load(file):
    data = {}
    with h5.File(file, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data

# ----------------------------------------------------------------------

# Load seeds and seed values
print(f"Load seeds and seed values...")
seeds = Table.read(seed_file, format='ascii')
seedvalues = load(seedvalue_file)
if len(seedvalues['LogMass50']) != len(seeds):
	raise ValueError("Inconsistent length of seeds and seed values!")

print(f"Identify superseeds...")
ind_superseed = np.nonzero(
	(seedvalues['LogMass50'] > logm200_min)
	& (seeds['Redshift'] > z_min) & (seeds['Redshift'] < z_max)
)[0]
print("   ... number of superseeds:", len(ind_superseed))

# Write out separate superseed table
sseeds = seeds[ind_superseed]
sseeds['SeedIndex'] = ind_superseed
for key in ['LogMass50', 'LogMass16', 'LogMass84', 'PCentral']:
	sseeds[key] = seedvalues[key][ind_superseed]

print(f"Writing output to {superseed_file}...")
sseeds.write(superseed_file, format='ascii', overwrite=True)
sseeds.write(superseed_file + '.csv', format='csv', overwrite=True)

print(f"Write LegacySurvey catalogue...")

with open(superseed_file + '.ls', 'w') as o:
    o.write('RA, DEC, NAME\n')
    for ii, i in enumerate(sseeds['SeedIndex']):
        text = f"{sseeds['RA'][ii]}, {sseeds['DEC'][ii]}, {i} / {sseeds['LogMass50'][ii]:.2f}\n"
        o.write(text) 

print(f"Done!")
