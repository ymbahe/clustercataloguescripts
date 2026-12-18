"""Start new master vclass file."""

import numpy as np
from astropy.table import Table

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

bit = 'S3-10p9'

vclass_file = f'{data_dir}/{bit}-SuperSeeds_Visual-Classification-O26.dat'
seed_file = f'{data_dir}/{bit}-Seeds.dat'
output_file = f'{data_dir}/{bit}-Visual-Classification-O26-all.dat'

vclass = Table.read(vclass_file, format='ascii')
seeds = Table.read(seed_file, format='ascii')

vclass_full = Table()
for key in ['Index', 'SeedIndex', 'CenFlag', 'CenSeed', 'Problem',
	        'Comment', 'Interloper']:
    vclass_full[key] = np.zeros(len(seeds), dtype=int) - 1
    vclass_full[key][vclass['SeedIndex']] = vclass[key][...]

print(f"Writing full VCLASS file to '{output_file}'...")
vclass_full.write(output_file, format='ascii', overwrite=True)
