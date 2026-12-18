"""Add a new partial file to an existing vclassfull."""

import numpy as np
from astropy.table import Table

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

vclass_full_file = f'{data_dir}/Visual_Classification_S3-10p9-J26-all.dat'
vclass_add_file = f'{data_dir}/S3-10p9-SuperSeedsJ26_VisualClassification.dat'

vclass_full = Table.read(vclass_full_file, format='ascii')
vclass = Table.read(vclass_add_file, format='ascii')
for key in ['Index', 'SeedIndex', 'CenFlag', 'CenSeed', 'Problem',
	        'Comment', 'Interloper']:
    vclass_full[key][vclass['SeedIndex']] = vclass[key][...]

print(f"Updating VCLASS file at '{vclass_full_file}'...")
vclass_full.write(vclass_full_file, format='ascii', overwrite=True)
