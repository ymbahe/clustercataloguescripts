"""Extract the base VCLASS table from existing one, but for newly selected galaxies.

Started 1 Oct 2026.
"""

import numpy as np
from astropy.table import Table

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'

bit = 'S3-10p9'
bitshort = 'S3'

old_vc_full_file = f'{data_dir}/Visual_Classification_{bit}-J26-all.dat'
new_ss_file = f'{data_dir}/{bit}-SuperSeeds-Initial.dat'

output_file = f'{data_dir}/{bit}-SuperSeeds_Visual-Classification-O26.dat'

ss = Table.read(new_ss_file, format='ascii')
old_vc_full = Table.read(old_vc_full_file, format='ascii')

new_vc = old_vc_full[ss['SeedIndex']]

new_vc.write(output_file, format='ascii', overwrite=True)

