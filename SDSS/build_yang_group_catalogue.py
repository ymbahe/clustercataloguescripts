"""Extract groups from the Yang et al. catalogue.

Specifically, we use the `modelB' variant, which uses model magnitudes and
combines SDSS + ancillary redshifts for the group finding.
"""

import numpy as np
from astropy.table import Table

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

yang_group_file = f'{data_dir}/Yang07/group_DR7/modelB_group'
yang_galaxy_file = f'{data_dir}/Yang07/group_DR7/imodelB_1'
output_file = f'{data_dir}/YangGroupCatalogue_0p005-0p105_M13.dat'

# Minimum log halo mass of extracted groups
logm_min = 13.0

# Minimum and maximum redshift of extracted groups
z_min = 0.005
z_max = 0.105

# ====================================================================

# Load raw Yang group catalogue
yang = Table.read(yang_group_file, format='ascii')

# Extract important columns with meaningful names
yang['ID'] = yang['col1']
yang['RA'] = yang['col2']
yang['DEC'] = yang['col3']
yang['Redshift'] = yang['col4']
yang['GroupLum'] = yang['col5']
yang['GroupMstar'] = yang['col6']
yang['LogHaloMassLum'] = yang['col7']
yang['LogHaloMassMstar'] = yang['col8']
yang['EdgeFraction'] = yang['col11']
yang['FlagLumMass'] = yang['col12']
yang['FlagMstarMass'] = yang['col13']

for ii in range(1, 14):
    del yang[f'col{ii}']


# Extract groups
ind_grp = np.nonzero(
	(yang['ID'] > 0)
	& (yang['EdgeFraction'] > 0.6)
    & (yang['LogHaloMassMstar'] > logm_min)
    & (yang['Redshift'] > z_min) & (yang['Redshift'] < z_max)
)[0]
print(f"There are {len(ind_grp)} selected groups.")

#ygx = Table.read(yang_galaxy_file, format='ascii')
#for iigrp, igrp in enumerate(ind_grp):
#    ind_gal = np.nonzero(ygx['col3'] == yang['ID'][igrp])[0]
#    if len(ind_gal) == 0: set_trace()
#    ind_mm = np.nonzero(ygx['col5'][ind_gal] == 1)[0]
#    if len(ind_mm) != 1: set_trace()


ygrp = yang[ind_grp]
ygrp.write(output_file, format='ascii', overwrite=True)
