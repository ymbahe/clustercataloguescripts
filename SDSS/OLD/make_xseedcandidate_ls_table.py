import numpy as np
from astropy.table import Table

cat_file ='/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/XseedCandidates_3.dat'
index_file = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/XSeedCandidateIndices_3.dat'

output_file = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/XseedCheckData_3.dat'

cat = Table.read(cat_file, format='ascii')
idata = Table.read(index_file, format='ascii')
index = idata['Index']

subcat = cat[index]
subcat.write(output_file, format='ascii', overwrite=True)

with open(output_file + '.ls', 'w') as o:
    o.write('RA, DEC, NAME\n')
    for ii, i in enumerate(index):
        text = f"{subcat['RA'][ii]}, {subcat['DEC'][ii]}, {i}\n"
        o.write(text) 
