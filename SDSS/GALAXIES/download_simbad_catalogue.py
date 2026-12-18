"""Download a SIMBAD catalogue around PHOTX sources."""

import numpy as np
from astroquery.simbad import Simbad
from astropy.table import Table, vstack
from astropy import units as u
from astropy.coordinates import SkyCoord
from pdb import set_trace
import os

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'
photx = Table.read(f'{data_dir}/PhotxCombined.dat', format='ascii')
c_p = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg, frame='icrs')
print(f"Read PHOTX catalogue {len(c_p)} entries.")

simbad = Simbad()
simbad.add_votable_fields(
    'otype', 'sp_type', 'alltypes',
    'rvz_err', 'rvz_nature', 'rvz_qual', 'rvz_redshift', 'rvz_redshift_prec',
    'rvz_type'
)

print(f"Now querying SIMBAD...", flush=True)

lims = list(np.arange(0, len(c_p), 100000)) #0000))
lims.append(len(c_p))
lims = np.array(lims)
print(lims)

nbatches = len(lims) - 1

simresult_all = None

for ibatch in range(nbatches):

    batch_file = f'{data_dir}/SIMBAD-temp.{ibatch}'
    if os.path.isfile(batch_file):
        simresult = Table.read(batch_file, format='ascii')
    else:
        start, end = lims[ibatch], lims[ibatch+1]

        print(f"Querying batch {ibatch} [{start} --> {end}]...", flush=True)

        c_p_curr = c_p[start:end]
        simresult = simbad.query_region(c_p_curr, radius=5*u.arcsec)
        simresult.write(batch_file, format='ascii', overwrite=True)
        
        print(f"   ... received results, appending...", flush=True)
    
    if simresult_all is None:
        simresult_all = simresult
    else:
        simresult_all = vstack((simresult_all, simresult))

        
print(f"Done assembling SIMBAD matches, writing output...")
simresult_all.write(f'{data_dir}/SIMBADCombined_raw.dat', format='ascii')

print(f"Done!")


