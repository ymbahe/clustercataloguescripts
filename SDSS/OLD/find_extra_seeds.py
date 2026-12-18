"""Find extra cluster seeds that do not appear in the WJGal catalogue.

We do this by matching the base cluster catalogue to the Yang and X-ray
catalogues and identifying unmatched entries in the latter.
"""

import numpy as np
import h5py as h5
from astropy.table import Table
from astropy.coordinates import SkyCoord, search_around_sky
from astropy import units as u

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'
xray_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/Xray'

basecat_file = f'{data_dir}/WBJ0-BaseClusterCatalogue.hdf5'
xraycat_file = f'{xray_dir}/XrayClustersCombined_z0p000-0p025.dat'
yangcat_file = f'{data_dir}/YangGroupCatalogue_0p000-0p025_M0.dat'
unmatched_xray_sources_file = f'{data_dir}/UnmatchedXraySources_0.dat'

output_file = f'{data_dir}/XseedCandidates_0.dat'

yang_logm_min = 13.5
z_min = 0.000
z_max = 0.025

# =====================================================================

bcat = {}
with h5.File(basecat_file, 'r') as f:
	for key in f:
		bcat[key] = f[key][...]
xray = Table.read(xraycat_file, format='ascii')
yang = Table.read(yangcat_file, format='ascii')


# ----------- Identify massive unmatched Yang+ groups ----------------

print("Find unmatched massive Yang groups...")
ind_ymgrp = np.nonzero(
	(yang['LogHaloMassMstar'] > yang_logm_min)
	& (yang['Redshift'] > z_min) & (yang['Redshift'] < z_max)
)[0]
print(f"   ... total of {len(ind_ymgrp)} massive groups in the catalogue...")

# Find subset of Yang groups that are > 60' away from nearest base cluster
c_yang = SkyCoord(
	ra=yang['RA'][ind_ymgrp] * u.deg, dec=yang['DEC'][ind_ymgrp] * u.deg)
c_base = SkyCoord(ra=bcat['RA'] * u.deg, dec=bcat['DEC'] * u.deg)

idx, sep, _ = c_yang.match_to_catalog_sky(c_base)
ind_unmatched = np.nonzero(sep > 60 * u.arcmin)[0]
yangu = yang[ind_ymgrp[ind_unmatched]]
print(f"   ... identified {len(ind_unmatched)} unmatched Yang groups.")

# ---------- Identify unmatched X-ray sources ---------------------

ux_cat = Table.read(unmatched_xray_sources_file, format='ascii')
print(f"Loaded {len(ux_cat)} unmatched X-ray indices")
ux = xray[ux_cat['Index']]

# Need to reject duplicates with unmatched Yang groups
c_ux = SkyCoord(ra=ux['RA'] * u.deg, dec=ux['DEC'] * u.deg)
c_yangu = SkyCoord(ra=yangu['RA'] * u.deg, dec=yangu['DEC'] * u.deg)
idx, sep, _ = c_ux.match_to_catalog_sky(c_yangu)

ind_unmatched_ux = np.nonzero(sep > 30.0 * u.arcmin)[0]
print(f"   ... out of them, {len(ind_unmatched_ux)} are far from unmatched "
	"Yang groups.")

xcand = Table()
xcand['RA'] = np.concatenate((yangu['RA'], ux['RA'][ind_unmatched_ux]))
xcand['DEC'] = np.concatenate((yangu['DEC'], ux['DEC'][ind_unmatched_ux]))
xcand['Source'] = np.concatenate((['Yang'] * len(yangu), ['Xray'] * len(ind_unmatched_ux)))
xcand['SourceIndex'] = np.concatenate((ind_ymgrp[ind_unmatched], ux_cat['Index'][ind_unmatched_ux]))
xcand.write(output_file, format='ascii')




