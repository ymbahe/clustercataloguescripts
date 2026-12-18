"""Clean the photometric master catalogue (PhotX), excluding non-galaxies.

Extracted from `SDSS-CompletenessForSeeds_March26.ipynb`.
"""

from astropy.table import Table
import numpy as np

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

input_file = 'PhotX_D26.fits'
output_file = 'PhotoCX_D26.fits'

# Load the input table
photx = Table.read(f'{data_dir}/{input_file}', format='fits')
print(f"Full PhotX catalogue has {len(photx)} entries.")

# Compute the extinction-corrected r-band magnitude
photx['mr'] = photx['petroMag_r'] - photx['extinction_r']

# Cut 1: extinction-corrected (Petrosian) r-band magnitude brighter than 17.6
ind_bright = np.nonzero(photx['mr'] < 17.6)[0]
photb = photx[ind_bright]
print(f"There are {len(photb)} entries remaining after magnitude cut (17.6).")

# Cut 2: Intermediate difference between model and PSF magnitudes (r)
yhigh = np.clip(5.5 - (photb['mr'] - 13) * 2/3, 3.5, None)
ylow = np.clip(2.2 - (photb['mr'] - 13) * 0.5, 0.5, None)
yq = (photb['psfmag_r'] - photb['modelmag_r'])
ind_magrat = np.nonzero((yq > ylow) & (yq < yhigh))[0]
phots = photb[ind_magrat]
print(f"There are {len(phots)} entries remaining after cutting on difference "
	  f"between model and PSF magnitude.")

# Cut 3: Reasonably low Petrosian radius
xq = (phots['mr'])
yq = (np.log10(phots['petror50_r']))
yhigh = np.clip(1.4 - (xq - 13) * 0.5/3, 0.8, None)
ind_petrorad = np.nonzero((yq < yhigh))[0]
photss = phots[ind_petrorad]
print(f"There are {len(photss)} entries remaining after cutting on PetroR50.")

# Cut 4: Not saturated
photc = photss#[ind_nonsat]
ind_nonsat = np.nonzero(photc['flags'] & 2**18 == 0)[0]
photc['SaturFlag'] = np.zeros(len(photc), dtype=int) + 1
photc['SaturFlag'][ind_nonsat] = 0
print(f"There are {len(ind_nonsat)} unsaturated objects.")

print(f"In the final catalogue, {np.count_nonzero(photc['SpecSource'] > 0)} "
	  f"entries have a spectroscopic redshift.")

photc.write(f"{data_dir}/{output_file}", format='fits', overwrite=True)

print(f"Done!")