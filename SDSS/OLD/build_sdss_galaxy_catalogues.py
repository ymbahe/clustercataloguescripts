"""Build the SDSS (Wisconsin) input catalogues."""

import numpy as np
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.cosmology import Planck18
from astropy.table import Table

from pdb import set_trace

def load(file):
    hdul = fits.open(file)
    return hdul[1].data

# ------ Input files -------

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

# Legacy survey catalogue
legacy_cat_file = f'{data_dir}/wisconsin_pca_bc03-26.fits'

# BOSS survey catalogue
boss_cat_file = f'{data_dir}/wisconsin_pca_bc03-DR12-boss.fits'

output_file_full = f'{data_dir}/WisconsinGalaxiesFull.dat'
output_file_lowz = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p050-0p080-M10p5.dat'

z_min = 0.050   # should be 0.015
z_max = 0.080
logm_min = 10.5

# ======================================================

wbc = load(legacy_cat_file)
wbcb = load(boss_cat_file)

def find_unique_boss_galaxies(ind_legacy, ind_boss):
	# Need to find and exclude BOSS galaxies that are duplicates of LEGACY...
	leg_c = SkyCoord(
		ra=wbc['RA'][ind_legacy]*u.degree, dec=wbc['DEC'][ind_legacy]*u.degree,
		frame='icrs'
	)
	boss_c = SkyCoord(
		ra=wbcb['RA'][ind_boss]*u.degree, dec=wbcb['DEC'][ind_boss]*u.degree,
		frame='icrs'
	)
	idx, sep, _ = leg_c.match_to_catalog_sky(boss_c)
	sep_arcsec = sep.to('arcsec').value
	ind_good = np.nonzero(sep_arcsec < 1)[0]
	print(f"Identified {len(ind_good)} matches between Legacy and BOSS.")

	idx_boss = ind_boss[idx[ind_good]]
	idx_leg = ind_legacy[ind_good]

	print("Identified duplicates in BOSS:")
	for ii in range(len(ind_good)):
	    print(
	    	wbc['SpecObjID'][idx_leg[ii]],
	    	wbc['Z'][idx_leg[ii]],
	    	wbcb['Z'][idx_boss[ii]],
	    	wbc['Z'][idx_leg[ii]] - wbcb['Z'][idx_boss[ii]]
	    )

	ind_nodupl = np.nonzero(~np.isin(ind_boss, idx_boss))[0]
	ind_boss_new = ind_boss[ind_nodupl]
	print(f"There are {len(ind_boss_new)} new BOSS galaxies to include.")

	return ind_boss_new


# First part: mostly full catalogue
print(f"Compile full catalogue...")

ind_legacy = np.nonzero(
    (wbc['SPECPRIMARY'] == 1)
    & (wbc['WARNING'] == 0)
)[0]
print(f"{len(ind_legacy)} galaxies in Legacy.")

ind_boss = np.nonzero(
    (wbcb['SPECPRIMARY'] == 1)
    & (wbcb['WARNING'] == 0)
)[0]
print(f"{len(ind_boss)} galaxies in BOSS.")

ind_boss = find_unique_boss_galaxies(ind_legacy, ind_boss)

wg = Table()
wg['RA'] = np.concatenate((wbc['RA'][ind_legacy], wbcb['RA'][ind_boss]))
wg['DEC'] = np.concatenate((wbc['DEC'][ind_legacy], wbcb['DEC'][ind_boss]))
wg['Redshift'] = np.concatenate((wbc['Z'][ind_legacy], wbcb['Z'][ind_boss]))
wg.write(output_file_full, format='ascii', overwrite=True)


# Second part: only selected galaxies, for halo finding
print(f"Selected galaxies for halo finding...")

ind_legacy_gal = np.nonzero(
    (wbc['MSTELLAR_MEDIAN'] > logm_min)
    & (wbc['Z'] > z_min) & (wbc['Z'] < z_max)
    #& (pss['REDUCEDCHI2'] < 5)
    & (wbc['SPECPRIMARY'] == 1)
    & (wbc['WARNING'] == 0)
)[0]
print(f"{len(ind_legacy_gal)} galaxies in Legacy.")

ind_boss_gal = np.nonzero(
    (wbcb['MSTELLAR_MEDIAN'] > logm_min)
    & (wbcb['Z'] > z_min) & (wbcb['Z'] < z_max)
    #& (pss['REDUCEDCHI2'] < 5)
    & (wbcb['SPECPRIMARY'] == 1)
    & (wbcb['WARNING'] == 0)
)[0]
print(f"{len(ind_boss_gal)} galaxies in BOSS.")

ind_boss_gal = find_unique_boss_galaxies(ind_legacy_gal, ind_boss_gal)

wg = Table()
wg['RA'] = np.concatenate(
	(wbc['RA'][ind_legacy_gal], wbcb['RA'][ind_boss_gal]))
wg['DEC'] = np.concatenate(
	(wbc['DEC'][ind_legacy_gal], wbcb['DEC'][ind_boss_gal]))
wg['Redshift'] = np.concatenate(
	(wbc['Z'][ind_legacy_gal], wbcb['Z'][ind_boss_gal]))
wg['ZError'] = np.concatenate(
	(wbc['Z_ERR'][ind_legacy_gal], wbcb['Z_ERR'][ind_boss_gal]))
wg['LogMstar'] = np.concatenate(
	(wbc['MSTELLAR_MEDIAN'][ind_legacy_gal],
	 wbcb['MSTELLAR_MEDIAN'][ind_boss_gal])
	)
wg['SourceCode'] = np.zeros(len(wg['RA']), dtype=int)
wg['SourceCode'][len(ind_boss_gal) :] = 1
wg['SpecObjID'] = np.concatenate(
	(wbc['SPECOBJID'][ind_legacy_gal], wbcb['SPECOBJID'][ind_boss_gal]))

wg.write(output_file_lowz, format='ascii', overwrite=True)
