"""Build the SDSS photometry catalogue.

Extracted from `SDSS-build-photo-sample.ipynb`. See there for additional notes
and tests.
"""

import numpy as np
from astropy.table import Table, vstack
import astropy.units as u
from astropy.coordinates import SkyCoord

# Maximum separation of PhotC and PhotX objects from a spectroscopic tracer,
# in arcmin (default: 10.0 for PhotC, 60.0 for PhotX)
max_sep_photc_arcmin = 10.0
max_sep_photx_arcmin = 60.0

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
desi_data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/DESI/'

# Load the DR7 and DR19 photometry catalogues and sort them by ObjID
photo_raw_dr19 = Table.read(f'{data_dir}/GALBASE_DR19_ymbahe.fit', format='fits')
photo_raw_dr7 = Table.read(f'{data_dir}/GALBASE_DR7_ymbahe.fit', format='fits')

sorter_7 = np.argsort(photo_raw_dr7['objid'])
sorter_19 = np.argsort(photo_raw_dr19['objid'])
photo_raw_dr19 = photo_raw_dr19[sorter_19]
photo_raw_dr7 = photo_raw_dr7[sorter_7]

print(f"There are {len(photo_raw_dr7)} objects in DR7 "
	  f"and {len(photo_raw_dr19)} in DR19.")

# Form the union of DR19 and DR7 by identifying bijective matches within
# 3 arcsec. Objects with a bijective match occur in both DRs, others only in
# one. For the union, we take everything from DR19 plus the 'only-DR7' subset 
# from DR7.

c_7 = SkyCoord(
	ra=photo_raw_dr7['ra'] * u.deg, dec=photo_raw_dr7['dec'] * u.deg)
c_19 = SkyCoord(
	ra=photo_raw_dr19['ra'] * u.deg, dec=photo_raw_dr19['dec'] * u.deg)

idx, sep, _ = c_7.match_to_catalog_sky(c_19)
idxr, sepr, _ = c_19.match_to_catalog_sky(c_7)
ind = np.nonzero((sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
print(f"Found {len(ind)} bijective matches between DR19 and DR7.")
print(f"   ({len(ind) / len(c_7) * 100:.2f}% of DR7, "
	  f"{len(ind) / len(c_19) * 100:.2f}% of DR19)")

ind_7_only = np.nonzero(~np.isin(np.arange(len(c_7)), ind))[0]
print(f"There are {len(ind_7_only)} sources that are only in DR7 "
	  f"({len(ind_7_only) / len(c_7) * 100:.2f}%).")
ind_19_only = np.nonzero(~np.isin(np.arange(len(c_19)), idx[ind]))[0]
print(f"There are {len(ind_19_only)} sources that are only in DR19 "
	  f"({len(ind_19_only) / len(c_19) * 100:.2f}%).")

# Combine the two DRs (excluding duplicates), and record where each object
# came from
photo_raw_dr19['OriginDR'] = np.zeros(len(photo_raw_dr19), dtype=int) + 19

photo_raw_dr19['IdxDR7'] = np.zeros(len(photo_raw_dr19), dtype=int) - 1
photo_raw_dr19['IdxDR7'][idx[ind]] = ind
photo_raw_dr7['IdxDR7'] = np.arange(len(photo_raw_dr7)) 
photo_raw_dr19['DR7ObjID'] = np.zeros(len(photo_raw_dr19), dtype=int) - 1
photo_raw_dr19['DR7ObjID'][idx[ind]] = photo_raw_dr7['objid'][ind]
photo_raw_dr7['DR7ObjID'] = photo_raw_dr7['objid']
photo_raw_dr7['OriginDR'] = np.zeros(len(photo_raw_dr7), dtype=int) + 7

photo = vstack((photo_raw_dr19, photo_raw_dr7[ind_7_only]))

# For consistency, rename the RA and DEC columns to upper case
photo.rename_column('ra', 'RA')
photo.rename_column('dec', 'DEC')


# ======== Limit the sample to the spectroscopic footprint ===============

# Load the spectroscopic catalogue. We use DR8 here - later DRs mostly add
# non-Legacy spectra, and plausibly also re-observe previous Legacy targets
# that would then no longer be flagged as Main Galaxy Survey targets for their
# spectroscopic primary observation.
specall = Table.read(f'{data_dir}/SpecGalDR8_ymbahe.fit', format='fits')
specall.rename_column('ra', 'RA')
specall.rename_column('dec', 'DEC')

# Identify objects targetted as Legacy or Perseus targets. All others are
# uninteresting (see notebook for more details).
ind_tracer = np.nonzero(
	(specall['legacy_target1'] & 2**6 > 0)
	 | (specall['special_target1'] & 2**37 > 0)
	)[0]
spectracers = specall[ind_tracer]
print(f"Tracer sample has {len(ind_tracer)} elements.")

# Find photometric sources near spectracers
c_t = SkyCoord(ra=spectracers['RA'] * u.deg, dec=spectracers['DEC'] * u.deg)
c_p = SkyCoord(ra=photo['RA'] * u.deg, dec=photo['DEC'] * u.deg)

idx, sep, _ = c_p.match_to_catalog_sky(c_t)

ind_photx = np.nonzero(sep < max_sep_photx_arcmin * u.arcmin)[0]
ind_nophotx = np.nonzero(sep >= max_sep_photx_arcmin * u.arcmin)[0]
photx = photo[ind_photx]
print(f"Reduced photo sample has {len(photx)} members.")


# ========== Ingest spectroscopic redshifts for PhotX sources ==============

# Set up the columns holding the redshift and source indices
photx['SpecSource'] = np.zeros(len(photx), dtype=int)
photx['SpecSourceIndexWiscLegacy'] = np.zeros(len(photx), dtype=int) - 1
photx['SpecSourceIndexWiscBOSS'] = np.zeros(len(photx), dtype=int) - 1
photx['SpecSourceIndexDESI'] = np.zeros(len(photx), dtype=int) - 1
photx['SpecSourceIndexSDSS'] = np.zeros(len(photx), dtype=int) - 1
photx['SpecSourceIndexSIMBAD'] = np.zeros(len(photx), dtype=int) - 1
photx['Redshift'] = np.zeros(len(photx)) - 1

# 1) Wisconsin-Legacy
wbc = Table.read(f'{data_dir}/wisconsin_pca_bc03-26.fits', format='fits')

# Safety check to not inadvertently remove low-z galaxies (ambiguous docs)
assert not np.any((wbc['WARNING'] == 1) & (wbc['Z'] < 0.05))
ind_wb_all = np.nonzero(
    (wbc['SPECPRIMARY'] == 1)
    & (wbc['WARNING'] == 0)
    & (wbc['Z_ERR'] < 0.0003)
)[0]
print(f"Wisconsin-Legacy has {len(ind_wb_all)} objects.")

c_w = SkyCoord(
	ra=wbc['RA'][ind_wb_all] * u.deg, dec=wbc['DEC'][ind_wb_all] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

idx, sep, _ = c_px.match_to_catalog_sky(c_w)
idxr, sepr, _ = c_w.match_to_catalog_sky(c_px)
ind_px = np.nonzero(
	(sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
print(f"Found {len(ind_px)} bijective matches of Wisconsin-Legacy to Photx.")

idx_px_wl = ind_px
idx_wl_px = ind_wb_all[idx[ind_px]]
photx['SpecSource'][idx_px_wl] = 1
photx['Redshift'][idx_px_wl] = wbc['Z'][idx_wl_px]
photx['SpecSourceIndexWiscLegacy'][idx_px_wl] = idx_wl_px

# 2) Wisconsin-BOSS
wbcb = Table.read(f'{data_dir}/wisconsin_pca_bc03-DR12-boss.fits', format='fits')

# Safety check to not inadvertently remove low-z galaxies (ambiguous docs)
assert not np.any((wbcb['WARNING'] == 1) & (wbcb['Z'] < 0.05))
ind_wbb_all = np.nonzero(
    (wbcb['SPECPRIMARY'] == 1)
    & (wbcb['WARNING'] == 0)
    & (wbcb['Z_ERR'] < 0.0003)
)[0]
print(f"Wisconsin-BOSS has {len(ind_wbb_all)} objects.")
c_w = SkyCoord(
	ra=wbcb['RA'][ind_wbb_all] * u.deg, dec=wbcb['DEC'][ind_wbb_all] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

idx, sep, _ = c_px.match_to_catalog_sky(c_w)
idxr, sepr, _ = c_w.match_to_catalog_sky(c_px)
ind_px = np.nonzero(
	(sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
subind_new = np.nonzero(photx['SpecSource'][ind_px] == 0)[0]

photx['SpecSource'][ind_px[subind_new]] = 2
photx['Redshift'][ind_px[subind_new]] = (
	wbcb['Z'][ind_wbb_all[idx[ind_px[subind_new]]]])
photx['SpecSourceIndexWiscBOSS'][ind_px] = ind_wbb_all[idx[ind_px]]

print(f"Found {len(subind_new)} additional bijective matches of "
	  f"Wisconsin-BOSS to PhotX, {len(ind_px)} total.")

# 3) DESI DR1
desi = Table.read(f'{desi_data_dir}/DESI-specz.fits', format='fits')
ind_desi = np.nonzero(desi['RedshiftError'] < 0.0003)[0]

print(f"DESI has {len(ind_desi)} objects.")
c_s = SkyCoord(ra=desi['RA'][ind_desi] * u.deg, dec=desi['DEC'][ind_desi] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

idx, sep, _ = c_px.match_to_catalog_sky(c_s)
idxr, sepr, _ = c_s.match_to_catalog_sky(c_px)
ind_px = np.nonzero((sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
subind_new = np.nonzero(photx['SpecSource'][ind_px] == 0)[0]
print(f"Found {len(subind_new)} additional bijective matches of DESI to Photx.")
print(f"   ({len(ind_px)} total)")

photx['SpecSource'][ind_px[subind_new]] = 3
photx['Redshift'][ind_px[subind_new]] = desi['Redshift'][ind_desi[idx[ind_px[subind_new]]]]
photx['SpecSourceIndexDESI'][ind_px] = ind_desi[idx[ind_px]]

# 4) Other SDSS spectra, from DR19
spec19 = Table.read(f'{data_dir}/SpecGalDR19All_ymbahe.csv', format='csv')
ind_s19 = np.nonzero(
    ((spec19['zwarning'] == 0) | (spec19['zwarning'] == 16))
    & (spec19['zerr'] < 0.0003)
)[0]
print(f"SpecDR19 has {len(ind_s19)} objects.")
c_s = SkyCoord(ra=spec19['ra'][ind_s19] * u.deg, dec=spec19['dec'][ind_s19] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

idx, sep, _ = c_px.match_to_catalog_sky(c_s)
idxr, sepr, _ = c_s.match_to_catalog_sky(c_px)
ind_px = np.nonzero((sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
subind_new = np.nonzero(photx['SpecSource'][ind_px] == 0)[0]
print(f"Found {len(subind_new)} additional bijective matches of SpecDR19 to Photx.")
print(f"   ({len(ind_px)} total)")

photx['SpecSource'][ind_px[subind_new]] = 4
photx['Redshift'][ind_px[subind_new]] = spec19['z'][ind_s19[idx[ind_px[subind_new]]]]
photx['SpecSourceIndexSDSS'][ind_px] = ind_s19[idx[ind_px]]

# 5) SIMBAD
simbad = Table.read(f'{data_dir}/SIMBADCombined_cleaned.dat', format='ascii')
print(f"There are {len(simbad)} entries in SIMBAD catalogue.")

c_s = SkyCoord(ra=simbad['ra'] * u.deg, dec=simbad['dec'] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

idx, sep, _ = c_px.match_to_catalog_sky(c_s)
idxr, sepr, _ = c_s.match_to_catalog_sky(c_px)
ind_px = np.nonzero((sep < 3 * u.arcsec) & (idxr[idx] == np.arange(len(sep))))[0]
subind_new = np.nonzero(photx['SpecSource'][ind_px] == 0)[0]
print(f"Found {len(subind_new)} additional bijective matches of SIMBAD to Photx.")
print(f"   ({len(ind_px)} total)")

photx['SpecSource'][ind_px[subind_new]] = 5
photx['Redshift'][ind_px[subind_new]] = simbad['rvz_redshift'][idx[ind_px[subind_new]]]
photx['SpecSourceIndexSIMBAD'][ind_px] = idx[ind_px]

# 6) Additional ones by hand (NGC 1275, Perseus)
ind_ngc1275 = np.nonzero(
	(np.abs(photx['RA'] - 49.9507) < 0.001)
	& (np.abs(photx['DEC'] - 41.5117) < 0.001)
)[0]
if len(ind_ngc1275) != 1: raise(ValueError)
ind_ngc1275 = ind_ngc1275[0]
photx['SpecSource'][ind_ngc1275] = 6
photx['Redshift'][ind_ngc1275] = 0.017670


# === Finally, pull in the Primary Target flag from DR7 (for convenience) ===

prim_flag = np.zeros(len(photx), dtype=int) - 1

idx_px_p7 = np.nonzero(photx['IdxDR7'] >= 0)[0]
idx_p7_px = photx['IdxDR7'][idx_px_p7]

ind_primgal = np.nonzero(photo_raw_dr7[idx_p7_px]['primTarget'] & 2**6 > 0)[0]
ind_prim = np.nonzero((photo_raw_dr7[idx_p7_px]['primTarget'] > 0))[0]
ind_noprim = np.nonzero(photo_raw_dr7[idx_p7_px]['primTarget'] == 0)[0]

prim_flag[idx_px_p7[ind_noprim]] = 0
prim_flag[idx_px_p7[ind_prim]] = 1
prim_flag[idx_px_p7[ind_primgal]] = 2
photx['PrimFlagDR7'] = prim_flag

print("PrimFlagDR7 values:", np.bincount(photx['PrimFlagDR7'] + 1))
print(f"SpecSource values:", np.bincount(photx['SpecSource']))


# ==== Extract objects with spec-zs ====

ind_specmaster = np.nonzero(photx['SpecSource'] > 0)[0]
print(
	f"There are {len(ind_specmaster)} sources in SpecMaster catalogue "
	f"(with spectra)."
)
specmaster = photx[ind_specmaster]
specmaster['PhotXIndex'] = ind_specmaster


# === Extract subset of galaxies closer to spectracers (for completeness) ===

mean_inter_galaxy_spacing = np.sqrt(8032 / len(spectracers)) * 60
print(f"The mean inter-galaxy spacing is {mean_inter_galaxy_spacing:.2f} arcmin")

c_t = SkyCoord(ra=spectracers['RA'] * u.deg, dec=spectracers['DEC'] * u.deg)
c_px = SkyCoord(ra=photx['RA'] * u.deg, dec=photx['DEC'] * u.deg)

# Only match one way here, as we are not interested in object-by-object
# (bijective) correspondence
idx, sep, _ = c_px.match_to_catalog_sky(c_t)

ind_photc = np.nonzero(sep < max_sep_photc_arcmin * u.arcmin)[0]
photc = photx[ind_photc]
print(f"PhotC sample within spec footprint has {len(photc)} members.")


# =========  Write output ============

photx.write(f'{data_dir}/PhotX_D26.fits', format='fits', overwrite=True)
photc.write(f'{data_dir}/PhotC_D26.fits', format='fits', overwrite=True)
specmaster.write(
	f'{data_dir}/SpecMaster_D26.fits', format='fits', overwrite=True)
