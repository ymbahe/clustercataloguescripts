"""Compile stellar masses for all objects in the spetroscopic SDSS catalogue.

This is branched off from `SDSS-build-spec-sample_March26.ipynb`.
"""

import numpy as np
from astropy.table import Table, vstack

from pdb import set_trace

# Set the data directory and input file
data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
data_dir_desi = '/Users/ybahe/Projects/ClusterCatalogues/DATA/DESI/'
specmaster_file = 'SpecMaster_D26.fits'
specmaster_output_file = 'SpecMasterPlus_D26'
output_file = 'SpecGalCatalogueBasic_D26.fits'

write_specmaster_output_file = True

# Load the input SpecMaster catalogue
print(f"Load SpecMaster catalogue...")
specmaster = Table.read(f'{data_dir}/{specmaster_file}', format='fits')
print(f"   ... done [N = {len(specmaster)}]")

# ========= Ingest stellar masses from other catalogues ========

# 1) Wisconsin (Legacy & BOSS). We already have the catalogue indices for
# these, from the spectroscopic redshift ingestion.
print(f"Incorporate Wisconsin catalogues...")
specmaster['LogMstarWBJ'] = np.zeros(len(specmaster)) - 1

wbc = Table.read(f'{data_dir}/wisconsin_pca_bc03-26.fits', format='fits')
wbcb = Table.read(f'{data_dir}/wisconsin_pca_bc03-DR12-boss.fits', format='fits')

ind_wbj = np.nonzero(specmaster['SpecSourceIndexWiscBOSS'] >= 0)[0]
specmaster['LogMstarWBJ'][ind_wbj] = (
	wbcb['MSTELLAR_MEDIAN'][specmaster['SpecSourceIndexWiscBOSS'][ind_wbj]])

ind_wbj = np.nonzero(specmaster['SpecSourceIndexWiscLegacy'] >= 0)[0]
specmaster['LogMstarWBJ'][ind_wbj] = (
	wbc['MSTELLAR_MEDIAN'][specmaster['SpecSourceIndexWiscLegacy'][ind_wbj]])

# 2) DESI-FSF
print(f"Incorporate DESI-FSF...")
specmaster['LogMstarFSF_raw'] = np.zeros(len(specmaster)) - 1

desi = Table.read(f'{data_dir_desi}/DESI-specz.fits', format='fits')
fsf = Table.read(f'{data_dir_desi}/DESI-Mstar-FSF.fits', format='fits')

# Find galaxies with a DESI Match
ind_desi = np.nonzero(specmaster['SpecSourceIndexDESI'] >= 0)[0]

# Find the subset of these galaxies with a DESI-->FSF match
ind_fsf = desi['IdxFSF'][specmaster['SpecSourceIndexDESI'][ind_desi]]
subind_fsf = np.nonzero(ind_fsf >= 0)[0]
ind_desi = ind_desi[subind_fsf]
ind_fsf = ind_fsf[subind_fsf]

# Original (but h-corrected) and offset-corrected masses.
# See plot `SDSS-mass-comparison_FSFraw-WBJ.pdf` for the offset value.
specmaster['LogMstarFSF_raw'][ind_desi] = fsf['LogMstar'][ind_fsf]
specmaster['LogMstarFSF'] = np.zeros(len(specmaster)) - 1
specmaster['LogMstarFSF'][ind_desi] = (
	specmaster['LogMstarFSF_raw'][ind_desi] - np.log10(0.6766) - 0.02)

# 3) Stellar masses from kcorrect.
print(f"Incorporate kcorrect masses...")
kresult7 = Table.read(f'{data_dir}/KCorrectTableDR7-D26.fits', format='fits')
kresult19 = Table.read(f'{data_dir}/KCorrectTableDR19-D26.fits', format='fits')

# Now integrate the resulting masses (and r-band cmodelmags) into the
# specmaster catalogue. Because the `kresult` tables do *not* cover the entire
# specmaster catalogue, we have to be a bit careful in how to insert them.
kobjid7 = Table.read(
		f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR7.dat', format='ascii')
ind_in_7 = kobjid7['SMID']
kobjid19 = Table.read(
		f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR19.dat', format='ascii')
ind_in_19 = kobjid19['SMID']

specmaster['cmodelmag_r_dr19'] = np.zeros(len(specmaster)) - 1
specmaster['cmodelmag_r_dr19'][ind_in_19] = kresult19['cmodelmag_r']
specmaster['cmodelmag_r_dr7'] = np.zeros(len(specmaster)) - 1
specmaster['cmodelmag_r_dr7'][ind_in_7] = kresult7['cmodelmag_r']

specmaster['LogMstarKC7C_raw'] = np.zeros(len(specmaster)) - 1
specmaster['LogMstarKC7C_raw'][ind_in_7] = kresult7['LogMstarC']
specmaster['LogMstarKC19C_raw'] = np.zeros(len(specmaster)) - 1
specmaster['LogMstarKC19C_raw'][ind_in_19] = kresult19['LogMstarC']

# For completeness, we also integrate the `modelmag` equivalents of kcorrect
# masses, although they are not used for the halo mass analysis
specmaster['LogMstarKC7M_raw'] = np.zeros(len(specmaster)) - 1
specmaster['LogMstarKC7M_raw'][ind_in_7] = kresult7['LogMstarM']
specmaster['LogMstarKC19M_raw'] = np.zeros(len(specmaster)) - 1
specmaster['LogMstarKC19M_raw'][ind_in_19] = kresult19['LogMstarM']

# Apply an empirical correction to the kcorrect masses, to align them to
# Wisconsin PCA. See figure `SDSS-KCorrectMasses_WBJcalibration-paper.png`
# for the origin of the fit coefficients.
specmaster['LogMstarKC19C'] = np.copy(specmaster['LogMstarKC19C_raw'])
specmaster['LogMstarKC7C'] = np.copy(specmaster['LogMstarKC7C_raw'])
specmaster['LogMstarKC19M'] = np.copy(specmaster['LogMstarKC19M_raw'])
specmaster['LogMstarKC7M'] = np.copy(specmaster['LogMstarKC7M_raw'])

corr_19c = 0.787 - 0.086 * specmaster['LogMstarKC19C_raw']
corr_7c = 0.911 - 0.098 * specmaster['LogMstarKC7C_raw']
corr_19m = 0.714 - 0.078 * specmaster['LogMstarKC19M_raw']
corr_7m = 0.817 - 0.088 * specmaster['LogMstarKC7M_raw']

specmaster['LogMstarKC19C'][ind_in_19] -= corr_19c[ind_in_19]
specmaster['LogMstarKC7C'][ind_in_7] -= corr_7c[ind_in_7]
specmaster['LogMstarKC19M'][ind_in_19] -= corr_19m[ind_in_19]
specmaster['LogMstarKC7M'][ind_in_7] -= corr_7m[ind_in_7]

# Ok, we have all masses now. Find min and max for each object. To handle
# missing values here, we set them to NaN
print(f"Find min and max masses for each object...")
mmwbj = specmaster['LogMstarWBJ']
mmwbj[mmwbj <= 0] = np.nan

mmfsf = specmaster['LogMstarFSF']
mmfsf[mmfsf <= 0] = np.nan

mmkc19 = specmaster['LogMstarKC19C']
mmkc19[mmkc19 <= 0] = np.nan

mmkc7 = specmaster['LogMstarKC7C']
mmkc7[mmkc7 <= 0] = np.nan

masses = np.vstack((mmwbj.data, mmfsf.data, mmkc19.data, mmkc7.data)).T
specmaster['MMin'] = np.nanmin(masses, axis=1)
specmaster['MMax'] = np.nanmax(masses, axis=1)

# Check: how many galaxies have no masses at all? This should only bring up
# four galaxies. Two (#0, 2) have z $\approx$ 0 and are visually clearly (#0)
# or likely (#2) stars. #1 is a fairly small galaxy near a bright star and 
# outside the redshift of interest (0.13). #3 is a (very) small blue dwarf,
# clearly well below any mass scale of relevance here and not in any sort of
# group/cluster. In short, we can safely ignore all four of these.
ind_nomass = np.nonzero(specmaster['MMax'] * 0 != 0)[0]
print(f"The following SpecMaster objects have no valid mass:", ind_nomass)

# Going forward, we only consider galaxies in the redshift range [0.001, 0.11]
# and with a (maximum) non-zero mass.
ind_specgal_main = np.nonzero(
	(specmaster['Redshift'] > 0.001) & (specmaster['Redshift'] < 0.11)
	& (specmaster['MMax'] > 0)
)[0]
print(f"Out of {len(specmaster)} objects, {len(ind_specgal_main)} "
	  f"satisfy the SpecGal selection")

# Write the result
specgal = specmaster[ind_specgal_main]

# Re-order the catalogue, so that 'new entries' are at the end
specgal_orig = Table.read(
	f'{data_dir}/SpecGalCatalogueBasic.fits', format='fits')
ind_not_in_orig = np.nonzero(
	~np.isin(specgal['objid'], specgal_orig['objid']))[0]
ind_in_orig = np.nonzero(np.isin(specgal['objid'], specgal_orig['objid']))[0]
print(f"There are {len(ind_not_in_orig)} new objects, "
	  f"{len(ind_in_orig)} are in common with the old SpecGal catalogue.")
specgal_main = specgal[ind_in_orig]
specgal_coda = specgal[ind_not_in_orig]
specgal = vstack((specgal_main, specgal_coda))

print(f"Write result...")
specgal.write(f'{data_dir}/{output_file}', format='fits', overwrite=True)

if write_specmaster_output_file:
	specmaster.write(f'{data_dir}/{specmaster_output_file}', format='fits',
		overwrite=True)

print(f"Done!")