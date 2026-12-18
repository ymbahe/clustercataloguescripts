"""Compute the kcorrect stellar masses."""

import numpy as np
import kcorrect.kcorrect
import kcorrect.utils
from astropy.table import Table, vstack
from astropy.cosmology import Planck18
import matplotlib.pyplot as plt

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
specmaster_file = 'SpecMaster_D26.fits'

dr = 7 # 7 or 19

# Define two short helper functions to convert between magnitudes and (linear)
# "maggy" units
def mag_from_maggy(maggy, band):
    if band == 'r':
        b = 1.2e-10
    elif band == 'i':
        b = 1.8e-10
    else:
        raise ValueError(band)
    mag = -2.5 / (np.log(10)) * (np.arcsinh(maggy / (2 * b)) + np.log(b))
    return mag

def maggy_from_mag(mag, band):
    if band == 'r':
        b = 1.2e-10
    elif band == 'i':
        b = 1.8e-10
    else:
        raise ValueError(band)
    maggy = 2 * b * np.sinh(-0.4 * np.log(10) * mag - np.log(b))
    return maggy

def cmodelmag(devmag, expmag, fracdev, band):
    """Compute the cmodel magnitude for a given band"""
    devflux = maggy_from_mag(devmag, band=band)
    expflux = maggy_from_mag(expmag, band=band)
    cmflux = (fracdev * devflux) + (1-fracdev) * expflux
    cmm = mag_from_maggy(cmflux, band=band)
    return cmm

# Load the extended photometry catalogue extracted from CasJobs.
# This must contain the columns 'Redshift', 'ObjID', as well as the
# magnitude, error, and extinction for each of the five bands.

# For DR7, we have the "original" table and an additional 1-element table for
# NGC 1275. Stack both and treat as if they had been uploaded together...
if dr == 7:
	smphot7a = Table.read(
		f'{data_dir}/SpecMasterCatPhotometry_DR7_ymbahe.fit', format='fits')
	smphot7b = Table.read(
		f'{data_dir}/SpecMasterCatPhotometry_DR7_NGC1275_ymbahe.fit', format='fits')
	smp = vstack((smphot7a, smphot7b))

elif dr == 19:
	# For DR19, we just have one table
	smp = Table.read(
		f'{data_dir}/SpecMasterCatPhotometry_DR19_ymbahe.fit', format='fits')
else:
	raise ValueError(f"Invalid DR {dr}!")
smp.rename_column('objid', 'ObjID')

# We need to realign the tables to the ObjID lists extracted from
# `extract_kcorrect_objids.py`. This is necessary because CasJobs does not
# retain the input order when extracting the photometry. Load ObjID list.
if dr == 7:
	specmaster_objid = Table.read(
		f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR7.dat', format='ascii')
elif dr == 19:
	specmaster_objid = Table.read(
		f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR19.dat', format='ascii')
else:
	raise ValueError(f"Invalid DR {dr}!")

# Do the reordering. Because both ObjID lists are permutations of each other,
# we can do this through a simple sort, but check the result to be sure.
assert len(smp) == len(specmaster_objid)
sorter_sm = np.argsort(specmaster_objid['ObjID'])
sorter_ph = np.argsort(smp['ObjID'])

rev_sorter_sm = np.zeros(len(sorter_sm), dtype=int) - 1
rev_sorter_sm[sorter_sm] = np.arange(len(sorter_sm))
rev_sorter_ph = np.zeros(len(sorter_ph), dtype=int) - 1
rev_sorter_ph[sorter_ph] = np.arange(len(sorter_ph))

smp = smp[sorter_ph[rev_sorter_sm]]
max_offset = np.max(np.abs(smp['ObjID'] - specmaster_objid['ObjID']))
print(f"Check: max ObjID offset is {max_offset}")
if max_offset > 0:
	raise ValueError("ObjID matching failure!")

# Pull the redshift from specmaster, which we need to load for that
specmaster = Table.read(f'{data_dir}/{specmaster_file}', format='fits')
smp['Redshift'] = specmaster['Redshift'][specmaster_objid['SMID']]

# Compute cmodel magnitudes if they are not in the catalogue
# (they are only in DR19, not DR7...)
cmm_i = smp['cmodelmag_i'] if 'cmodelmag_i' in smp.columns else cmodelmag(
	smp['devmag_i'], smp['expmag_i'], smp['fracdev_i'], 'i')
cmm_r = smp['cmodelmag_r'] if 'cmodelmag_r' in smp.columns else cmodelmag(
	smp['devmag_r'], smp['expmag_r'], smp['fracdev_r'], 'r')

# Correct cmodel magnitudes for extinction
cmm_i -= smp['extinction_i']
cmm_r -= smp['extinction_r']

# As a safety check, print out the minimum values of the cmodelmags,
# to see whether any of them are -9999.
print(f"Min cmm_i = {np.nanmin(cmm_i)}, min cmm_r = {np.nanmin(cmm_r)}")

# Arrange the 5-band data in array form, as expected by kcorrect. Clip the
# redshift to sensible values to avoid numerical problems (any others would
# be irrelevant for our purposes anyway).
mags = np.vstack((smp['modelmag_u'], smp['modelmag_g'], smp['modelmag_r'], 
	smp['modelmag_i'], smp['modelmag_z'])).T
errs = np.vstack((smp['modelmagerr_u'], smp['modelmagerr_g'],
	smp['modelmagerr_r'], smp['modelmagerr_i'], smp['modelmagerr_z'])).T
exts = np.vstack((smp['extinction_u'], smp['extinction_g'], smp['extinction_r'],
	smp['extinction_i'], smp['extinction_z'])).T
zred = np.clip(smp['Redshift'], 0.0001, 1.0)

# Convert the magnitudes, errors, and extinctions to "maggies" and 
# inverse variances, which is what kcorrect really needs. 
# In some cases the magnitudes are -9999, indicating failures; we exclude
# these galaxies from processing.
ind_bad = np.unique(np.nonzero(mags < 0)[0])
print(f"There are {len(ind_bad)} bad sources, out of {len(smp)}.")
mags[ind_bad, :] = 20
maggies, ivar = kcorrect.utils.sdss_asinh_to_maggies(
	mag=mags, mag_err=errs, extinction=exts)

# Initialize the kcorrect instance. We use the SDSS version, which
# automatically applies the AB magnitude corrections.
kc = kcorrect.kcorrect.KcorrectSDSS()

# Main kcorrect fit, to get the model coefficients. This takes a little while.
coeffs = kc.fit_coeffs(redshift=zred, maggies=maggies, ivar=ivar)

# Compute the derived quantities, which includes in particular the stellar
# mass. For a (typically very small) number of galaxies this gives negative or
# zero mass, so we set these explicitly to NaN.
derived = kc.derived(redshift=zred, coeffs=coeffs)
print(f"There are {np.count_nonzero(derived['mremain'] <= 0)} "
	  f"galaxies with M <= 0.")
logmstar = np.log10(derived['mremain'])
ind_invalid = np.nonzero(derived['mremain'] <= 0)[0]
logmstar[ind_bad] = np.nan
logmstar[ind_invalid] = np.nan

# Alternatively, use the calculated k-correction and mass-to-light ratio for
# the i-band to compute the mass based on cmodelmag.
k = kc.kcorrect(redshift=zred, coeffs=coeffs)
cmodelabsmag_i = cmm_i - Planck18.distmod(zred).to_value() - k[:, 3]
absmagsol_i = 4.53
lum_i = 10**(-0.4 * (cmodelabsmag_i - absmagsol_i))
mtol_i = derived['mtol'][:, 3]
mstar = lum_i * mtol_i

# ... again, treat galaxies with zero or negative mass to avoid issues.
ind_invalid = np.nonzero((mstar <= 0) | (cmm_i < 0))[0]
print(f"There are {len(ind_invalid)} galaxies with cmodelmag_i M <= 0")
logmstar_c = np.log10(mstar)
logmstar_c[ind_invalid] = np.nan
logmstar_c[ind_bad] = np.nan

# To be absolutely sure that there are no infinite masses hainging around
logmstar_c[~np.isfinite(logmstar_c)] = np.nan

# Gather and write the results
kresult = Table()
kresult['ObjID'] = smp['ObjID']
kresult['LogMstarM'] = logmstar
kresult['LogMstarC'] = logmstar_c
kresult['cmodelmag_r'] = cmm_r
kresult.write(
	f'{data_dir}/KCorrectTableDR{dr}-D26.fits', format='fits', overwrite=True)