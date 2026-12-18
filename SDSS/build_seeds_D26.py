"""Build a seed catalogue from an input galaxy catalogue."""

import numpy as np
from astropy.table import Table
import sophia.haloes
from astropy.coordinates import SkyCoord, search_around_sky
from astropy import units as u
from astropy.cosmology import Planck18
import tools

from pdb import set_trace

# ------------ Input files ------------

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'
specgalaxy_file = f'{data_dir}/SpecGalSelect.fits'
phot_file = f'{data_dir}/PhotoCX.fits'
prior_file = f'{data_dir}/fc_prior_100.dat'

seed_name = 'S1-10p2'

logmseed_min = 11.0
logmstar_min = 10.2
z_min = 0.000
z_max = 0.055

# ==============================================================

def fc_for_galaxy(iiseed, ap_mpc):

    z_key = 'CosmoRedshift' if 'CosmoRedshift' in specgal.columns else 'Redshift'
    z_seed = specgal[z_key][ind_seed[iiseed]]
    r_ap = Planck18.arcsec_per_kpc_proper(z_seed) * ap_mpc * u.Mpc

    # If the search for this seed goes beyond our pre-search radius, we have
    # to manually find neighbours. Otherwise, we can just re-use the
    # quick-find result from above.
    if r_ap > pre_search_rad:
        sep = phot_c.separation(seed_c[iiseed])
        ind_ngb = np.nonzero((sep > 0) & (sep < r_ap))[0]
    else:
        ind_match_actualseed_pre = tools.find_indices(pm, iiseed)
        subind = np.nonzero(
            pm['Separation'][ind_match_actualseed_pre] < r_ap)[0]
        ind_match_curr = ind_match_actualseed_pre[subind]
        ind_ngb = np.array(pm['Idx2'][ind_match_curr])

    photn = phot[ind_ngb]
    ind_nonsatur_ngb = np.nonzero(
        (photn['SaturFlag'] == 0) | (photn['SpecSource'] > 0))[0]
    ind_satur_ngb = np.nonzero(
        (photn['SaturFlag'] == 1) & (photn['SpecSource'] == 0))[0]

    # As totals, we could all non-saturated (incl. saturs with specs),
    # but only 20% of the (non-spec) saturs, as this is approximately the
    # fraction of genuine galaxies amongst them
    n_ngb = len(ind_nonsatur_ngb) + 0.2 * len(ind_satur_ngb)
    
    if n_ngb == 0:
        p_post = prior
        f_simple = np.nan
        n_spec = 0
    else:
        n_spec = np.count_nonzero(
            photn['SpecSource'][ind_nonsatur_ngb] > 0)
        p_post = tools.get_p_posterior(n_ngb, n_spec, prior)
        f_simple = n_spec / n_ngb
    
    p_median = tools.find_median(p_post)
    
    return p_median, n_ngb, n_spec


# Read in galaxy catalogue, and reduce to massive enough neighbours
specgal = Table.read(specgalaxy_file, format='fits')
ind_ngbgal = np.nonzero(specgal['LogMstar'] > logmstar_min)[0]
specgal = specgal[ind_ngbgal]

# Read (cleaned) photometry catalogue - this should basically only
# contain objects consistent with galaxies, mr < 17.6.
phot = Table.read(phot_file, format='fits')

# ----------- Find galaxies that are seeds -------------

ind_seed = np.nonzero(
	(specgal['LogMstar'] > logmseed_min)
	& (specgal['Redshift'] > z_min) & (specgal['Redshift'] < z_max)
)[0]
n_seeds = len(ind_seed)
print(f"There are {n_seeds} group/cluster seeds.")

seeds = specgal[ind_seed]
seeds['GalaxyIndex'] = ind_ngbgal[ind_seed]

seeds['CompletenessFraction_2Mpc'] = np.zeros((len(seeds))) - 1
seeds['CompletenessFraction_1Mpc'] = np.zeros((len(seeds))) - 1
seeds['CompletenessFraction_500kpc'] = np.zeros((len(seeds))) - 1
seeds['CompletenessFraction_250kpc'] = np.zeros((len(seeds))) - 1

seeds['SimpleCompletenessFraction_2Mpc'] = np.zeros((len(seeds))) - 1
seeds['SimpleCompletenessFraction_1Mpc'] = np.zeros((len(seeds))) - 1
seeds['SimpleCompletenessFraction_500kpc'] = np.zeros((len(seeds))) - 1
seeds['SimpleCompletenessFraction_250kpc'] = np.zeros((len(seeds))) - 1

seeds['NumPhotoNgb_2Mpc'] = np.zeros((len(seeds)), dtype=int) - 1
seeds['NumPhotoNgb_1Mpc'] = np.zeros((len(seeds)), dtype=int) - 1
seeds['NumPhotoNgb_500kpc'] = np.zeros((len(seeds)), dtype=int) - 1
seeds['NumPhotoNgb_250kpc'] = np.zeros((len(seeds)), dtype=int) - 1

# Set up efficient seed-neighbour finding for completeness calculation
phot_c = SkyCoord(ra=phot['RA']*u.degree, dec=phot['DEC']*u.degree)
seed_c = SkyCoord(ra=seeds['RA']*u.degree, dec=seeds['DEC']*u.degree)

pre_search_rad = 1.0 * u.deg
sr = search_around_sky(seed_c, phot_c, pre_search_rad)
ind_matches = np.nonzero(sr.angular_separation > 0)[0]
pm = {
    'Separation': sr.angular_separation[ind_matches],
    'Idx1': sr.indices_to_first_set[ind_matches],
    'Idx2': sr.indices_to_second_set[ind_matches],
    'Sorter1': np.argsort(sr.indices_to_first_set[ind_matches])
}

prior_data = Table.read(prior_file, format='ascii')
prior = prior_data['p']

# ------------ Build seed features --------------------------

# Initialize full output to dummy, so it will be built internally below
all_features = None
all_mass_features = None

# Sophia expects stellar mass without camel-case...
specgal['Logmstar'] = specgal['LogMstar']

# Iterate through seeds to find their features
print(f"Computing features for {n_seeds} seeds...")
for iiseed, iseed in enumerate(ind_seed):

    #if iiseed != 644: continue
    #if iiseed > 0: continue
    
    if iiseed % 20 == 0: print(iiseed, end=' ', flush=True)

    sg_dict = dict(specgal)

    sdata = sophia.haloes.get_feature_data(
        sg_dict, index=iseed, exclude_centre=False, verbose=False)
    features = sophia.haloes.features_from_data(sdata, ftype='censat', single_seed=True)
    mass_features = sophia.haloes.features_from_data(sdata, ftype='mass', single_seed=True)
    
    # Initialize full tables if necessary, now that we know the data types
    if all_features is None:
        all_features = {}
        all_mass_features = {}
        for key in features:
            all_features[key] = np.zeros(n_seeds, dtype=type(features[key]))
        for key in mass_features:    
            all_mass_features[key] = np.zeros(
            	n_seeds, dtype=type(mass_features[key]))

	# Copy the data to the full output structures    
    for key in features:
        all_features[key][iiseed] = features[key]
    for key in mass_features:
        all_mass_features[key][iiseed] = mass_features[key]

    # == Additional step: compute the completeness from photometry matching ==

    codas = ['2Mpc', '1Mpc', '500kpc', '250kpc']
    for iiap, iap in enumerate([2.0, 1.0, 0.5, 0.25]):
        coda = codas[iiap]
        fc, nngb, nspec = fc_for_galaxy(iiseed, iap)
        seeds[f'CompletenessFraction_{coda}'][iiseed] = fc
        seeds[f'NumPhotoNgb_{coda}'][iiseed] = nngb
        scf_name = f'SimpleCompletenessFraction_{coda}'
        if nngb > 0:
            seeds[scf_name][iiseed] = nspec/nngb
        else:
            seeds[scf_name][iiseed] = np.nan
        
print("")
print(f"Saving output...")

seed_file = f'{data_dir}/{seed_name}-Seeds.dat'
seeds.write(seed_file, format='ascii', overwrite=True)

ft_tab = Table()
for key in all_features:
    ft_tab[key] = all_features[key]
ft_mtab = Table()
for key in all_mass_features:
    ft_mtab[key] = all_mass_features[key]

mass_features_file = f'{data_dir}/{seed_name}-SeedFeatures_Mass.dat'
censat_features_file = f'{data_dir}/{seed_name}-SeedFeatures_CenSat.dat'
ft_tab.write(censat_features_file, format='ascii', overwrite=True)
ft_mtab.write(mass_features_file, format='ascii', overwrite=True)

print(f"Done!")
