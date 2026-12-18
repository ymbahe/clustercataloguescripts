"""Build a seed catalogue from an input galaxy catalogue."""

import numpy as np
from astropy.table import Table
import sophia.haloes
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.cosmology import Planck18

# ------------ Input files ------------

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'
#galaxy_file = f'{data_dir}/WiscLowzGalaxies_Dec25.tab'
galaxy_file = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p050-0p080-M10p5.dat'
phot_file = f'{data_dir}/PhotometricSources_m17p6.dat'

seed_name = 'WBJ2-10p5'

logmstar_min = 11.2
z_min = 0.055
z_max = 0.075

# ==============================================================

# Read in galaxy catalogue
wjgal = Table.read(galaxy_file, format='ascii')
phot = Table.read(phot_file, format='ascii')

phot_c = SkyCoord(ra=phot['RA']*u.degree, dec=phot['DEC']*u.degree)
gal_c = SkyCoord(ra=wjgal['RA']*u.degree, dec=wjgal['DEC']*u.degree)

# ----------- Find galaxies that are seeds -------------

ind_seed = np.nonzero(
	(wjgal['LogMstar'] > logmstar_min)
	& (wjgal['Redshift'] > z_min) & (wjgal['Redshift'] < z_max)
)[0]
n_seeds = len(ind_seed)
print(f"There are {n_seeds} group/cluster seeds.")

seeds = wjgal[ind_seed]
seeds['GalaxyIndex'] = ind_seed

seeds['CompletenessFraction'] = np.zeros(len(seeds)) - 1
seeds['NumPhotoNgb2Mpc'] = np.zeros(len(seeds), dtype=int) - 1
seeds['NumPhotoNgb'] = np.zeros(len(seeds), dtype=int) - 1


# ------------ Build seed features --------------------------

# Initialize full output to dummy, so it will be built internally below
all_features = None
all_mass_features = None

# Sophia expects stellar mass without camel-case...
wjgal['Logmstar'] = wjgal['LogMstar']

# Iterate through seeds to find their features
print(f"Computing features for {n_seeds} seeds...")
for iiseed, iseed in enumerate(ind_seed):
    if iiseed % 20 == 0: print(iiseed, end=' ', flush=True)
    
    sdata = sophia.haloes.get_feature_data(dict(wjgal), index=iseed)    
    features = sophia.haloes.features_from_data(sdata, ftype='censat')
    mass_features = sophia.haloes.features_from_data(sdata, ftype='mass')
    
    # Initialize full tables if necessary, now that we know the data types
    if all_features is None:
        all_features = {}
        all_mass_features = {}
        for key in features:
            all_features[key] = np.zeros(n_seeds, dtype=features[key].dtype)
        for key in mass_features:    
            all_mass_features[key] = np.zeros(
            	n_seeds, dtype=mass_features[key].dtype)

	# Copy the data to the full output structures    
    for key in features:
        all_features[key][iiseed] = features[key]
    for key in mass_features:
        all_mass_features[key][iiseed] = mass_features[key]

    # == Additional step: compute the completeness from photometry matching ==

    # Compute the separation of all phot objects from current seed
    separations = gal_c[iseed].separation(phot_c)

    # Compute the conversion from length to angular scale at current z
    # (called arcsec_per_kpc, but it has units so can transform anything)
    arcsec_per_kpc = Planck18.arcsec_per_kpc_proper(wjgal['Redshift'][iseed])

    # Check whether there are any phot neighbours within 2 Mpc. If not,
    # we are completely empty and can just assume full completeness.
    rmax_2 = (2.0 * u.Mpc * arcsec_per_kpc).to(u.arcmin)
    ind_ngb_2 = np.nonzero((separations <= rmax_2) & (separations > 0))[0]
    seeds[iiseed]['NumPhotoNgb2Mpc'] = len(ind_ngb_2)    
    if len(ind_ngb_2) == 0:
        seeds[iiseed]['NumPhotoNgb'] = 0
        seeds[iiseed]['CompletenessFraction'] = 1.0

    else:

        # Find neighbours within 1 Mpc and record their number
        rmax = (1.0 * u.Mpc * arcsec_per_kpc).to(u.arcmin)
        ind_ngb = np.nonzero((separations <= rmax) & (separations > 0))[0]
        seeds[iiseed]['NumPhotoNgb'] = len(ind_ngb)

        # If there are fewer than 20 neighbours, we cannot form a meaningful
        # completeness fraction, and we are anyway in a low-density region
        # so the completeness should be just the standard 0.9.
        if len(ind_ngb) < 20:
            seeds[iiseed]['CompletenessFraction'] = 0.9
        else:

            # Compute the actual completeness
            n_ngb_spec = np.count_nonzero(phot[ind_ngb]['SpecFlag'] == 1)
            seeds[iiseed]['CompletenessFraction'] = n_ngb_spec / len(ind_ngb)

        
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
