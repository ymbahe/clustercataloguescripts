"""Compile halo masses of unseeds."""

import numpy as np
from astropy.table import Table
import h5py as h5
import sophia.haloes

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

unseed_file = f'{data_dir}/WBJ0-UnSeeds.dat'
galaxy_file = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'
flamingo_library_file = (
	'/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/FlamingoObsData/'
	'FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p0.hdf5' #_Msmin11p3.hdf5'
)

output_file = (
	f'{data_dir}/'
	'SeedValues_WBJ0-10p0_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM_UnSeeds-NoM.hdf5'
)

m_edges = np.arange(12.0, 16.01, 0.25)
n_weight_bins = len(m_edges) - 1

# =======================================================================

def load(file):
    data = {}
    with h5.File(file, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data

# Read coordinates of unseed galaxies
unseeds = Table.read(unseed_file, format='ascii')

# Set up output arrays
nu = len(unseeds)
seedvalues_u = {}
seedvalues_u['IndividualMasses'] = np.zeros((nu, 100))
seedvalues_u['LogMass16'] = np.zeros(nu)
seedvalues_u['LogMass50'] = np.zeros(nu)
seedvalues_u['LogMass84'] = np.zeros(nu)
seedvalues_u['Weights'] = np.zeros((nu, n_weight_bins))

# Load galaxy catalogue
print(f"Loading galaxy catalogue from '{galaxy_file}'...")
wjgal = Table.read(galaxy_file, format='ascii')
wjgal['Logmstar'] = wjgal['LogMstar']

# Load simulation library
print(f"Loading simulation library from '{flamingo_library_file}'...")
fdata = load(flamingo_library_file)
lib_logmass = np.log10(fdata['M200'])
lib_cenflag = fdata['CenFlag']
lib_features = sophia.haloes.features_from_data(fdata)

# Loop through individual unseeds to build and analyse features
print(f"Processing {nu} unseeds...")

for iu in range(nu):
    target = {
        'RA': unseeds['RA'][iu],
        'DEC': unseeds['DEC'][iu],
        'Redshift': unseeds['Redshift'][iu],
        'Logmstar': np.nan
    }

    print(f"#{iu}...")

    #if iu != 0: continue
    
    bdist = unseeds['BDist'][iu]
    sdata = sophia.haloes.get_feature_data(dict(wjgal), target=target)
    mf_seed = sophia.haloes.features_from_data(sdata, ftype='mass')

    if bdist < 2.0:
        mf_seed['logmapxwide'] = np.nan
        mf_seed['ngalxwide'] = np.nan
        mf_seed['massgapxwide'] = np.nan
    
    if bdist < 1.0:
        mf_seed['velmeanxwide'] = np.nan
        mf_seed['veldispxwide'] = np.nan 
        mf_seed['logmapwide'] = np.nan
        mf_seed['ngalwide'] = np.nan
        mf_seed['massgapwide'] = np.nan
        
    if bdist < 0.5:
        mf_seed['velmeanwide'] = np.nan
        mf_seed['veldispwide'] = np.nan
        mf_seed['logmap'] = np.nan
        mf_seed['ngal'] = np.nan
        mf_seed['massgap'] = np.nan
    
    if bdist < 0.25:
        mf_seed['velmean'] = np.nan
        mf_seed['veldisp'] = np.nan
        mf_seed['logmapcen'] = np.nan
        mf_seed['ngalcen'] = np.nan
        mf_seed['massgapcen'] = np.nan
    
    if bdist < 0.1:
        mf_seed['velmeancen'] = np.nan
        mf_seed['veldispcen'] = np.nan

    mf_seed['massgap'] = np.nan
    mf_seed['massgapcen'] = np.nan
    mf_seed['massgapwide'] = np.nan
    mf_seed['massgapxwide'] = np.nan

    mm, samples, used_features = sophia.match.find_matched_sample(
        dict(mf_seed),
        lib_features, lib_logmass,
        verbose=False,
        mode='regression',
        feature_selector='correlation',
        centrals_only=True,
        lib_cenflag=lib_cenflag,
        n_preselect=3,
        sample_selection='slope',
        factor=2.0,
        n_final=100,
        return_weights=False,
        coeff_type='spearman',
        start_feature=None, #'logm',
        min_delta_mstar_start=0.5,
        min_n_final=100,
        return_step_samples=True,
        find_best_step=False
    )

    seedvalues_u['IndividualMasses'][iu, :] = mm
    logm = np.percentile(mm, [15.9, 50.0, 84.1])
    seedvalues_u['LogMass16'][iu] = logm[0]
    seedvalues_u['LogMass50'][iu] = logm[1]
    seedvalues_u['LogMass84'][iu] = logm[2]
    m_edges = np.arange(12.0, 16.01, 0.25)
    mnum, edges = np.histogram(mm, bins=m_edges)
    mweights = mnum / len(mm)
    seedvalues_u['Weights'][iu, :] = mweights
    
    print(f"   {logm[1]:.2f}")

print(f"Writing output to '{output_file}'...")
with h5.File(output_file, 'w') as o:
	for key in seedvalues_u:
		o[key] = seedvalues_u[key]

# Finally, record the best mass also directy in the seed file.
unseeds['LogMass50'] = seedvalues_u['LogMass50']
unseeds.write(unseed_file, format='ascii', overwrite=True)
