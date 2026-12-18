"""Update the seedvalues for seeds near the survey edge."""

import numpy as np
from astropy.table import Table
import h5py as h5
import copy
import sophia.haloes

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

seed_file = f'{data_dir}/WBJ0-10p0-Seeds.dat'
update_seed_file = f'{data_dir}/WBJ0-Seeds_for_update.dat'

galaxy_file = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'

seedvalue_file = (
    f'{data_dir}/'
    'SeedValues_WBJ0-10p0_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5'
)

flamingo_library_file = (
    '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/FlamingoObsData/'
    'FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p0.hdf5' #_Msmin11p3.hdf5'
)

output_file = (
    f'{data_dir}/'
    'SeedValues_WBJ0-10p0_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR_EdgeCorr.hdf5'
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

# Load seed catalogue
seeds = Table.read(seed_file, format='ascii')
#seeds['GalaxyIndex'] = seeds['WGIndex']

update_seeds = Table.read(update_seed_file, format='ascii')

# Load original seedvalues
seedvalues = load(seedvalue_file)

# Set up output arrays
seedvalues_rec = copy.deepcopy(seedvalues)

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
print(f"Processing {len(update_seeds)} seeds in need of updating...")

for iiseed, iseed in enumerate(update_seeds['SeedIndex']):
    bdist = update_seeds['BDist'][iiseed]
    mflag = update_seeds['Mstarflag'][iiseed]
    print(f"#{iiseed} [{iseed}], bdist={bdist:.1f} Mpc, Mflag={mflag}...")

    sdata = sophia.haloes.get_feature_data(
        dict(wjgal), index=seeds['GalaxyIndex'][iseed])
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

    if mflag == 1:
        mf_seed['logm'] = np.nan
        mf_seed['massgap'] = np.nan
        mf_seed['massgapcen'] = np.nan
        mf_seed['massgapwide'] = np.nan
        mf_seed['massgapxwide'] = np.nan
        start_feature = None
    else:
        start_feature = 'logm'
        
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
        start_feature=start_feature,
        min_delta_mstar_start=0.1,
        min_n_final=100,
        return_step_samples=True,
        find_best_step=False
    )

    seedvalues_rec['IndividualMasses'][iseed, :] = mm
    logm = np.percentile(mm, [15.9, 50.0, 84.1])
    seedvalues_rec['LogMass16'][iseed] = logm[0]
    seedvalues_rec['LogMass50'][iseed] = logm[1]
    seedvalues_rec['LogMass84'][iseed] = logm[2]
    m_edges = np.arange(12.0, 16.01, 0.25)
    mnum, edges = np.histogram(mm, bins=m_edges)
    mweights = mnum / len(mm)
    seedvalues_rec['Weights'][iseed, :] = mweights
    
    print(f"   {seedvalues['LogMass50'][iseed]:.2f} --> {logm[1]:.2f}")

print(f"Writing output to '{output_file}'...")
with h5.File(output_file, 'w') as o:
    for key in seedvalues_rec:
        o[key] = seedvalues_rec[key]
