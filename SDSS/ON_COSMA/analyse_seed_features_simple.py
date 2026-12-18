"""Analyse the seed features to get estimates of centrality and mass."""

import numpy as np
from astropy.table import Table
import h5py as h5
from sophia.match import find_matched_sample
import sophia.haloes
import argparse
from timestamp import TimeStamp

from pdb import set_trace
    
data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS'

feature_aps = {
    'velmean': '500kpc',
    'velmeancen': '250kpc',
    'velmeanwide': '1Mpc',
    'velmeanxwide': '2Mpc',
    'logmapcen': '250kpc',
    'logmap': '500kpc',
    'logmapwide': '1Mpc',
    'logmapxwide': '2Mpc',
    'veldispcen': '250kpc',
    'veldisp': '500kpc',
    'veldispwide': '1Mpc',
    'veldispxwide': '2Mpc',
    'ngal': '500kpc',
    'ngalcen': '250kpc',
    'ngalwide': '1Mpc',
    'ngalxwide': '2Mpc',
    'massgap': '500kpc',
    'massgapcen': '250kpc',
    'massgapwide': '1Mpc',
    'massgapxwide': '2Mpc',
    'dprojmmlow': '2Mpc',
    'dprojmmmid': '2Mpc',
    'dprojmmhigh': '2Mpc',
    'dprojapmaxcen': '250kpc',
    'dprojapmax': '500kpc',
    'dprojapmaxwide': '1Mpc',
    'dprojapmaxxwide': '2Mpc',
    'dvzapmaxcen': '250kpc',
    'dvzapmax': '500kpc',
    'dvzapmaxwide': '1Mpc',
    'dvzapmaxxwide': '2Mpc',
    'logmapmaxcen': '250kpc',
    'logmapmax': '500kpc',
    'logmapmaxwide': '1Mpc',
    'logmapmaxxwide': '2Mpc',
    'dprojcomcen': '250kpc',
    'dprojcom': '500kpc',
    'dprojcomwide': '1Mpc',
    'dprojcomxwide': '2Mpc',
}

find_best_step = False

seed_dir = f'{data_dir}'#/{args.seeddir}'
seed_file = 'S1-10p2' #'WBJ1O-10p1' #'S1-10p2'
iseed = 1298 #6124 #5439 #5970 #3791 #5970

#seed_dir = f'{data_dir}/FlamingoTestData'
#seed_file = 'EvalSeedFeatures_L1m8_100p-msc0p1_S76_20kpcC_ic_N1e5B-CenOnly11p5_ML9p4-Msmin10p6_J26.dat'
#iseed = 94393

# File for storing the computed output
#output_file = f'{seed_dir}/{args.outfile}'

# File containing the library data
#f'/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
library_file = (
    f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/'
    f'FlamingoObsDataMultitier_L2p8m9z_msc0p1_S77_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5'
)
#library_file = (
#    f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/'
#    f'FlamingoObsDataMultitier_L1m8_msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
#)


#library_file = (
#    f'/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
#    f'FlamingoObsDataMultitier_L2p8m9_msc0p1_S76_50kpc_inclusive_ML10p9-Msmin11p1_A26.hdf5'
#)

#library_file = (
#    '/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
#    'FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p1-Msmin10p9.hdf5'
#)

# Three files containing the relevant seed data: overview, cen/sat features,
# and mass features
print(f"Loading seed info...")
seeds = Table.read(f'{seed_dir}/{seed_file}-Seeds.dat', format='ascii')
ft = Table.read(f'{seed_dir}/{seed_file}-SeedFeatures_CenSat.dat', format='ascii')
mft = Table.read(f'{seed_dir}/{seed_file}-SeedFeatures_Mass.dat', format='ascii')

#seeds = Table.read(f'{seed_dir}/{seed_file}.labels', format='ascii')
#ft = Table.read(f'{seed_dir}/{seed_file}.censat', format='ascii')
#mft = Table.read(f'{seed_dir}/{seed_file}.mass', format='ascii')


print(f"   ... done, there are {len(seeds)} seeds.")

# Read library data and build library feature catalogue

print(f"Loading library features...")
lib_features = {}
full_lib_sorters = {}
with h5.File(library_file, 'r') as f:
    #for key in f:
    #    if key not in ['CompletenessFractions', 'LogM200', 'CenFlag', 'Sorters']:
    #        lib_features[key] = f[key][...]
    #
    #        full_lib_sorters[key] = {}
    #        for skey in f['Sorters/logm'].keys():
    #            full_lib_sorters[key][skey] = f[f'Sorters/{key}/{skey}'][...]
    #        
    lib_logmass = f['LogM200'][...]
    lib_cenflag = f['CenFlag'][...]
#

"""
fdata = {}
with h5.File(library_file, 'r') as f:
    for key in f:
        fdata[key] = f[key][...]

lib_logmass = np.log10(fdata['M200'])
lib_cenflag = fdata['CenFlag']
lib_features = sophia.haloes.features_from_data(fdata)
"""

print(f"   ... done, there are {len(lib_logmass)} entries.")

# Set up the output arrays. For cen/sat, we record fraction and n & k.
# For masses, we record the percentiles (16/50/84) and weight table

n_seeds = len(seeds)

logm_all = np.zeros((n_seeds, 3))
m_edges = np.arange(12.2, 16.01, 0.25)
edges = m_edges


fc_tiers = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6])
    
#features = dict(ft[iseed])
mass_features = dict(mft[iseed])

print(mass_features['logm'])
#mass_features['logm'] = 11.75 #np.nan #11.67 #np.nan #11.8 #12.0  #np.nan #11.9
#mass_features['logm'] = 11.578

#mass_features['veldispcen'] = np.nan
#mass_features['veldisp'] = np.nan
#mass_features['veldispwide'] = np.nan
#mass_features['veldispxwide'] = np.nan
#mass_features['velmeancen'] = np.nan
#mass_features['velmean'] = np.nan
#mass_features['velmeanwide'] = np.nan
#mass_features['velmeanxwide'] = np.nan

#fc = 1.0

# Work out which completeness tier to use for each feature
feature_tiers = {'logm': 0}
mass_feature_tiers = {'logm': 0}
for ii, i in enumerate(['2Mpc', '1Mpc', '500kpc', '250kpc']):
    fc = seeds[f'CompletenessFraction_{i}'][iseed]
    deltas = np.abs(fc - fc_tiers)
    ind_tier = np.argmin(deltas)

    if fc < 0.6: ind_tier = -1
    
    #ind_tier = 0
    
    for feature in mass_features:
        if feature in ['logm']:
            continue
        if feature_aps[feature] == i:
            mass_feature_tiers[feature] = ind_tier
            #if ind_tier == -1: mass_feature_tiers[feature] = np.nan
            if ind_tier == -1:
                mass_features[feature] = np.nan
            #else:
            #    mass_feature_tiers[feature] = 0

    print(f"Seed {iseed}, {i}: fc={fc:.3f}, tier={ind_tier}.")
                
#"""
print(f"Load library data for this seed...")
ts = TimeStamp()
lib_features_use = {}
full_lib_sorters_use = {}
with h5.File(library_file, 'r') as f:
    for key in f:
        if key not in mass_feature_tiers: continue
        if key not in ['CompletenessFractions', 'LogM200', 'CenFlag', 'Sorters']:
            itier = mass_feature_tiers[key]
            if itier < 0: continue
            lib_features_use[key] = f[key][:, itier]

            #full_lib_sorters_use[key] = f[f'Sorters/{key}/{itier}'][...]
ts.set_time('Reading')
print(f"   ... done in {ts.get_time()} sec.")
#"""

start_feature = 'logm' if mass_features['logm'] * 0 == 0 else None

print(mass_features)

#xxx = np.nonzero(lib_features_use['logm'] < 11.7)[0]
#lib_cenflag[xxx] = 0

use_features = ['logm', 'ngalcen', 'massgapcen', 'logmapcen']
#use_features = None
ufo = False if use_features is None else True

rets = find_matched_sample(
    mass_features, lib_features_use, lib_logmass, feature_tiers=None,#mass_feature_tiers,
    verbose=True, mode='regression', feature_selector='correlation',
    centrals_only=True, lib_cenflag=lib_cenflag, use_features=use_features,#['logm', 'ngalwide', 'veldispxwide', 'veldispwide', 'logmapxwide', 'veldisp'],#['logm', 'ngal', 'veldisp'], #'veldispwide', 'logmapwide'],
    use_features_in_order=ufo,
    n_preselect=3, sample_selection='slope', factor=2.0,
    n_final=100, return_weights=False, coeff_type='spearman',
    start_feature=start_feature, min_delta_mstar_start=0.1,
    min_n_final=100, return_step_samples=True,
    find_best_step=find_best_step, return_indices=False
)
mm = rets[0]

logm = np.percentile(mm, [15.9, 50, 84.1])
mnum, edges = np.histogram(mm, bins=m_edges)
mweights = mnum / len(mm)

elog_h = logm[2]-logm[1]
elog_l = logm[1]-logm[0]

#print(f"Finished analysing seed {iseed} (G{seeds['GalaxyIndex'][iseed]})")
#print(f"   P_cen = {p_cen:.2f}")
print(f"   M200 = {logm[1]:.4f} [+{elog_h:.4f} -{elog_l:.4f}]") 
print(f"   Weights =", mweights)

print(rets[2])
set_trace()
