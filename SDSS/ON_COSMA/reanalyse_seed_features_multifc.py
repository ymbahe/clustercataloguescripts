"""Analyse the seed features to get estimates of centrality and mass."""

import numpy as np
from astropy.table import Table
import h5py as h5
from sophia.match import find_matched_sample
import sophia.haloes
import argparse
from timestamp import TimeStamp

from pdb import set_trace

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
except ModuleNotFoundError:
    print("ALT!")
    MPI = None
    rank = 0
    size = 1

print(f"MPI: rank={rank}, size={size}")
    
data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS'

print("Parsing input arguments...")
parser = argparse.ArgumentParser(description="Find libaray analogues.")
parser.add_argument('--libfile')
parser.add_argument('--seeddir')
parser.add_argument('--seedfile')
parser.add_argument('--outfile')
parser.add_argument('--maxind', type=int)
parser.add_argument('--onlyseed', type=int)
parser.add_argument('--reload', action='store_true')
parser.add_argument('--nopcen', action='store_true')
parser.add_argument('--factor', type=float, default=2.0)
parser.add_argument('--nfinal', type=int, default=100)
parser.add_argument('--nfinalmin', type=int, default=20)
parser.add_argument('--nfinalp', type=int, default=200)
parser.add_argument('--nfinalminp', type=int, default=50)
parser.add_argument('--ctype', default='spearman')
parser.add_argument('--withmmall', action='store_true')
parser.add_argument('--pcstartfeature', default='logm')
parser.add_argument('--pctruncate', action='store_true')
parser.add_argument('--mindmstarstart', type=float, default=0.1)
parser.add_argument('--finalfeature', action='store_true')
parser.add_argument('--selfile')
args = parser.parse_args()
print(f"   ... done.")

for arg in dir(args):
    if arg.startswith('_'): continue
    print(f"{arg}: {getattr(args, arg)}")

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

find_best_step = False if args.finalfeature else True

seed_dir = f'{data_dir}'#/{args.seeddir}'

# File for storing the computed output
output_file = f'{seed_dir}/{args.outfile}.RE'
if MPI is not None:
    output_file = output_file + f'.{rank}'
full_output_file = f'{seed_dir}/{args.outfile}'

# File containing the library data
library_file = f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/{args.libfile}'

# Three files containing the relevant seed data: overview, cen/sat features,
# and mass features
print(f"Loading seed info...")
seeds = Table.read(f'{seed_dir}/{args.seedfile}-Seeds.dat', format='ascii')
ft = Table.read(f'{seed_dir}/{args.seedfile}-SeedFeatures_CenSat.dat', format='ascii')
mft = Table.read(f'{seed_dir}/{args.seedfile}-SeedFeatures_Mass.dat', format='ascii')
print(f"   ... done, there are {len(seeds)} seeds.")

print(f"Loading selection info...")
seldata = Table.read(f'{seed_dir}/{args.selfile}', format='ascii')

# Read library data and build library feature catalogue

print(f"Loading library features...")
#lib_features = {}
#full_lib_sorters = {}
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
print(f"   ... done, there are {len(lib_logmass)} entries.")
    
# Set up the output arrays. For cen/sat, we record fraction and n & k.
# For masses, we record the percentiles (16/50/84) and weight table

n_seeds = len(seeds)

logm_all = np.zeros((n_seeds, 3))
m_edges = np.arange(12.0, 16.01, 0.25)
edges = m_edges

if args.withmmall:
    logmall_all = np.zeros((n_seeds, 3))
    mallweights_all = np.zeros((n_seeds, len(m_edges)-1))

if args.reload:
    with h5.File(full_output_file, 'r') as f:
        p_cen_all = f['PCentral'][...]
        n_cen_all = f['NCentral'][...]
        k_cen_all = f['KCentral'][...]
        logm_all[:, 1] = f['LogMass50'][...]
        logm_all[:, 0] = f['LogMass16'][...]
        logm_all[:, 2] = f['LogMass84'][...]
        mweights_all = f['Weights'][...]
        mm_all = f['IndividualMasses'][...]

        if args.withmmall:
            logmall_all[:, 0] = f['All_LogMass16'][...]
            logmall_all[:, 1] = f['All_LogMass50'][...]
            logmall_all[:, 2] = f['All_LogMass84'][...]
            mallweights_all = f['All_Weights'][...]
        
else:       
    p_cen_all = np.zeros(n_seeds)
    n_cen_all = np.zeros(n_seeds, dtype=int)
    k_cen_all = np.zeros(n_seeds, dtype=int)
    logm_all = np.zeros((n_seeds, 3))
    mweights_all = np.zeros((n_seeds, len(m_edges) - 1))
    mm_all = np.zeros((n_seeds, args.nfinal)) + np.nan
    
# Write the (outline) output tables and seed overview data 
with h5.File(output_file, 'w') as o:
    o['PCentral'] = p_cen_all
    o['NCentral'] = n_cen_all
    o['KCentral'] = k_cen_all
    o['LogMass50'] = logm_all[:, 1]
    o['LogMass16'] = logm_all[:, 0]
    o['LogMass84'] = logm_all[:, 2]
    o['Weights'] = mweights_all
    o['WeightEdges'] = m_edges
    o['IndividualMasses'] = mm_all

    if args.withmmall:
        o['All_LogMass50'] = logmall_all[:, 1]
        o['All_LogMass16'] = logmall_all[:, 0]
        o['All_LogMass84'] = logmall_all[:, 2]
        o['All_Weights'] = mallweights_all
    
    for key in dict(seeds):
        o[key] = seeds[key]

# Iterate through observed seeds and analyse each in turn
ind_to_process = seldata['SeedIndex'].data
if args.reload:
    ind_to_process = np.nonzero(n_cen_all == 0)[0]

fc_tiers = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6])
    
n_tick = 0
for iiseed, iseed in enumerate(ind_to_process):

    # Split seeds over available ranks
    if iiseed % size != rank: continue
    
    # Limit iteration to pre-specified number - for testing
    if args.maxind is not None:
        if iseed > args.maxind: continue

    if args.onlyseed is not None:
        if iseed != args.onlyseed: continue

    n_tick += 1

    print(iseed, end=' ', flush=True)
    
    features = dict(ft[iseed])
    mass_features = dict(mft[iseed])

    bdist = seldata['LimitRad'][iiseed]
    mflag = seldata['MstarFlag'][iiseed]    
    print(f"#{iseed}, bdist={bdist:.1f} Mpc, Mflag={mflag}...")
    
    # Adapt mass features according to re-evaluation criteria
    if bdist < 2.0:
        mass_features['logmapxwide'] = np.nan
        mass_features['ngalxwide'] = np.nan
        mass_features['massgapxwide'] = np.nan
    
    if bdist < 1.0:
        #mass_features['velmeanxwide'] = np.nan
        #mass_features['veldispxwide'] = np.nan
        mass_features['logmapwide'] = np.nan
        mass_features['ngalwide'] = np.nan
        mass_features['massgapwide'] = np.nan
        
    if bdist < 0.5:
        #mass_features['velmeanwide'] = np.nan
        #mass_features['veldispwide'] = np.nan
        mass_features['logmap'] = np.nan
        mass_features['ngal'] = np.nan
        mass_features['massgap'] = np.nan
        
    if bdist < 0.25:
        #mf_seed['velmean'] = np.nan
        #mf_seed['veldisp'] = np.nan
        mass_features['logmapcen'] = np.nan
        mass_features['ngalcen'] = np.nan
        mass_features['massgapcen'] = np.nan

    #if bdist < 0.1:
    #    mf_seed['velmeancen'] = np.nan
    #    mf_seed['veldispcen'] = np.nan
        
    if mflag == 1:
        mass_features['logm'] = np.nan
        mass_features['massgap'] = np.nan
        mass_features['massgapcen'] = np.nan
        mass_features['massgapwide'] = np.nan
        mass_features['massgapxwide'] = np.nan
        start_feature = None
    else:
        start_feature = 'logm'
    
    # Work out which completeness tier to use for each feature
    feature_tiers = {'logm': 0}
    mass_feature_tiers = {'logm': 0}
    for ii, i in enumerate(['2Mpc', '1Mpc', '500kpc', '250kpc']):
        fc = seeds[f'CompletenessFraction_{i}'][iseed]
        deltas = np.abs(fc - fc_tiers)
        ind_tier = np.argmin(deltas)

        print(f"Seed {iseed}, {i}: fc={fc:.3f}, tier={ind_tier}.")
        
        if fc < np.min(fc_tiers):
            print(f"Completeness at {i} is out of range for seed "
                  f"{iseed} [{fc:.3f}]!")
            ind_tier = -1
            
        for feature in features:
            if feature in ['logm']:
                continue
            if feature_aps[feature] == i:
                feature_tiers[feature] = ind_tier
                if ind_tier == -1:
                    features[feature] = np.nan
        for feature in mass_features:
            if feature in ['logm']:
                continue
            if feature_aps[feature] == i:
                mass_feature_tiers[feature] = ind_tier
                if ind_tier == -1:
                    mass_features[feature] = np.nan

    print(f"Load library data for this seed...")
    ts = TimeStamp()
    lib_features_use = {}
    full_lib_sorters_use = {}
    with h5.File(library_file, 'r') as f:
        for key in f:
            if key not in ['CompletenessFractions', 'LogM200', 'CenFlag', 'Sorters']:
                itier = feature_tiers[key]
                if itier < 0: continue
                lib_features_use[key] = f[key][:, itier]
                full_lib_sorters_use[key] = f[f'Sorters/{key}/{itier}'][...]
    ts.set_time('Reading')
    print(f"   ... done in {ts.get_time()} sec.")
                
    if args.pcstartfeature is None or args.pcstartfeature == 'None':
        pc_start_feature = None
    else:
        pc_start_feature = (
            args.pcstartfeature if features[args.pcstartfeature] * 0 == 0
            else None
        )
    #start_feature = 'logm' if features['logm'] * 0 == 0 else None

    #lib_features_use = {}
    #full_lib_sorters_use = {}
    #for key in lib_features:
    #    lib_features_use[key] = lib_features[key][:, feature_tiers[key]]
    #    full_lib_sorters_use[key] = full_lib_sorters[key][f'{feature_tiers[key]}']
    
    print('.', end='', flush=True)
    if not args.nopcen:
        cm = find_matched_sample(
            features, lib_features_use, lib_cenflag, feature_tiers=feature_tiers,
            full_lib_sorters=full_lib_sorters_use, verbose=False, mode='binary', feature_selector=None,
            sample_selection='binary_branches', n_final=args.nfinalp,
            truncate_final_sample=args.pctruncate, return_weights=False,
            min_n_final=args.nfinalminp,
            start_feature=pc_start_feature,
            min_delta_mstar_start=args.mindmstarstart,
        )
    else:
        cm = [np.nan]

    print('.', end='', flush=True)
    #print(mass_features)
    rets = find_matched_sample(
        mass_features, lib_features_use, lib_logmass, feature_tiers=mass_feature_tiers,
        verbose=False, mode='regression', feature_selector='correlation',
        centrals_only=True, lib_cenflag=lib_cenflag,
        n_preselect=3, sample_selection='slope', factor=args.factor,
        n_final=args.nfinal, return_weights=False, coeff_type=args.ctype,
        start_feature=start_feature, min_delta_mstar_start=0.1,
        min_n_final=args.nfinalmin, return_step_samples=True,
        find_best_step=find_best_step
    )
    mm = rets[0]
    
    if args.withmmall:
        mmall, samples_all, used_features_all, best_step_all = find_matched_sample(
            mass_features, lib_features_use, lib_logmass, feature_tiers=mass_feature_tiers,
            verbose=False, mode='regression', feature_selector='correlation',
            centrals_only=False,
            n_preselect=3, sample_selection='slope', factor=args.factor,
            n_final=args.nfinal, return_weights=False, coeff_type=args.ctype,
            start_feature='logm', min_delta_mstar_start=0.1,
            min_n_final=args.nfinalmin, find_best_step=True,
            return_step_samples=True
        )
        logmall = np.percentile(mmall, [15.9, 50, 84.1])
        mallnum, edges = np.histogram(mmall, bins=m_edges)
        mallweights = mallnum / len(mmall)

        logmall_all[iseed, :] = logmall
        mallweights_all[iseed, :] = mallweights

    p_cen = np.mean(cm)
    n_cen = len(cm)
    k_cen = np.sum(cm)

    logm = np.percentile(mm, [15.9, 50, 84.1])
    mnum, edges = np.histogram(mm, bins=m_edges)
    mweights = mnum / len(mm)

    if not args.nopcen:
        p_cen_all[iseed] = p_cen
        n_cen_all[iseed] = n_cen
        k_cen_all[iseed] = k_cen
    logm_all[iseed, :] = logm
    mweights_all[iseed, :] = mweights

    maxnum = min(len(mm), mm_all.shape[1])
    mm_all[iseed, : maxnum] = mm[:maxnum]
    
    elog_h = logm[2]-logm[1]
    elog_l = logm[1]-logm[0]

    print(f"Finished analysing seed {iseed} (G{seeds['GalaxyIndex'][iseed]})")
    print(f"   P_cen = {p_cen:.2f}")
    print(f"   M200 = {logm[1]:.4f} [+{elog_h:.4f} -{elog_l:.4f}]") 
    print(f"   Weights =", mweights)

    if args.withmmall:
        elogall_h = logmall[2] - logmall[1]
        elogall_l = logmall[1] - logmall[0]
        print(f"   M200_all = {logmall[1]:.2f} [+{elogall_h:.2f} -{elogall_l:.2f}]")

    if n_tick >= 10:
        with h5.File(output_file, 'w') as o:
            o['PCentral'] = p_cen_all
            o['NCentral'] = n_cen_all
            o['KCentral'] = k_cen_all
            o['LogMass50'] = logm_all[:, 1]
            o['LogMass16'] = logm_all[:, 0]
            o['LogMass84'] = logm_all[:, 2]
            o['Weights'] = mweights_all
            o['WeightEdges'] = m_edges
            o['IndividualMasses'] = mm_all

            if args.withmmall:
                o['All_LogMass50'] = logmall_all[:, 1]
                o['All_LogMass16'] = logmall_all[:, 0]
                o['All_LogMass84'] = logmall_all[:, 2]
                o['All_Weights'] = mallweights_all

        n_tick = 0
            
with h5.File(output_file, 'w') as o:
    o['PCentral'] = p_cen_all
    o['NCentral'] = n_cen_all
    o['KCentral'] = k_cen_all
    o['LogMass50'] = logm_all[:, 1]
    o['LogMass16'] = logm_all[:, 0]
    o['LogMass84'] = logm_all[:, 2]
    o['Weights'] = mweights_all
    o['WeightEdges'] = m_edges
    o['IndividualMasses'] = mm_all

    if args.withmmall:
        o['All_LogMass50'] = logmall_all[:, 1]
        o['All_LogMass16'] = logmall_all[:, 0]
        o['All_LogMass84'] = logmall_all[:, 2]
        o['All_Weights'] = mallweights_all
