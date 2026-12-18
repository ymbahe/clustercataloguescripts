"""Analyse the seed features to get estimates of centrality and mass."""

import numpy as np
from astropy.table import Table
import h5py as h5
from sophia.match import find_matched_sample
import sophia.haloes
import argparse
from pdb import set_trace
from timestamp import TimeStamp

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

data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS/'

# CHANGE BELOW FOR EAGLE TEST
#seed_dir = data_dir + '/EAGLE/EagleTestData'
seed_dir = data_dir + '/FlamingoTestData'

print("Parsing input arguments...")
parser = argparse.ArgumentParser(description="Find libaray analogues.")
parser.add_argument('--seedfile')
parser.add_argument('--libfile')
parser.add_argument('--outfile')
parser.add_argument('--maxind', type=int)
parser.add_argument('--minind', type=int)
parser.add_argument('--reload', action='store_true')
parser.add_argument('--nopcen', action='store_true')
parser.add_argument('--factor', type=float, default=2.0)
parser.add_argument('--nfinal', type=int, default=100)
parser.add_argument('--nfinalmin', type=int, default=20)
parser.add_argument('--nfinalp', type=int, default=200)
parser.add_argument('--nfinalminp', type=int, default=50)
parser.add_argument('--ctype', default='spearman')
parser.add_argument('--pcstartfeature', default='logm')
parser.add_argument('--pctruncate', action='store_true')
parser.add_argument('--mindmstarstart', type=float, default=0.1)
parser.add_argument('--mindmstarall', type=float, default=0.1)
parser.add_argument('--withmmall', action='store_true')
parser.add_argument('--finalfeature', action='store_true')
parser.add_argument('--smarttruncate', action='store_true')
args = parser.parse_args()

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
if args.pcstartfeature == 'None':
    args.pcstartfeature = None

output_file = f'{seed_dir}/{args.outfile}'
if MPI is not None:
    output_file = output_file + f'.{rank}'
full_output_file = f'{seed_dir}/{args.outfile}'

# File containing the library data
library_file = f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/{args.libfile}'

print(f"Loading seed info...")
ft = Table.read(f'{seed_dir}/{args.seedfile}.censat', format='ascii')
mft = Table.read(f'{seed_dir}/{args.seedfile}.mass', format='ascii')
seed_labels = Table.read(f'{seed_dir}/{args.seedfile}.labels', format='ascii')
print(f"   ... done, there are {len(ft)} seeds.")

# Read library data and build library feature catalogue
print(f"Loading library features...")
with h5.File(library_file, 'r') as f:
    lib_logmass = f['LogM200'][...]
    lib_cenflag = f['CenFlag'][...]
print(f"   ... done, there are {len(lib_logmass)} entries.")


# Set up the output arrays. For cen/sat, we record fraction and n & k.
# For masses, we record the percentiles (16/50/84) and weight table
n_seeds = len(ft)

m_edges = np.arange(12.0, 16.01, 0.25)
edges = m_edges

# Iterate through observed seeds and analyse each in turn
n_seeds = len(seed_labels)

print(f"Set up output arrays...")
if args.reload:
    with h5.File(full_output_file, 'r') as f:
        p_cen_all = f['PCentral'][...]
        logm_all = np.zeros((n_seeds, 3))
        logm_all[:, 0] = f['LogMass16'][...]
        logm_all[:, 1] = f['LogMass50'][...]
        logm_all[:, 2] = f['LogMass84'][...]
        mweights_all = f['Weights'][...]
        mm_all = f['SampleMasses'][...]
        true_percs = f['TruePercentiles'][...]

else:       
    p_cen_all = np.zeros(n_seeds)
    n_cen_all = np.zeros(n_seeds, dtype=int)
    k_cen_all = np.zeros(n_seeds, dtype=int)
    logm_all = np.zeros((n_seeds, 3))
    mweights_all = np.zeros((n_seeds, len(m_edges) - 1))
    mm_all = np.zeros((n_seeds, args.nfinal)) + np.nan
    true_percs = np.zeros(n_seeds)

print(f"Write initial (empty) output...")
with h5.File(output_file, 'w') as o:
    o['PCentral'] = p_cen_all
    o['LogMass50'] = logm_all[:, 1]
    o['LogMass16'] = logm_all[:, 0]
    o['LogMass84'] = logm_all[:, 2]
    o['Weights'] = mweights_all
    o['WeightEdges'] = m_edges
    o['TruePercentiles'] = true_percs

    for key in dict(seed_labels):
        o[f'True{key}'] = seed_labels[key]
    o['SampleMasses'] = mm_all

# Iterate through observed seeds and analyse each in turn
ind_to_process = np.arange(n_seeds)
if args.reload:
    ind_to_process = np.nonzero(logm_all[:, 1] == 0)[0]

fc_tiers = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6])
    
n_tick = 0
for iiseed, iseed in enumerate(ind_to_process):

    # Split seeds over available ranks
    if iiseed % size != rank: continue

    if args.minind is not None:
        if iseed < args.minind: continue
    if args.maxind is not None:
        if iseed > args.maxind: continue
    
    n_tick += 1

    print(iseed, end=' ', flush=True)

    if args.reload and logm_all[iseed, 1] > 0: continue
        
    features = dict(ft[iseed])
    mass_features = dict(mft[iseed])

    # Work out which completeness tier to use for each feature
    feature_tiers = {'logm': 0}
    mass_feature_tiers = {'logm': 0}
    for ii, i in enumerate(['2Mpc', '1Mpc', '500kpc', '250kpc']):
        fc = seed_labels[f'CompletenessFraction_{i}'][iseed]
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

    # Exclude target itself from library sample
    curr_index = seed_labels['SelectionIndex'][iseed]
    ind_lib = np.nonzero(np.arange(len(lib_cenflag)) != curr_index)[0]

    if args.pcstartfeature is None or args.pcstartfeature == 'None':
        pc_start_feature = None
    else:
        pc_start_feature = (
            args.pcstartfeature if features[args.pcstartfeature] * 0 == 0
            else None
        )
    start_feature = 'logm' if features['logm'] * 0 == 0 else None
    
    print('.', end='', flush=True)
    if not args.nopcen:
        cm = find_matched_sample(
            features, lib_features_use, lib_cenflag, feature_tiers=feature_tiers,
            full_lib_sorters=full_lib_sorters_use, verbose=False, mode='binary',
            feature_selector=None,
            sample_selection='binary_branches', n_final=args.nfinalp,
            truncate_final_sample=args.pctruncate, return_weights=False,
            min_n_final=args.nfinalminp,
            start_feature=pc_start_feature,
            min_delta_mstar_start=args.mindmstarstart,
        )
    else:
        cm = [np.nan]

    print('.', end='', flush=True)
    rets = find_matched_sample(
        mass_features, lib_features_use, lib_logmass, feature_tiers=mass_feature_tiers,
        verbose=False, mode='regression', feature_selector='correlation',
        centrals_only=True, lib_cenflag=lib_cenflag,
        n_preselect=3, sample_selection='slope', factor=args.factor,
        n_final=args.nfinal, return_weights=False, coeff_type=args.ctype,
        start_feature=start_feature, min_delta_mstar_start=args.mindmstarstart,
        min_delta_mstar=args.mindmstarall,
        min_n_final=args.nfinalmin, return_step_samples=True,
        find_best_step=find_best_step
    )
    mm = rets[0]
        
    p_cen = np.mean(cm)
    logm = np.percentile(mm, [15.9, 50, 84.1])
    mnum, edges = np.histogram(mm, bins=m_edges)
    mweights = mnum / len(mm)

    p_cen_all[iseed] = p_cen
    logm_all[iseed, :] = logm
    mweights_all[iseed, :] = mweights
    maxnum = min(len(mm), mm_all.shape[1])
    mm_all[iseed, :maxnum] = mm[:maxnum]
    
    elog_h = logm[2]-logm[1]
    elog_l = logm[1]-logm[0]

    print(f"Finished analysing test {iseed}")
    print(f"   P_cen = {p_cen:.2f} [True: {seed_labels['CenFlag'][iseed]}]")
    print(f"   M200 = {logm[1]:.2f} [+{elog_h:.2f} -{elog_l:.2f}]"
          f" [True: {seed_labels['M200'][iseed]:.2f}]") 
    print(f"   Weights =", mweights)

    
    sorter = np.argsort(mm)
    true_perc = np.searchsorted(
        mm, seed_labels['M200'][iseed], sorter=sorter) / len(mm)
    true_percs[iseed] = true_perc
    
    if n_tick >= 1:
        with h5.File(output_file, 'a') as o:
            o['PCentral'][...] = p_cen_all
            o['LogMass50'][...] = logm_all[:, 1]
            o['LogMass16'][...] = logm_all[:, 0]
            o['LogMass84'][...] = logm_all[:, 2]
            o['TruePercentiles'][...] = true_percs
            o['Weights'][...] = mweights_all
            o['WeightEdges'][...] = edges
            o['SampleMasses'][...] = mm_all
        n_tick = 0
            
with h5.File(output_file, 'a') as o:
    o['PCentral'][...] = p_cen_all
    o['LogMass50'][...] = logm_all[:, 1]
    o['LogMass16'][...] = logm_all[:, 0]
    o['LogMass84'][...] = logm_all[:, 2]
    o['Weights'][...] = mweights_all
    o['WeightEdges'][...] = edges
    o['SampleMasses'][...] = mm_all
    o['TruePercentiles'][...] = true_percs

        
