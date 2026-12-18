"""Analyse the seed features to get estimates of centrality and mass."""

import numpy as np
from astropy.table import Table
import h5py as h5
from sophia.match import find_matched_sample
import sophia.haloes
import argparse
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

data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/'

# CHANGE BELOW FOR EAGLE TEST
seed_dir = data_dir + '/EAGLE/EagleTestData'
#seed_dir = data_dir + '/FlamingoTestData'
weight_edges = np.array([12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0])
edges = weight_edges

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
parser.add_argument('--withmmall', action='store_true')
parser.add_argument('--finalfeature', action='store_true')
args = parser.parse_args()

find_best_step = False if args.finalfeature else True

if args.pcstartfeature == 'None':
    args.pcstartfeature = None

output_file = f'{seed_dir}/{args.outfile}'
if MPI is not None:
    output_file = output_file + f'.{rank}'
full_output_file = f'{seed_dir}/{args.outfile}'
    
library_file = f'/cosma8/data/dp004/dc-bahe1/COLIBRE/FlamingoObsData/{args.libfile}'

ft = Table.read(f'{seed_dir}/{args.seedfile}.censat', format='ascii')
mft = Table.read(f'{seed_dir}/{args.seedfile}.mass', format='ascii')
seed_labels = Table.read(f'{seed_dir}/{args.seedfile}.labels', format='ascii')

# Read library data and build library feature catalogue

fdata = {}
with h5.File(library_file, 'r') as f:
    for key in f:
        fdata[key] = f[key][...]

lib_logmass = np.log10(fdata['M200'])
lib_cenflag = fdata['CenFlag']
lib_features = sophia.haloes.features_from_data(fdata)

# Iterate through observed seeds and analyse each in turn
n_seeds = len(seed_labels)

print("Set up output arrays...")
p_cen_all = np.zeros(n_seeds)
logm_all = np.zeros((n_seeds, 3))
mweights_all = np.zeros((n_seeds, len(weight_edges)-1))
mm_all = np.zeros((n_seeds, args.nfinal)) + np.nan
true_percs = np.zeros(n_seeds)

if args.withmmall:
    logmall_all = np.zeros((n_seeds, 3))
    mallweights_all = np.zeros((n_seeds, len(weight_edges)-1))
    alltrue_percs = np.zeros(n_seeds)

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

        if args.withmmall:
            logmall_all[:, 0] = f['All_LogMass16'][...]
            logmall_all[:, 1] = f['All_LogMass50'][...]
            logmall_all[:, 2] = f['All_LogMass84'][...]
            alltrue_percs = f['All_TruePercentiles'][...]
            mallweights_all = f['All_Weights'][...]
        
with h5.File(output_file, 'w') as o:
    o['PCentral'] = p_cen_all
    o['LogMass50'] = logm_all[:, 1]
    o['LogMass16'] = logm_all[:, 0]
    o['LogMass84'] = logm_all[:, 2]
    o['Weights'] = mweights_all
    o['WeightEdges'] = weight_edges
    o['TruePercentiles'] = true_percs

    if args.withmmall:
        o['All_LogMass50'] = logmall_all[:, 1]
        o['All_LogMass16'] = logmall_all[:, 0]
        o['All_LogMass84'] = logmall_all[:, 2]
        o['All_TruePercentiles'] = alltrue_percs
        o['All_Weights'] = mallweights_all
    
    for key in dict(seed_labels):
        o[f'True{key}'] = seed_labels[key]
    o['SampleMasses'] = mm_all

ind_to_process = np.arange(n_seeds)
if args.reload:
    ind_to_process = np.nonzero(logm_all[:, 1] == 0)[0]
    
n_tick = 0
for iiseed, iseed in enumerate(ind_to_process):

    if iiseed % size != rank: continue
    n_tick += 1

    print(iseed, end=' ', flush=True)

    if args.minind is not None:
        if iseed < args.minind: continue
    if args.maxind is not None:
        if iseed > args.maxind: continue

    if args.reload and logm_all[iseed, 1] > 0: continue
        
    features = dict(ft[iseed])
    mass_features = dict(mft[iseed])

    # Exclude target itself from library sample
    curr_index = seed_labels['SelectionIndex'][iseed]
    ind_lib = np.nonzero(np.arange(len(lib_cenflag)) != curr_index)[0]

    print('.', end='', flush=True)
    if not args.nopcen:
        cm = find_matched_sample(
            features, lib_features, lib_cenflag, ind_lib=ind_lib,
            verbose=False, mode='binary', feature_selector=None,
            sample_selection='binary_branches', n_final=args.nfinalp,
            truncate_final_sample=args.pctruncate, return_weights=False,
            start_feature=args.pcstartfeature,
            min_delta_mstar_start=args.mindmstarstart,
            min_n_final=args.nfinalminp
        )
    else:
        cm = [np.nan]

    print('.', end='', flush=True)
    rets = find_matched_sample(
        mass_features, lib_features, lib_logmass, ind_lib=ind_lib,
        verbose=False, mode='regression', feature_selector='correlation',
        centrals_only=True, lib_cenflag=lib_cenflag,
        n_preselect=3, sample_selection='slope', factor=args.factor,
        n_final=args.nfinal, return_weights=False, coeff_type=args.ctype,
        start_feature='logm', min_delta_mstar_start=0.1,
        min_n_final=args.nfinalmin, find_best_step=find_best_step,
        return_step_samples=True
    )
    mm = rets[0]
        
    if args.withmmall:
        mmall = find_matched_sample(
            mass_features, lib_features, lib_logmass, ind_lib=ind_lib,
            verbose=False, mode='regression', feature_selector='correlation',
            centrals_only=False,
            n_preselect=3, sample_selection='slope', factor=args.factor,
            n_final=args.nfinal, return_weights=False, coeff_type=args.ctype,
            start_feature='logm', min_delta_mstar_start=0.1,
            min_n_final=args.nfinalmin
        )
        logmall = np.percentile(mmall, [15.9, 50, 84.1])
        mallnum, edges = np.histogram(mmall, bins=weight_edges)
        mallweights = mallnum / len(mmall)

        logmall_all[iseed, :] = logmall
        mallweights_all[iseed, :] = mallweights
        #mmall_all[iseed, :len(mmall)] = mmall

        sorter = np.argsort(mmall)
        alltrue_perc = np.searchsorted(
            mmall, seed_labels['M200'][iseed], sorter=sorter) / len(mmall)
        alltrue_percs[iseed] = alltrue_perc

        
    p_cen = np.mean(cm)
    logm = np.percentile(mm, [15.9, 50, 84.1])
    mnum, edges = np.histogram(mm, bins=weight_edges)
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

    if args.withmmall:
        elogall_h = logmall[2] - logmall[1]
        elogall_l = logmall[1] - logmall[0]
        
        print(f"   M200_all = {logmall[1]:.2f} [+{elogall_h:.2f} -{elogall_l:.2f}]")
    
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

            if args.withmmall:
                o['All_LogMass50'][...] = logmall_all[:, 1]
                o['All_LogMass16'][...] = logmall_all[:, 0]
                o['All_LogMass84'][...] = logmall_all[:, 2]
                o['All_TruePercentiles'][...] = alltrue_percs
                o['All_Weights'][...] = mallweights_all
                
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

    if args.withmmall:
        o['All_LogMass50'][...] = logmall_all[:, 1]
        o['All_LogMass16'][...] = logmall_all[:, 0]
        o['All_LogMass84'][...] = logmall_all[:, 2]
        o['All_TruePercentiles'][...] = alltrue_percs
        o['All_Weights'][...] = mallweights_all
        
