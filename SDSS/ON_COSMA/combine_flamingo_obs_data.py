import numpy as np
import h5py as h5
import sys

import os

from pdb import set_trace
import argparse

print("Parsing input arguments...")
parser = argparse.ArgumentParser(description="Combine flamingo data.")
parser.add_argument('--perc')
parser.add_argument('--nfiles', type=int, default=15)
args = parser.parse_args()

n_in = args.nfiles
perc = args.perc

data_dir = '/snap7/scratch/dp004/dc-bahe1/FlamingoObsData'
#in_root = 'FlamingoObsData_L2p8m9_80p-msc0p1_S78_50kpc_unified_inclusive_ML10p0.hdf5' #FlamingoObsData_L2p8m9_80p-msc0p1_S78_50kpc_unified_inclusive.hdf5'
#in_root = 'FlamingoObsData_L1m8_100p-msc0p1_S78_20kpcC_unified_inclusive_ML9p2_Msmin10p4.hdf5'
#in_root = f'FlamingoObsData_L2p8m9_{perc}p-msc0p1_S78_50kpc_inclusive_ML9p7-Msmin10p9_A26.hdf5'
#in_root = f'FlamingoObsData_L2p8m9_{perc}p-msc0p1_S78_50kpc_inclusive_ML9p8-Msmin10p6_J26.hdf5'
#in_root = f'FlamingoObsData_L2p8m9z_{perc}p-msc0p1_S76_50kpc_inclusive_ML10p9-Msmin11p1_J26.hdf5'
in_root = f'FlamingoObsData_L1m9Sz_{perc}p-msc0p1_S76_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5'
#in_root = f'FlamingoObsData_L1m8z_{perc}p-msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
#in_root = f'FlamingoObsData_L1m8_{perc}p-msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
#in_root = f'FlamingoObsData_L2p8m9_{perc}p-msc0p1_S78_50kpc_unified_inclusive_ML10p1-Msmin10p9.hdf5'
#in_root = f'FlamingoObsData_L2p8m9_{perc}p-msc0p1_S78_50kpc_unified_inclusive_ML10p8-Msmin11p3.hdf5'
#in_root = f'FlamingoObsData_L2p8m9_{perc}p-msc0p1_S78_50kpc_unified_inclusive_ML10p5-Msmin11p1.hdf5' #FlamingoObsData_L2p8m9_100p-msc0p1_S77_50kpc_inclusive_ML10p1-Msmin10p9.hdf5' #FlamingoObsData_L2p8m9_80p-msc0p1_S78_50kpc_unified_inclusive.hdf5'

if not os.path.isfile(f'{data_dir}/{in_root}.0'):
    print(f"No input for '{in_root}'!")
    sys.exit()

full_output_file = f'{data_dir}/{in_root}'

data = {}
for iifile in range(n_in):
    print(iifile)
    input_file = f'{data_dir}/{in_root}.{iifile}'

    if not os.path.isfile(input_file):
        print(f"WARNING! Could not find input file {input_file}...")
        continue

    with h5.File(input_file, 'r') as f:

        ind_use = np.nonzero(f['MStarCen'][...] > 0)[0]
        for key in f:
            if iifile == 0:
                data[key] = f[key][...]
                continue
            else:
                tdata = f[key][...]
                data[key][ind_use, ...] = tdata[ind_use, ...]

print(data.keys())
                
with h5.File(full_output_file, 'w') as o:
    for key in data:
        o[key] = data[key]

print(np.count_nonzero(data['MStarCen'] <= 0))
      
                


