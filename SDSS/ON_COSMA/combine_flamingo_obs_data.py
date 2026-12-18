import numpy as np
import h5py as h5
import sys
import time

import os
from glob import glob

import argparse

t_start = time.time()

print("Parsing input arguments...")
parser = argparse.ArgumentParser(description="Combine flamingo data.")
parser.add_argument('--perc')
args = parser.parse_args()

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

full_output_file = f'{data_dir}/{in_root}'
full_keys = {'M200', 'LogMstar50kpc', 'CenFlag', 'SeedIndex',
             'SeedGalIndex', 'D3D', 'D2D'}

# Find all input files ending in .{number}
files = [p for p in glob(f'{full_output_file}.*')
         if p.rsplit('.', 1)[1].isdigit()]

# Deal with pathological situation of no input files at all
if not files:
    print(f"Hajo. No input at all for '{in_root}'!")
    sys.exit(1)

# Sort files by rank suffix - not strictly necessary, but helps with progress
files.sort(key=lambda p: int(p.rsplit('.', 1)[1]))

data = {}
filled = []
for iifile, input_file in enumerate(files):
    print(iifile, input_file)
    with h5.File(input_file, 'r') as f:
        n_total = f['Header'].attrs['NSeedTotal']
        ind_use = f['iiseed'][...]
        filled.append(ind_use)

        for key in f:
            if key in ['Header', 'iiseed']: continue
            tdata = f[key][...]
            if key in full_keys:
                data[key] = tdata
            else:
                if key not in data:
                    data[key] = np.zeros(
                        (n_total,) + tdata.shape[1:], dtype=tdata.dtype)
                data[key][ind_use, ...] = tdata

# Re-shape the list-of-lists into one array
filled = np.concatenate(filled)

# Check that all seeds have been processed
if len(filled) != n_total or len(np.unique(filled)) != n_total:
    raise ValueError(f"Filled {len(np.unique(filled))} of {n_total} seeds!")

# Verify that the truth data are present
if 'M200' not in data:
    raise ValueError("Truth data are missing!")

with h5.File(full_output_file, 'w') as o:
    for key in data:
        o[key] = data[key]

# To be on the safe side, explicitly check whether any seeds have M* < 0
if (np.count_nonzero(data['MstarCen']) > 0):
    raise ValueError(
        f"There are {np.count_nonzero(data['MstarCen'])} seeds without M*!")

t_end = time.time()
t_sec = t_end - t_start
print(f"Successfully combined '{full_output_file}' in {t_sec:.1f} sec.")
      
                


